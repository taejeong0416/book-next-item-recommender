"""새 후보 출처 표.

출처마다 본 책을 뺀 상위 50개를 내고, 지금 후보 풀에 없는 정답을 얼마나 더하는지 같은 표로 잰다.
창은 모두 사용자 마지막 입력 시각부터 센다. 사용자 점수에 끝 20권 1/j 가중을 쓰는 출처는 transition 모델과 같은 방식이다.
값(이웃 kNN의 λ와 이웃 수, 텍스트 군집 수)은 fold5 출처 단독 recall@50으로 고른다.

서버 CPU: OMP_NUM_THREADS=24 python -u -m experiments.cand_sources tune results/cand_sources
         OMP_NUM_THREADS=24 python -u -m experiments.cand_sources table results/cand_sources <후보 풀 폴더>
tune은 fold5에서 값을 고르고 best.json에 적는다. table은 best.json 값으로 fold1 표를 내고,
같은 실행에서 뒤 52주 인기 단독 recall@100을 EDA에서 잰 값(0.221, 0.266, 0.225)과 맞춰 본다.
save는 기준 0.5%p를 넘은 출처(뒤 52주 인기 전체와 이력 상위 3개 출판사 안)를 fold별 top-50과 기록 수로 저장한다.
         OMP_NUM_THREADS=24 python -u -m experiments.cand_sources save results/cand_sources   (FOLDS=43210 기본)
사용자 순서는 results/blend/e036_top{k}.npz와 같아 experiments/rerank.py build의 POOL_EXTRA로 읽는다.
check는 이웃 kNN의 1차 검사(fold1 단독 NDCG@20, 기준 blend 이득, 정답 간격 구간 점수)를 낸다.
         OMP_NUM_THREADS=24 python -u -m experiments.cand_sources check results/cand_sources <best.json 폴더>
USERS=n을 주면 앞 n명만 써서 작은 표본으로 확인한다.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.cf import N_ITEMS
from src.data import load_books, load_interactions
from src.features import reverse_tie_blocks
from src.split import leave_last_out

DAY = 86400
TOP = 50
L = 20
# 이웃 이력에서 겹친 책 뒤로 보는 거리 상한(λ3 10에서 가중 exp(-2)=0.14)
MAX_AFTER = 20


class Fold:
    """fold k의 입력 이력, 사용자 순서(users), 정답과 정답 간격."""

    def __init__(self, k, users=None):
        df = load_interactions()
        pos_from_end = df.groupby("user_id").cumcount(ascending=False)
        tgt = df[pos_from_end == k - 1].set_index("user_id")
        hist, _ = leave_last_out(df, k)
        h = reverse_tie_blocks(hist)
        uu = h.user_id.to_numpy()
        start = np.r_[0, np.flatnonzero(uu[1:] != uu[:-1]) + 1]
        if users is None:
            users = tgt.index.to_numpy()
            users = users[np.isin(users, uu[start])]  # 입력 이력이 없는 사용자 제외
        if n := int(os.environ.get("USERS", "0")):
            users = users[:n]
        self.users, self.n = users, len(users)
        self.y = tgt.book_id.reindex(users).to_numpy()
        self.h = h
        b, t = h.book_id.to_numpy(), h.ts.to_numpy()
        seq = dict(zip(uu[start], np.split(b, start[1:])))
        tss = dict(zip(uu[start], np.split(t, start[1:])))
        self.seq = [seq[u] for u in users]
        self.tss = [tss[u] for u in users]
        self.last_ts = np.array([x[-1] for x in self.tss])
        self.gap = tgt.ts.reindex(users).to_numpy() - self.last_ts
        self.all_seq, self.all_ts, self.all_users = seq, tss, uu[start]

    def last_w(self, i):
        """끝 20권과 1/j 가중(j=1이 마지막 책)."""
        s = self.seq[i][-L:][::-1]
        return s, 1.0 / np.arange(1, len(s) + 1)


def top_unseen(score, seen, n=TOP):
    """score 상위에서 본 책을 뺀 n개(점수 0 이하 제외)."""
    score = score.copy()
    score[seen] = 0
    m = min(n, int((score > 0).sum()))
    if m == 0:
        return np.empty(0, np.int64)
    idx = np.argpartition(-score, m - 1)[:m]
    return idx[np.argsort(-score[idx])]


class Window:
    """책별 기록 수를 날짜 누적으로 두고, 사용자 마지막 입력 뒤 (d, d+364]일 기록 수를 낸다."""

    def __init__(self, h):
        d = h.ts.to_numpy() // DAY
        self.days = np.unique(d)
        C = np.zeros((len(self.days), N_ITEMS), np.int32)
        np.add.at(C, (np.searchsorted(self.days, d), h.book_id.to_numpy()), 1)
        self.C = np.cumsum(C, 0)

    def upto(self, day):
        i = np.searchsorted(self.days, day, "right") - 1
        return self.C[i] if i >= 0 else np.zeros(N_ITEMS, np.int32)

    def after(self, ts, weeks=52):
        d = ts // DAY
        return (self.upto(d + weeks * 7) - self.upto(d)).astype(np.float64)


def pop_sources(f, win, books, clusters=None):
    """뒤 52주 인기(전체), 이력 상위 3개 출판사 안 뒤 52주 인기, 군집 안 뒤 52주 인기와 신간."""
    pub = books.publisher.fillna("").to_numpy()
    pub_code = pd.factorize(pub)[0]
    pub_ts = books.pub_ts.to_numpy()
    out = {"pop52": [], "pub52": []}
    if clusters is not None:
        out.update(clu52=[], clunew=[])
    cache = {}
    for i in range(f.n):
        d = f.last_ts[i] // DAY
        if d not in cache:
            cache = {d: win.after(f.last_ts[i])}  # 사용자는 시각 순이 아니라 한 칸만 둔다
        v = cache[d]
        seen = f.seq[i]
        out["pop52"].append(top_unseen(v, seen))
        pc = pd.Series(pub_code[seen][pub[seen] != ""]).value_counts().index[:3].to_numpy()
        out["pub52"].append(top_unseen(np.where(np.isin(pub_code, pc), v, 0), seen))
        if clusters is not None:
            s, w = f.last_w(i)
            main = np.bincount(clusters[s], w, minlength=clusters.max() + 1).argmax()
            vc = np.where(clusters == main, v, 0)
            out["clu52"].append(top_unseen(vc, seen))
            new = np.abs(pub_ts - f.last_ts[i]) <= 52 * 7 * DAY
            out["clunew"].append(top_unseen(np.where(new, vc, 0), seen))
    return out


def covis(f):
    """co-visitation 세 종류. 같은 시각 묶음 안 방향 없는 쌍, 간격 30일 이상 연속 쌍, 사용자 마지막 입력 앞 2년 연속 쌍."""
    h = f.h
    u, b, t = h.user_id.to_numpy(), h.book_id.to_numpy(), h.ts.to_numpy()
    # 같은 시각 묶음 안 모든 쌍
    blk = np.r_[0, np.flatnonzero((u[1:] != u[:-1]) | (t[1:] != t[:-1])) + 1]
    sizes = np.diff(np.r_[blk, len(u)])
    rows, cols = [], []
    for s, n in zip(blk[sizes > 1], sizes[sizes > 1]):
        x = b[s:s + n]
        a, c = np.meshgrid(x, x)
        m = a != c
        rows.append(a[m]); cols.append(c[m])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    M_tie = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N_ITEMS, N_ITEMS))
    # 연속 쌍(같은 사용자 안 앞 책 -> 뒤 책)
    same = u[1:] == u[:-1]
    a, c, tc, gap = b[:-1][same], b[1:][same], t[1:][same], (t[1:] - t[:-1])[same]
    g = gap >= 30 * DAY
    M_gap = sp.csr_matrix((np.ones(g.sum(), np.float32), (a[g], c[g])), shape=(N_ITEMS, N_ITEMS))
    # 앞 2년 창은 (앞 책, 뒤 책 시각) 순으로 정렬해 사용자마다 구간을 자른다
    o = np.lexsort((tc, a))
    a2, c2, t2 = a[o], c[o], tc[o]
    key = a2.astype(np.int64) * 10**11 + (t2 - t2.min()).astype(np.int64)
    out = {"cv_tie": [], "cv_gap": [], "cv_2y": []}
    for i in range(f.n):
        s, w = f.last_w(i)
        seen = f.seq[i]
        for name, M in (("cv_tie", M_tie), ("cv_gap", M_gap)):
            out[name].append(top_unseen(np.asarray(M[s].T @ w).ravel() if len(s) else np.zeros(N_ITEMS), seen))
        lo = s.astype(np.int64) * 10**11 + max(f.last_ts[i] - 2 * 365 * DAY - t2.min(), 0)
        hi = s.astype(np.int64) * 10**11 + (f.last_ts[i] - t2.min())
        l, r = np.searchsorted(key, lo, "left"), np.searchsorted(key, hi, "right")
        n = r - l
        idx = np.repeat(l, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        sc = np.bincount(c2[idx], np.repeat(w, n), minlength=N_ITEMS)
        out["cv_2y"].append(top_unseen(sc, seen))
    return out, {"cv_tie": M_tie, "cv_gap": M_gap}


class UserKNN:
    """이웃 사용자 순서 kNN(STAN, VSTAN 변형). 끝 20권이 현재 세션이고, 다른 사용자의 전체 입력 이력이 이웃이다.
    유사도 = 겹친 책마다 위치 decay exp((p - 세션 길이)/λ1) x IDF의 합(마지막 책 p가 세션 길이), 이웃 점수 = 유사도 x 이웃 시점 decay
    exp(-|마지막 입력 - 이웃의 마지막 겹친 책 시각|/λ2일) x 겹친 책 뒤 거리 decay exp(-거리/λ3)."""

    def __init__(self, f):
        self.f = f
        nb = f.all_users
        self.nb = nb
        self.nb_seq = [f.all_seq[v] for v in nb]
        self.nb_ts = [f.all_ts[v] for v in nb]
        r = np.repeat(np.arange(len(nb)), [len(x) for x in self.nb_seq])
        c = np.concatenate(self.nb_seq)
        H = sp.csr_matrix((np.ones(len(c), np.float32), (r, c)), shape=(len(nb), N_ITEMS))
        H.data[:] = 1
        self.H = H.tocsc()
        df = np.asarray(H.sum(0)).ravel()
        self.idf = np.log(len(nb) / np.maximum(df, 1))
        # 이웃 안 (이웃, 책) -> 마지막 위치
        self.key = r.astype(np.int64) * N_ITEMS + c
        o = np.argsort(self.key, kind="stable")
        self.key, self.kpos = self.key[o], np.concatenate([np.arange(len(x)) for x in self.nb_seq])[o]
        self.start = np.r_[0, np.cumsum([len(x) for x in self.nb_seq])]
        self.cat_seq, self.cat_ts = c, np.concatenate(self.nb_ts)
        self.me = pd.Series(np.arange(len(nb)), index=nb).reindex(f.users).to_numpy()

    def neighbors(self, lam1, K, batch=2000):
        """사용자별 (이웃 위치, 유사도) 상위 K개."""
        f = self.f
        out = []
        for s0 in range(0, f.n, batch):
            rows, cols, vals = [], [], []
            for i in range(s0, min(s0 + batch, f.n)):
                s = f.seq[i][-L:]
                p = np.arange(1, len(s) + 1)
                w = np.exp((p - len(s)) / lam1) * self.idf[s]
                rows += [i - s0] * len(s); cols += s.tolist(); vals += w.tolist()
            Q = sp.csr_matrix((vals, (rows, cols)), shape=(min(batch, f.n - s0), N_ITEMS))
            S = (Q @ self.H.T).toarray()
            me = self.me[s0:s0 + len(S)]
            S[np.arange(len(S)), me] = 0
            idx = np.argpartition(-S, K - 1, axis=1)[:, :K]
            out += [(ix[S[r, ix] > 0], S[r, ix][S[r, ix] > 0]) for r, ix in enumerate(idx)]
        return out

    def score(self, nbrs, lam2, lam3, n=TOP, with_scores=False):
        f = self.f
        res = []
        for i, (ix, sim) in enumerate(nbrs):
            s = f.seq[i][-L:]
            if len(ix) == 0:
                res.append((np.empty(0, np.int64), np.empty(0)) if with_scores else np.empty(0, np.int64)); continue
            q = (ix[:, None].astype(np.int64) * N_ITEMS + s[None, :]).ravel()
            j = np.searchsorted(self.key, q)
            j = np.minimum(j, len(self.key) - 1)
            hit = (self.key[j] == q).reshape(len(ix), len(s))
            pos = np.where(hit, self.kpos[j].reshape(len(ix), len(s)), -1)
            m = pos.max(1)  # 이웃 안 마지막 겹친 책 위치
            ok = m >= 0
            ix, sim, m = ix[ok], sim[ok], m[ok]
            tm = self.cat_ts[self.start[ix] + m]
            w2 = np.exp(-np.abs(f.last_ts[i] - tm) / (lam2 * DAY)) if lam2 else np.ones(len(ix))
            a = self.start[ix] + m + 1
            cnt = np.maximum(np.minimum(a + MAX_AFTER, self.start[ix + 1]) - a, 0)
            d = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)  # 겹친 책 뒤 거리 - 1
            wt = np.repeat(sim * w2, cnt) * np.exp(-(d + 1) / lam3)
            sc = np.bincount(self.cat_seq[np.repeat(a, cnt) + d], wt, minlength=N_ITEMS)
            idx = top_unseen(sc, f.seq[i], n)
            res.append((idx, sc[idx]) if with_scores else idx)
        return res


def recall(lists, y):
    return float(np.mean([yy in set(x.tolist()) for x, yy in zip(lists, y)]))


def clusters_for(k, seed=0):
    from sklearn.cluster import KMeans

    E = np.load("results/text_emb/qwen06b.npy").astype(np.float32)
    return KMeans(k, n_init=1, random_state=seed).fit_predict(E)


def tune(out):
    """fold5 출처 단독 recall@50으로 군집 수와 이웃 kNN 값을 고른다. 이웃 kNN은 한 축씩 고정하며 본다."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    f = Fold(5)
    books = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    win = Window(f.h)
    print(f"fold5 사용자 {f.n:,}명, 준비 {time.time() - t0:.0f}초", flush=True)
    best = {}
    res = {}
    for k in (50, 100, 200, 400):
        t1 = time.time()
        cl = clusters_for(k)
        r = pop_sources(f, win, books, cl)
        res[k] = recall(r["clu52"], f.y)
        print(f"군집 {k}: clu52 recall@50 {res[k]:.4f}, clunew {recall(r['clunew'], f.y):.4f}, {time.time() - t1:.0f}초", flush=True)
    best["clusters"] = max(res, key=res.get)

    knn = UserKNN(f)
    cur = dict(lam1=5.0, lam2=180.0, lam3=3.0, K=500)
    nb_cache = {}

    def run(c):
        t1 = time.time()
        kk = (c["lam1"], c["K"])
        if kk not in nb_cache:
            nb_cache.clear()
            nb_cache[kk] = knn.neighbors(c["lam1"], c["K"])
        r = recall(knn.score(nb_cache[kk], c["lam2"], c["lam3"]), f.y)
        print(f"  {c}: knn recall@50 {r:.4f}, {time.time() - t1:.0f}초", flush=True)
        return r

    cur_r = run(cur)
    # 범위 끝에서 고른 값은 한 칸 더 넓혀 본다(K 1000, λ1 1, λ2 720일)
    for name, vals in (("K", (100, 1000)), ("lam1", (1.0, 2.0, 10.0)), ("lam2", (30.0, 720.0, 0.0)), ("lam3", (1.0, 10.0))):
        for v in vals:
            c = {**cur, name: v}
            r = run(c)
            if r > cur_r:
                cur, cur_r = c, r
        print(f"[{name}] 고름 {cur} {cur_r:.4f}", flush=True)
    best["knn"] = cur
    (out / "best.json").write_text(json.dumps(best), encoding="utf-8")
    print(f"tune 끝 {best}, {time.time() - t0:.0f}초", flush=True)


def table(out, pool_dir):
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    z = np.load(pool_dir / "y1.npz")
    f = Fold(1, z["users"])
    c = pd.read_pickle(pool_dir / "cand1.pkl")[["u", "book", "label"]]
    c = c[c.u < f.n]
    pool = set((c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy()).tolist())
    in_pool = np.zeros(f.n, bool)
    in_pool[c.u[c.label == 1].to_numpy()] = True
    print(f"fold1 사용자 {f.n:,}명, 지금 후보 recall {in_pool.mean():.4f}, 사용자당 {len(c) / f.n:.1f}개", flush=True)
    books = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    win = Window(f.h)

    # EDA에서 잰 뒤 52주 인기 단독 recall@100 재현(본 책 제외)
    p100 = [top_unseen(win.after(f.last_ts[i]), f.seq[i], 100) for i in range(f.n)]
    hit = np.array([yy in set(x.tolist()) for x, yy in zip(p100, f.y)])
    g1 = (f.gap >= 30 * DAY) & (f.gap < 365 * DAY)
    print(f"뒤 52주 인기 recall@100 전체 {hit.mean():.3f}, 간격 30일-1년 {hit[g1].mean():.3f}, "
          f"1년 이상 {hit[f.gap >= 365 * DAY].mean():.3f}(EDA 값 0.221, 0.266, 0.225)", flush=True)

    src = pop_sources(f, win, books, clusters_for(best["clusters"]))
    cv, _ = covis(f)
    src.update(cv)
    knn = UserKNN(f)
    k = best["knn"]
    src["uknn"] = knn.score(knn.neighbors(k["lam1"], k["K"]), k["lam2"], k["lam3"])
    new = {n: [x[[i * N_ITEMS + b not in pool for b in x]] for i, x in enumerate(v)] for n, v in src.items()}
    got = {n: np.array([(not in_pool[i]) and f.y[i] in set(x.tolist()) for i, x in enumerate(v)]) for n, v in new.items()}
    rows = []
    for n in src:
        others = np.any([got[m] for m in src if m != n], axis=0)
        rows.append(dict(출처=n, 단독_recall50=recall(src[n], f.y), 새후보_사용자당=np.mean([len(x) for x in new[n]]),
                         풀밖_회수=got[n].mean(), 이_출처에만=(got[n] & ~others).mean()))
    t = pd.DataFrame(rows).round(4)
    print(t.to_string(index=False), flush=True)
    allgot = np.any(list(got.values()), axis=0)
    print(f"전체 출처 합집합 풀 밖 회수 {allgot.mean():.4f}, 기준 0.005 이상 출처: "
          f"{', '.join(t.출처[t.풀밖_회수 >= 0.005]) or '없음'}", flush=True)
    t.to_csv(out / "table_fold1.csv", index=False)


# 기준 blend에 섞는 이웃 kNN 비중. 텍스트 kNN 1차 검사의 비중 범위에서 가져왔다
UKNN_W = (0.0, 0.05, 0.1, 0.2, 0.3)


def check(out, best_dir):
    """이웃 사용자 kNN의 1차 검사. fold1 단독 NDCG@20, 기준 blend에 섞은 이득,
    정답 간격 구간별 점수를 기준 blend와 비교한다. 후보 풀에 더하는 recall은 table이 낸다."""
    from src.blend import blend_many, softmax, sum_norm
    from src.metrics import evaluate, ndcg_per_user, paired

    k = json.loads((best_dir / "best.json").read_text(encoding="utf-8"))["knn"]
    t = np.load("results/blend/e036_top1.npz")
    e = np.load("results/ease/ease100_top1.npz")
    sas = [np.load(f"results/sasrec_tune/top1_len200_drop02_window{x}.npz") for x in ("", "_s1", "_s2")]
    f = Fold(1, t["users"])
    y = t["y"][:f.n]
    knn = UserKNN(f)
    res = knn.score(knn.neighbors(k["lam1"], k["K"]), k["lam2"], k["lam3"], n=100, with_scores=True)
    kb = np.full((f.n, 100), -1, np.int64)
    ks = np.zeros((f.n, 100))
    for i, (b, sc) in enumerate(res):
        kb[i, :len(b)], ks[i, :len(b)] = b, sc
    np.savez_compressed(out / "uknn_top1.npz", users=f.users, books=kb, scores=ks)
    single = evaluate(kb[:, :20], y)
    print(f"이웃 kNN {k}: fold1 단독 ndcg20 {single['ndcg20']:.4f}, hit1 {single['hit1']:.4f}", flush=True)
    books = [t["books"][:f.n], *(z["books"][:f.n] for z in sas), e["books"][:f.n], kb]
    probs = [sum_norm(t["scores"][:f.n]), *(softmax(z["scores"][:f.n]) for z in sas), sum_norm(e["scores"][:f.n]), sum_norm(ks)]
    per = {}
    for x in UKNN_W:
        w = (0.25 * (1 - x), *(0.25 / 3 * (1 - x),) * 3, 0.5 * (1 - x), x)
        per[x] = ndcg_per_user(blend_many(books, probs, w), y)
        d = paired([per[x]], [per[0.0]])
        print(f"기준 blend에 이웃 kNN {x:.2f}: {per[x].mean():.4f}, 기준 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
    single_per = ndcg_per_user(kb[:, :20], y)
    seg = pd.cut(f.gap, [-np.inf, 0, DAY, 30 * DAY, 365 * DAY, np.inf], labels=["같은 시각", "1일 미만", "1-30일", "30일-1년", "1년 이상"])
    tab = pd.DataFrame({"구간": seg, "kNN": single_per, "기준": per[0.0]}).groupby("구간", observed=True).agg(
        사용자=("kNN", "size"), kNN=("kNN", "mean"), 기준=("기준", "mean"))
    print(tab.round(4).to_string(), flush=True)


def save(out):
    out.mkdir(parents=True, exist_ok=True)
    books = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pub = books.publisher.fillna("").to_numpy()
    pub_code = pd.factorize(pub)[0]
    for k in map(int, os.environ.get("FOLDS", "43210")):
        t0 = time.time()
        users = np.load(f"results/blend/e036_top{k}.npz")["users"]
        f = Fold(k, users)
        win = Window(f.h)
        res = {n: (np.full((f.n, TOP), -1, np.int64), np.zeros((f.n, TOP), np.float32)) for n in ("pop52", "pub52")}
        for i in range(f.n):
            v = win.after(f.last_ts[i])
            seen = f.seq[i]
            pc = pd.Series(pub_code[seen][pub[seen] != ""]).value_counts().index[:3].to_numpy()
            for n, vec in (("pop52", v), ("pub52", np.where(np.isin(pub_code, pc), v, 0))):
                idx = top_unseen(vec, seen)
                res[n][0][i, :len(idx)], res[n][1][i, :len(idx)] = idx, vec[idx]
        for n, (b, s) in res.items():
            np.savez_compressed(out / f"{n}_top{k}.npz", users=f.users, books=b, scores=s)
        print(f"fold{k} save 끝, {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "tune":
        tune(out)
    elif cmd == "save":
        save(out)
    elif cmd == "check":
        check(out, Path(sys.argv[3]))
    else:
        table(out, Path(sys.argv[3]))
