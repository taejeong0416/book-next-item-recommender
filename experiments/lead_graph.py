"""선도-추종 방향 그래프 출처의 1차 검사(Song et al., SIGIR 2006).

fold 입력 이력에서 책마다 기록 시각 순으로 v 직전 독자 M명(지연 MIN_LAG 1일 이상 LAG_MAX일 이하, tribe는 0일 이상 7일 이하)을 세어 l(u→v)를 만들고,
열 정규화 F(u→v) = l / Σ_r l의 열마다 상위 K명을 v의 선도자로 둔다. 보정 판은 전역 선행률 g로 만든 순서 기댓값
n(u, v)·P를 빼고, 2-hop 판은 (F + F·F) / 2를 열마다 HOP_WIDE x K(4K)로 자른다. 선도자가 v의 마지막 기록과 Δt일 떨어져 읽은 책에
창(30, 180, 365일, 창 없음) 또는 log 지연 가중 max(0, 1 - log(1 + Δt) / log(1 + Z))를 곱해 Σ F로 점수화한다.
fold5 recall@50으로 판을 고르고(장르 판 포함) fold7에서 상위 3개를 다시 재며, 고른 설정의 tribe(7일 안 동시 독서,
방향 없음)와 거꾸로 방향 대조군을 함께 잰다. 고른 판과 대조군의 fold1 상위 50은 experiments.first_check로 넘기고,
고른 그래프의 1-hop 선도 짝과 공동 독서 수를 맞춘 무작위 짝의 절댓값 지연 분위수를 lag.json에 남긴다.

서버: python -u -m experiments.lead_graph            (select.json, lag.json, <판>_top1.npz)
USERS로 fold5, fold7 대상 사용자를 앞 N명으로 줄이고(표본 실행), OUT으로 결과 폴더를 바꾼다. fold1 출력은 늘 전체 사용자다.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from experiments.cand_sources import Fold
from src.cf import N_ITEMS

R = Path(os.environ.get("OUT", "results/lead_graph"))
DAY = 86400
MS = (20, 100)  # 책마다 v 직전 독자 수
LAG_MAX = 365  # 쌍 지연 상한(일)
KS = (50, 200)  # 선도자 수
HOPS = (1, 2)
WINDOWS = (30, 180, 365)  # 선도자 책 창(일), 창 없음 판은 따로
LOG_ZERO = (365, 1095)  # log 지연 가중이 0이 되는 날
TRIBE = 7  # 동시 독서 창(일)
TOP = 50
TOP_CONFIRM = 3
SELECT, CONFIRM, REPORT = 5, 7, 1
BINS = ((1, 2), (3, 5), (6, None))  # 지연 분포 비교의 공동 독서 수 구간
BATCH = 2000  # 점수화 사용자 묶음
CHUNK = 1000  # 2-hop 곱의 열 묶음
HOP_WIDE = 4  # 2-hop 판의 선도자 수 배수(창 가중이 v의 마지막 기록에 달려 F·(F·X)를 미리 곱할 수 없어 열을 K의 이 배로 자른다)
MIN_LAG = 1  # 같은 날 쌍(날짜만 있는 기록 46.5%)은 방향을 세지 않는다(일)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f}분] {msg}", flush=True)


def weights():
    """가중 이름과 Δt(일)에 곱할 값."""
    w = {f"w{d}": (lambda d: lambda x: (x <= d).astype(np.float32))(d) for d in WINDOWS}
    w["wall"] = lambda x: np.ones_like(x, np.float32)
    for z in LOG_ZERO:
        w[f"log{z}"] = (lambda z: lambda x: np.maximum(0, 1 - np.log1p(x) / np.log1p(z)).astype(np.float32))(z)
    return w


def pairs(f, m, lag_max=LAG_MAX, min_lag=MIN_LAG):
    """책마다 v 직전 독자 m명 중 지연이 min_lag일 이상 lag_max일 이하인 사건 (u, v, 지연, 책)."""
    h = f.h[["user_id", "book_id", "ts"]].sort_values(["book_id", "ts", "user_id"], kind="stable")
    u, b, t = h.user_id.to_numpy(np.int64), h.book_id.to_numpy(np.int64), h.ts.to_numpy(np.float64) / DAY
    us, vs, ls, bs = [], [], [], []
    for d in range(1, m + 1):
        lag = t[d:] - t[:-d]
        ok = (b[d:] == b[:-d]) & (lag >= min_lag) & (lag <= lag_max) & (u[d:] != u[:-d])
        us.append(u[:-d][ok])
        vs.append(u[d:][ok])
        ls.append(lag[ok].astype(np.float32))
        bs.append(b[d:][ok])
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ls), np.concatenate(bs)


def count(u, v, n_u):
    L = sp.csr_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n_u, n_u))
    L.sum_duplicates()
    return L


def lead_rate(u, v, b, n_u):
    """g(u): u가 읽은 책마다 같은 범위 공동 독자 중 u 뒤에 읽은 사람의 비율을 낸 평균."""
    key = np.concatenate([u * N_ITEMS + b, v * N_ITEMS + b])
    after = np.concatenate([np.ones(len(u)), np.zeros(len(v))])
    uk, inv = np.unique(key, return_inverse=True)
    frac = np.bincount(inv, after, len(uk)) / np.bincount(inv, minlength=len(uk))
    owner = uk // N_ITEMS
    return np.bincount(owner, frac, n_u) / np.maximum(np.bincount(owner, minlength=n_u), 1)


def calibrate(L, g):
    """l(u→v) - n(u, v)·P(u먼저)의 양수 몫. n(u, v) = l(u→v) + l(v→u),
    P = g(u)(1 - g(v)) / (g(u)(1 - g(v)) + g(v)(1 - g(u))), g는 lead_rate."""
    L = sp.csr_matrix(L)
    L.sort_indices()
    N = sp.csr_matrix((L + L.T).multiply(L > 0))
    N.sort_indices()
    assert N.nnz == L.nnz
    C = L.tocoo()
    r, c, l, n = C.row, C.col, C.data, N.data
    a, bb = g[r] * (1 - g[c]), g[c] * (1 - g[r])
    p = np.where(a + bb > 0, a / np.maximum(a + bb, 1e-12), 0.5)
    A = sp.csr_matrix((np.maximum(l - n * p, 0).astype(np.float32), (r, c)), shape=L.shape)
    A.eliminate_zeros()
    return A


def topk_raw(A, k):
    """열마다 상위 k개(csc)."""
    A = sp.csc_matrix(A)
    rows, cols, vals = [np.empty(0, np.int64)], [np.empty(0, np.int64)], [np.empty(0, np.float32)]
    for j in range(A.shape[1]):
        a, z = A.indptr[j], A.indptr[j + 1]
        if z == a:
            continue
        x = A.data[a:z]
        o = np.argpartition(-x, k)[:k] if z - a > k else np.arange(z - a)
        rows.append(A.indices[a:z][o])
        cols.append(np.full(len(o), j))
        vals.append(x[o])
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=A.shape)


def topk(A, k):
    """열 정규화한 뒤 열마다 상위 k개."""
    A = sp.csc_matrix(A, dtype=np.float32)
    s = np.asarray(A.sum(0)).ravel()
    return topk_raw(A @ sp.diags(np.where(s > 0, 1 / np.maximum(s, 1e-12), 0).astype(np.float32)), k)


def hop2(F, k):
    """(F + F·F) / 2를 열마다 HOP_WIDE x k로 자른다. F·F를 열 묶음으로 나눠 곱하고 묶음마다 바로 자른다."""
    Fr, Fc = sp.csr_matrix(F), sp.csc_matrix(F)
    parts = [topk_raw((Fc[:, a:a + CHUNK] + Fr @ Fc[:, a:a + CHUNK]) / 2, HOP_WIDE * k) for a in range(0, F.shape[1], CHUNK)]
    return sp.hstack(parts).tocsc()


class Hist:
    """사용자 id마다 입력 이력(책, 일 단위 시각) CSR."""

    def __init__(self, f, n_u):
        lens = np.zeros(n_u, np.int64)
        for v in f.all_users:
            lens[v] = len(f.all_seq[v])
        self.ptr = np.r_[0, np.cumsum(lens)]
        self.book = np.zeros(self.ptr[-1], np.int64)
        self.t = np.zeros(self.ptr[-1], np.float64)
        for v in f.all_users:
            self.book[self.ptr[v]:self.ptr[v + 1]] = f.all_seq[v]
            self.t[self.ptr[v]:self.ptr[v + 1]] = np.asarray(f.all_ts[v], np.float64) / DAY


def score(f, H, G, names, pick=None, W=None):
    """대상 사용자마다 선도자 열의 책을 가중별로 Σ F x 가중으로 점수화한 상위 TOP(이미 읽은 책 제외).
    pick(사용자 순서마다 쓸 G의 열 번호)이 없으면 사용자 id 열을 쓴다. W(가중 이름과 함수)가 없으면 weights()를 쓴다."""
    W = weights() if W is None else W
    G = sp.csc_matrix(G)
    me = np.asarray(f.users, np.int64)
    last = f.last_ts / DAY
    out = {w: np.full((f.n, TOP), -1, np.int64) for w in names}
    sc = {w: np.zeros((f.n, TOP), np.float32) for w in names}
    for s0 in range(0, f.n, BATCH):
        idx = np.arange(s0, min(s0 + BATCH, f.n))
        g = G[:, me[idx] if pick is None else pick[idx]]
        own = np.repeat(np.arange(len(idx)), np.diff(g.indptr))
        lu, lw = g.indices, g.data
        n = H.ptr[lu + 1] - H.ptr[lu]
        pos = np.repeat(H.ptr[lu], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        o, w0 = np.repeat(own, n), np.repeat(lw, n)
        key = o * N_ITEMS + H.book[pos]
        dt = np.abs(H.t[pos] - last[idx][o]).astype(np.float32)
        mn = H.ptr[me[idx] + 1] - H.ptr[me[idx]]
        mp = np.repeat(H.ptr[me[idx]], mn) + np.arange(mn.sum()) - np.repeat(np.cumsum(mn) - mn, mn)
        seen = np.unique(np.repeat(np.arange(len(idx)), mn) * N_ITEMS + H.book[mp])
        keep = ~np.isin(key, seen)
        uk, inv = np.unique(key[keep], return_inverse=True)
        dt, w0 = dt[keep], w0[keep]
        for wname in names:
            val = np.bincount(inv, w0 * W[wname](dt), len(uk)).astype(np.float32)
            ok = val > 0
            k2, v2 = uk[ok], val[ok]
            ow = k2 // N_ITEMS
            order = np.lexsort((-v2, ow))
            k2, v2, ow = k2[order], v2[order], ow[order]
            start = np.r_[0, np.flatnonzero(ow[1:] != ow[:-1]) + 1] if len(ow) else np.empty(0, np.int64)
            rank = np.arange(len(ow)) - np.repeat(start, np.diff(np.r_[start, len(ow)]))
            t = rank < TOP
            out[wname][idx[ow[t]], rank[t]] = k2[t] % N_ITEMS
            sc[wname][idx[ow[t]], rank[t]] = v2[t]
    return out, sc


def recall(f, books):
    return float((books == f.y[:, None]).any(1).mean())


class Graphs:
    """fold 하나의 사건, 개수 행렬, 그래프를 판 설정마다 만들어 둔다."""

    def __init__(self, f, k):
        self.f, self.k = f, k
        self.n_u = int(max(np.max(f.all_users), np.max(f.users)) + 1)
        self.H = Hist(f, self.n_u)
        self.ev, self.L, self.g, self.cache = {}, {}, {}, {}

    def events(self, m):
        if m not in self.ev:
            u, v, lag, b = pairs(self.f, m)
            self.ev[m] = (u, v, lag, b)
            self.L[m] = count(u, v, self.n_u)
            self.g[m] = lead_rate(u, v, b, self.n_u)
            log(f"fold{self.k} M {m}: 사건 {len(u):,}개, 짝 {self.L[m].nnz:,}개")
        return self.ev[m]

    def base(self, m, cal, kind="lead"):
        if kind == "tribe":
            # 방향을 쓰지 않으므로 같은 날 쌍도 넣는다(지연 0일 이상 TRIBE일 이하)
            u, v, _, _ = pairs(self.f, m, TRIBE, 0)
            A = count(u, v, self.n_u)
            return A + A.T
        self.events(m)
        A = calibrate(self.L[m], self.g[m]) if cal else self.L[m]
        return A.T.tocsr() if kind == "rev" else A

    def graph(self, m, cal, hop, k, kind="lead"):
        key = (m, cal, hop, k, kind)
        if key not in self.cache:
            F = topk(self.base(m, cal, kind), k)
            self.cache[key] = F if hop == 1 else hop2(F, k)
        return self.cache[key]


def name(m, cal, hop, k, w, kind="lead"):
    return f"{kind}_m{m}_{'cal' if cal else 'raw'}_h{hop}_k{k}_{w}"


def parse(n):
    kind, m, cal, h, k, w = n.split("_")
    return int(m[1:]), cal == "cal", int(h[1:]), int(k[1:]), w, kind


def genre_graphs(gr, m, cal, hop, k):
    """LLM 장르 첫 값(서버 results/llm_attr/attrs.pkl)마다 그 장르 책 사건만 센 그래프를 옆으로 붙이고(맨 끝은 전체 그래프),
    대상 사용자마다 마지막 책 장르 그래프의 열 번호를 낸다. 장르가 없는 책이면 전체 그래프 열을 쓴다."""
    attrs = pd.read_pickle("results/llm_attr/attrs.pkl").attr.reindex(range(N_ITEMS)).tolist()
    gen = [a["genre"][0] if isinstance(a, dict) and isinstance(a.get("genre"), list) and a["genre"] else None for a in attrs]
    codes, uniq = pd.factorize(pd.Series(gen, dtype=object), use_na_sentinel=True)
    u, v, _, b = gr.events(m)
    blocks = []
    for gi in range(len(uniq)):
        ok = codes[b] == gi
        A = count(u[ok], v[ok], gr.n_u)
        F = topk(calibrate(A, gr.g[m]) if cal else A, k)
        blocks.append(F if hop == 1 else hop2(F, k))
    G = sp.hstack(blocks + [gr.graph(m, cal, hop, k)]).tocsc()
    me = np.asarray(gr.f.users, np.int64)
    gc = codes[np.array([x[-1] for x in gr.f.seq])]
    log(f"fold{gr.k} 장르 그래프 {len(uniq)}개, 마지막 책 장르 있는 사용자 {(gc >= 0).mean():.3f}")
    return G, np.where(gc >= 0, gc * gr.n_u + me, len(uniq) * gr.n_u + me)


def run(gr, n):
    """판 이름 하나의 상위 TOP과 점수."""
    m, cal, hop, k, w, kind = parse(n)
    if kind == "genre":
        G, pick = genre_graphs(gr, m, cal, hop, k)
        out, sc = score(gr.f, gr.H, G, [w], pick)
    else:
        out, sc = score(gr.f, gr.H, gr.graph(m, cal and kind != "tribe", hop, k, kind), [w])
    return out[w], sc[w]


def lag_eda(gr, m, cal, k, kind="lead"):
    """고른 판 그래프의 1-hop 선도 짝(대상 사용자마다 그 판이 쓰는 열의 상위 k명, 장르 판이면 마지막 책 장르 그래프)과
    공동 독서 수 구간을 맞춘 무작위 짝의 절댓값 지연 분위수."""
    u, v, lag, _ = gr.events(m)
    pk = np.minimum(u, v) * gr.n_u + np.maximum(u, v)
    uk, inv, cnt = np.unique(pk, return_inverse=True, return_counts=True)
    me = np.asarray(gr.f.users, np.int64)
    if kind == "genre":
        G, pick = genre_graphs(gr, m, cal, 1, k)
        g = sp.csc_matrix(G)[:, pick]
    else:
        g = sp.csc_matrix(gr.graph(m, cal, 1, k, kind))[:, me]
    lu = g.indices.astype(np.int64)
    lv = np.repeat(me, np.diff(g.indptr))
    lead = np.unique(np.minimum(lu, lv) * gr.n_u + np.maximum(lu, lv))
    is_lead = np.isin(uk, lead)
    rng = np.random.default_rng(0)
    res = {}
    for a, z in BINS:
        inb = (cnt >= a) & ((cnt <= z) if z else True)
        li, ri = np.flatnonzero(inb & is_lead), np.flatnonzero(inb & ~is_lead)
        if not len(li) or not len(ri):
            continue
        ri = rng.choice(ri, min(len(ri), len(li)), replace=False)
        q = {}
        for nm, sel in (("lead", li), ("random", ri)):
            x = lag[np.isin(inv, sel)]
            q[nm] = {"pairs": int(len(sel)), "events": int(len(x)),
                     **{f"q{p}": float(np.percentile(x, p)) for p in (25, 50, 75, 90)}}
        q["median_ratio"] = q["lead"]["q50"] / max(q["random"]["q50"], 1e-9)
        res[f"{a}-{z or ''}"] = q
    return res


def main():
    R.mkdir(parents=True, exist_ok=True)
    W = list(weights())
    res = {"fold5": {}, "fold7": {}}
    g5 = Graphs(Fold(SELECT), SELECT)
    for m in MS:
        for cal in (False, True):
            for k in KS:
                for hop in HOPS:
                    out, _ = score(g5.f, g5.H, g5.graph(m, cal, hop, k), W)
                    for w in W:
                        res["fold5"][name(m, cal, hop, k, w)] = recall(g5.f, out[w])
                    log(f"fold5 M {m} {'보정' if cal else '원'} hop {hop} K {k}: "
                        + ", ".join(f"{w} {res['fold5'][name(m, cal, hop, k, w)]:.4f}" for w in W))
    best = max(res["fold5"], key=res["fold5"].get)
    m, cal, hop, k, w, _ = parse(best)
    # fold5 1위 설정의 장르 판을 고르기에 넣는다
    gn = name(m, cal, hop, k, w, "genre")
    res["fold5"][gn] = recall(g5.f, run(g5, gn)[0])
    top = sorted(res["fold5"], key=res["fold5"].get, reverse=True)[:TOP_CONFIRM]
    g7 = Graphs(Fold(CONFIRM), CONFIRM)
    for n in top:
        res["fold7"][n] = recall(g7.f, run(g7, n)[0])
        log(f"fold7 {n} {res['fold7'][n]:.4f}")
    del g7
    # fold7에서 fold5 1위가 상위 3개 중 1위가 아니면 두 fold 평균 1위를 고른다(experiments/hub_emb.py와 같은 절차)
    pick = top[0] if max(res["fold7"], key=res["fold7"].get) == top[0] else max(top, key=lambda n: res["fold5"][n] + res["fold7"][n])
    res["chosen"] = pick
    # 대조군과 지연 분포는 최종 고른 판의 설정으로 낸다
    m, cal, hop, k, w, kind = parse(pick)
    res["fold5_controls"] = {c: recall(g5.f, run(g5, name(m, cal, hop, k, w, c))[0]) for c in ("tribe", "rev")}
    log(f"fold5 고른 판 {pick} {res['fold5'][pick]:.4f}, 대조군 {res['fold5_controls']}")
    res["lag"] = lag_eda(g5, m, cal, k, kind)
    json.dump(res["lag"], open(R / "lag.json", "w"), indent=1)
    log(f"지연 분포: {json.dumps(res['lag'])}")
    del g5
    os.environ.pop("USERS", None)
    g1 = Graphs(Fold(REPORT, np.load("results/blend/e036_top1.npz")["users"]), REPORT)
    res["fold1_paths"] = {}
    for role, n in (("chosen", pick), ("tribe", name(m, cal, hop, k, w, "tribe")), ("rev", name(m, cal, hop, k, w, "rev"))):
        books, sc = run(g1, n)
        path = R / f"{n}_top1.npz"
        np.savez(path, users=g1.f.users, books=books, scores=sc)
        res["fold1_paths"][role] = str(path)
        log(f"fold1 {role} {n}: 후보 0개 사용자 {(books[:, 0] < 0).mean():.3f}")
    # 1차 검사 지표(experiments/hub_emb.py check, first_check와 같은 기준 blend와 풀 밖 회수)
    from experiments.hub_emb import check
    chk = check(list(res["fold1_paths"].values()))
    res["fold1"] = {r: {x: y for x, y in chk[p].items() if x not in ("per", "got_u")} for r, p in res["fold1_paths"].items()}
    json.dump(res, open(R / "select.json", "w"), indent=1)
    log(f"고른 판 {pick}, fold1 {json.dumps(res['fold1'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
