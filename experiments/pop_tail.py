"""전체 인기 상위를 뺀 시점 인기 출처의 1차 검사.

사용자 마지막 입력 뒤 W주 기록 수(DecayPop, 앞 4주 판 포함)에서 fold 입력 전체 기록 수 상위 N위 안 책을 빼거나(cut)
전체 기록 수의 β승으로 나눠(pen) 본 책을 뺀 상위 50권을 낸다. 1단계는 점수 꼴과 폭 21판을 fold4 후보 풀
(results/rerank3/cand4.pkl) 밖 정답 회수로 재고, 1위가 범위 끝이면 한 단계 넓힌 판을 더 잰다. 2단계는 1위 설정 위에
활동량 가중, 인기 성향 구간, 독자 계열, 출판사, 이력 저자 제외, 사용자 시점 head, 인기 성향 무리, 이력 길이 판을 하나씩 얹는다.
전체 상위 3개를 fold6 풀에서 다시 재 고르고, 고른 판과 대조군(시점 없는 꼬리 인기, head를 빼지 않은 뒤 52주 인기)의
fold1 상위 50을 experiments.first_check로 넘기며, 대리 지표(정답이 이력 저자 밖이고 인기 1000위 밖)를 fold1에서 잰다.

서버: python -u -m experiments.pop_tail            (select.json, <판>_top1.npz)
USERS로 fold4, fold6 대상 사용자를 앞 N명으로 줄이고(표본 실행), OUT으로 결과 폴더를 바꾼다. fold1 출력은 늘 전체 사용자다.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cand_sources import Fold, top_unseen
from src.cf import N_ITEMS
from src.data import load_books
from src.features import reader_group

R = Path(os.environ.get("OUT", "results/pop_tail"))
DAY = 86400
NS = (300, 1000, 3000)  # head 폭
WS = (26, 52, 104)  # 뒤 창(주)
WIDE_N = {300: 100, 3000: 10000}  # 범위 끝에서 골라질 때 넓히는 판
WIDE_W = {26: 13, 104: 208}
BETAS = (0.5, 1)  # 벌점 지수
MIN_CNT = 3  # 벌점 판의 최소 뒤 창 기록 수
ACT_ADD = 2  # 활동량 가중 1 / log(ACT_ADD + n)
N_BINS = 5  # 인기 성향 구간 수
N_PUB = 3  # 이력 상위 출판사 수
DECAY_M, MONTH = 6, 30  # DecayPop 달 수와 한 달 일수
PRE_W = 4  # 앞 창(주)
HEAD_SHARE = 0.2  # head 책 경계(누적 기록 몫)
LEN_SHARE = 0.5  # 이력 길이 하위 몫
PROXY_N = 1000  # 대리 지표의 인기 경계
TOP = 50
TOP_CONFIRM = 3
SELECT, CONFIRM, REPORT = 4, 6, 1
MODS = ("act", "bin", "grp", "pub", "author", "thead", "niche", "niche2", "short")
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f}분] {msg}", flush=True)


def name(c):
    s = f"{c['fam']}_{c['kind']}"
    s += f"_b{c['beta']}" if c["fam"] == "pen" else f"_n{c['n']}"
    if c["kind"] == "after":
        s += f"_w{c['w']}"
    return s + (f"_{c['mod']}" if c.get("mod") else "")


class Counts:
    """책별 기록 가중 합을 날짜 누적으로 둔 표."""

    def __init__(self, days, d, b, w):
        C = np.zeros((len(days), N_ITEMS), np.float32)
        np.add.at(C, (np.searchsorted(days, d), b), w.astype(np.float32))
        self.C, self.days = np.cumsum(C, 0), days

    def upto(self, day):
        i = np.searchsorted(self.days, day, "right") - 1
        return self.C[i].astype(np.float64) if i >= 0 else np.zeros(N_ITEMS)


def window(cnt, d, kind, w):
    """사용자 마지막 입력 날 d 기준 창의 기록 수. after는 (d, d + 7w]일, decay는 뒤 달마다 e^-m 가중, pre는 (d - 28, d]일."""
    if kind == "after":
        return cnt.upto(d + 7 * w) - cnt.upto(d)
    if kind == "decay":
        return sum(np.exp(-m) * (cnt.upto(d + MONTH * (m + 1)) - cnt.upto(d + MONTH * m)) for m in range(DECAY_M))
    return cnt.upto(d) - cnt.upto(d - 7 * PRE_W)


class Src:
    """fold k의 입력 이력으로 만든 누적 표와 사용자 속성."""

    def __init__(self, k, users):
        self.k, self.f = k, (f := Fold(k, users))
        h = f.h
        self.d_rec, self.b_rec, u_rec = h.ts.to_numpy() // DAY, h.book_id.to_numpy(), h.user_id.to_numpy()
        self.days = np.unique(self.d_rec)
        self.tot = np.bincount(self.b_rec, minlength=N_ITEMS).astype(np.float64)
        order = np.argsort(-self.tot, kind="stable")
        self.rank = np.empty(N_ITEMS, np.int64)
        self.rank[order] = np.arange(1, N_ITEMS + 1)
        self.ud = f.last_ts // DAY
        bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
        self.author = bk.author.to_numpy()
        self.a_code = pd.factorize(self.author)[0]
        pub = bk.publisher.fillna("").to_numpy()
        self.pub_code = pd.factorize(pub)[0]
        self.pub_top = [pd.Series(self.pub_code[s][pub[s] != ""]).value_counts().index[:N_PUB].to_numpy() for s in f.seq]
        # 사용자 속성(입력 이력 전체 사용자): 활동량, 인기 성향 구간, 독자 계열
        lp = np.log1p(self.tot)
        g = pd.DataFrame({"u": u_rec, "x": lp[self.b_rec]}).groupby("u").x
        n_rec = g.size()
        prop = g.mean()
        prop_bin = pd.Series(pd.qcut(prop.rank(method="first"), N_BINS, labels=False), index=prop.index)
        grp = reader_group(h, bk).reindex(prop.index).fillna("unknown")
        self.rec_attr = {"act": 1.0 / np.log(ACT_ADD + n_rec.reindex(u_rec).to_numpy()),
                         "bin": prop_bin.reindex(u_rec).to_numpy(), "grp": grp.reindex(u_rec).to_numpy()}
        self.user_attr = {"bin": prop_bin.reindex(f.users).to_numpy(), "grp": grp.reindex(f.users).to_numpy()}
        # 인기 성향 무리(이력 속 head 책 비율의 같은 크기 세 무리)와 이력 길이
        cum = np.cumsum(self.tot[order]) / self.tot.sum()
        head_book = np.zeros(N_ITEMS, bool)
        head_book[order[cum <= HEAD_SHARE]] = True
        hr = np.array([head_book[s].mean() for s in f.seq])
        q = np.quantile(hr, [1 / 3, 2 / 3])
        self.niche, self.niche2 = hr <= q[0], hr <= q[1]
        ln = np.array([len(s) for s in f.seq])
        self.short = ln <= np.quantile(ln, LEN_SHARE)
        self.tables = {}

    def table(self, key):
        if key not in self.tables:
            if key == "plain":
                w, m = np.ones(len(self.b_rec)), slice(None)
            elif key == "act":
                w, m = self.rec_attr["act"], slice(None)
            else:
                m = self.rec_attr[key[0]] == key[1]
                w = np.ones(int(m.sum()))
            self.tables[key] = Counts(self.days, self.d_rec[m], self.b_rec[m], w)
        return self.tables[key]

    def head(self, n):
        return np.flatnonzero(self.rank <= n)

    def run(self, c):
        """판 c의 사용자별 상위 TOP(books, scores). 빈 칸은 -1."""
        f, mod = self.f, c.get("mod")
        books, scores = np.full((f.n, TOP), -1, np.int64), np.zeros((f.n, TOP), np.float32)
        active = {"niche": self.niche, "niche2": self.niche2, "short": self.short}.get(mod, np.ones(f.n, bool))
        if c["fam"] == "static":  # 시점 없는 꼬리 인기
            v0 = self.tot.copy()
            v0[self.head(c["n"])] = 0
        hd = self.head(c["n"]) if c["fam"] == "cut" else None
        cache = {}
        for i in np.argsort(self.ud, kind="stable"):
            if not active[i]:
                continue
            d, seen = self.ud[i], self.f.seq[i]
            if c["fam"] == "static":
                v = v0
            else:
                key = (mod, self.user_attr[mod][i]) if mod in ("bin", "grp") else ("act" if mod == "act" else "plain")
                if (d, key) not in cache:
                    if cache and next(iter(cache))[0] != d:
                        cache = {}
                    v = window(self.table(key), d, c["kind"], c.get("w"))
                    if mod == "thead":  # 사용자 시점까지 누적 기록 수로 head를 정한다
                        base = self.table("plain").upto(d)
                        cut = np.argpartition(-base, c["n"] - 1)[:c["n"]] if c["fam"] == "cut" else None
                    else:
                        base, cut = self.tot, hd
                    if c["fam"] == "cut":
                        v = v.copy()
                        v[cut] = 0
                    else:
                        v = np.where(v >= MIN_CNT, v / np.maximum(base, 1) ** c["beta"], 0)
                    cache[(d, key)] = v
                v = cache[(d, key)]
            if mod == "pub":
                v = np.where(np.isin(self.pub_code, self.pub_top[i]), v, 0)
            elif mod == "author":
                m = np.zeros(self.a_code.max() + 1, bool)  # np.isin은 사용자마다 정렬해 느리다
                m[self.a_code[seen]] = True
                v = np.where(m[self.a_code], 0, v)
            idx = top_unseen(v, seen)
            books[i, :len(idx)], scores[i, :len(idx)] = idx, v[idx]
        return books, scores


def pool_out(s, books):
    """fold k 후보 풀(results/rerank3/cand{k}.pkl) 밖 정답 회수와 사용자당 새 후보 수, 출처 단독 recall@50."""
    f = s.f
    if not hasattr(s, "pool"):  # 풀 파일이 fold마다 약 26GB라 한 번만 읽는다
        c = pd.read_pickle(f"results/rerank3/cand{s.k}.pkl")[["u", "book", "label"]]
        c = c[c.u < f.n]
        s.pool = np.sort(c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy())
        s.in_pool = np.zeros(f.n, bool)
        s.in_pool[c.u[c.label == 1].to_numpy()] = True
        del c
    pool, in_pool = s.pool, s.in_pool
    keys = np.arange(f.n)[:, None] * N_ITEMS + books
    new = (books >= 0) & ~np.isin(keys, pool)
    hit = books == f.y[:, None]
    return {"풀 밖 회수": float((~in_pool & (new & hit).any(1)).mean()), "새 후보": float(new.sum(1).mean()),
            "recall50": float(hit.any(1).mean()), "풀 recall": float(in_pool.mean())}


def proxy(s, books):
    """정답이 이력 저자 밖이고 fold 입력 인기 PROXY_N위 밖인 사용자를 상위 50에서 맞힌 비율(전체 사용자 기준)."""
    f = s.f
    cond = np.array([s.author[y] not in set(s.author[q]) for y, q in zip(f.y, f.seq)]) & (s.rank[f.y] > PROXY_N)
    return float((cond & (books == f.y[:, None]).any(1)).mean())


def users_of(k):
    return np.load(f"results/blend/e036_top{k}.npz")["users"]


def main():
    R.mkdir(parents=True, exist_ok=True)
    res = {"fold4": {}, "fold6": {}}
    s4 = Src(SELECT, users_of(SELECT))
    log(f"fold4 준비: 사용자 {s4.f.n:,}명, 날짜 {len(s4.days):,}개")
    cfgs = {}

    def measure(c):
        n = name(c)
        cfgs[n] = c
        res["fold4"][n] = pool_out(s4, s4.run(c)[0])
        log(f"fold4 {n}: {json.dumps(res['fold4'][n], ensure_ascii=False)}")

    stage1 = ([dict(fam="cut", kind="after", n=n, w=w) for n in NS for w in WS]
              + [dict(fam="pen", kind="after", beta=b, w=w) for b in BETAS for w in WS]
              + [dict(fam="cut", kind=k, n=n) for k in ("decay", "pre") for n in NS])
    for c in stage1:
        measure(c)
    best = lambda names: max(names, key=lambda n: res["fold4"][n]["풀 밖 회수"])
    b1 = cfgs[best(list(res["fold4"]))]
    # 1위가 범위 끝이면 그 쪽으로 한 단계 넓힌 판을 같은 점수 꼴로 더 잰다
    wide = []
    if b1["fam"] == "cut" and b1["n"] in WIDE_N:
        wide.append(dict(b1, n=WIDE_N[b1["n"]]))
    if b1["kind"] == "after" and b1["w"] in WIDE_W:
        wide.append(dict(b1, w=WIDE_W[b1["w"]]))
    for c in wide:
        measure(c)
    res["stage1_wide"] = [name(c) for c in wide]
    b1 = cfgs[best(list(res["fold4"]))]
    res["stage1_best"] = name(b1)
    for m in MODS:
        measure(dict(b1, mod=m))
    top = sorted(res["fold4"], key=lambda n: res["fold4"][n]["풀 밖 회수"], reverse=True)[:TOP_CONFIRM]
    del s4
    s6 = Src(CONFIRM, users_of(CONFIRM))
    for n in top:
        res["fold6"][n] = pool_out(s6, s6.run(cfgs[n])[0])
        log(f"fold6 {n}: {json.dumps(res['fold6'][n], ensure_ascii=False)}")
    del s6
    g = lambda fold, n: res[fold][n]["풀 밖 회수"]
    # fold6에서 fold4 1위가 상위 3개 중 1위가 아니면 두 fold 평균 1위를 고른다(experiments/lead_graph.py와 같은 절차)
    pick = top[0] if max(top, key=lambda n: g("fold6", n)) == top[0] else max(top, key=lambda n: g("fold4", n) + g("fold6", n))
    res["chosen"] = pick
    c = cfgs[pick]
    n_ctrl = c.get("n", PROXY_N)
    ctrl = {"static": dict(fam="static", kind="none", n=n_ctrl), "pop52": dict(fam="cut", kind="after", n=0, w=52)}
    os.environ.pop("USERS", None)
    s1 = Src(REPORT, users_of(REPORT))
    res["fold1_paths"], res["proxy"] = {}, {}
    for role, cc in (("chosen", c), *ctrl.items(), ("d1", dict(fam="cut", kind="after", n=PROXY_N, w=52))):
        books, sc = s1.run(cc)
        res["proxy"][role] = proxy(s1, books)
        res[f"fold1_{role}"] = pool_out(s1, books)
        if role != "d1":
            path = R / f"{name(cc)}_top1.npz"
            np.savez(path, users=s1.f.users, books=books, scores=sc)
            res["fold1_paths"][role] = str(path)
        log(f"fold1 {role} {name(cc)}: 대리 지표 {res['proxy'][role]:.4f}, {json.dumps(res[f'fold1_{role}'], ensure_ascii=False)}, "
            f"후보 0개 사용자 {(books[:, 0] < 0).mean():.3f}")
    json.dump(res, open(R / "select.json", "w"), indent=1, ensure_ascii=False)
    log(f"고른 판 {pick}")


if __name__ == "__main__":
    main()
