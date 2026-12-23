"""꼬리 책 동시기 이웃.

fold 입력 이력에서 독자 수가 꼬리 문턱 이하인 책마다 기록 간격이 공동 독서 창 D일 안인 서로 다른 독자 쌍을 방향 없이 세고
(같은 날 쌍 포함), 열 정규화 뒤 사용자마다 상위 K명을 이웃으로 둔다. 초과 판(excess)은 같은 폭의 먼 간격(365일 이상
365 + D일 이하) 쌍 수를 빼고(0 아래는 0), 대조군(ctrl)은 먼 간격 쌍 수만으로 이웃을 고른다(Pálovics et al., RecSys 2014).
이웃이 사용자 마지막 기록 앞뒤에 읽은 책을 가중(앞뒤 90일, 365일 창, log 지연 1095일)으로 점수화한다(experiments/lead_graph.py score).

grid: fold5에서 정답이 이력 저자 밖이고 fold 입력 인기 1000위 밖인 사용자의 hit@50(experiments/pop_tail.py proxy와 같은 정의)으로
판을 고르고(범위 끝이면 넓힌다), 상위 3개를 fold7에서 다시 재어 고른 판과 같은 설정의 대조군을 select.json에 남긴다.
cand_cols: 고른 판으로 후보 행마다 ct_score, ct_max, ct_n, ct_post, ct_new를 낸다(experiments/rerank.py ctail).

서버: python -u -m experiments.tail_nbr grid      (OUT으로 결과 폴더, USERS로 대상 사용자를 앞 N명으로 줄인다)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from experiments.cand_sources import Fold
from experiments.lead_graph import BATCH, DAY, Hist, count, score, topk
from src.cf import N_ITEMS
from src.data import load_books
from src.features import first_author

R = Path(os.environ.get("OUT", "results/tail_nbr"))
SELECT, CONFIRM, REPORT = 5, 7, 1
WINDOWS = (7, 14, 30)  # 공동 독서 창(일)
MAX_READERS = (300, 1000)  # 꼬리 문턱(fold 입력 독자 수)
RANKS = ("raw", "excess")
KS = (30, 200)  # 이웃 수
NB_W = ("w90", "w365", "log1095")  # 이웃 책 가중
WIDE = {"D": (3, 60), "R": (100, 3000), "K": (10, 500)}  # 범위 끝에서 골리면 더 재는 값
CTRL = 365  # 대조 쌍 간격 시작(일)
POST = 90  # ct_post의 뒤 창(일)
PROXY_N = 1000  # 대리 지표의 인기 경계
TOP_CONFIRM = 3
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f}분] {msg}", flush=True)


def wfun(n):
    """이웃 책 가중 이름의 Δt(일, 절댓값) 함수."""
    if n.startswith("log"):
        z = int(n[3:])
        return lambda x: np.maximum(0, 1 - np.log1p(x) / np.log1p(z)).astype(np.float32)
    d = int(n[1:])
    return lambda x: (x <= d).astype(np.float32)


def name(c):
    return f"D{c['D']}_R{c['R']}_{c['rank']}_K{c['K']}_{c['w']}"


def tail_pairs(f, max_r, lo, hi):
    """fold 입력 독자 max_r명 이하 책에서 기록 간격이 lo일 이상 hi일 이하인 서로 다른 독자 쌍 (u, v)."""
    h = f.h[["user_id", "book_id", "ts"]]
    deg = np.bincount(h.book_id.to_numpy(), minlength=N_ITEMS)
    h = h[deg[h.book_id.to_numpy()] <= max_r].sort_values(["book_id", "ts", "user_id"], kind="stable")
    u, b, t = h.user_id.to_numpy(np.int64), h.book_id.to_numpy(np.int64), h.ts.to_numpy(np.float64) / DAY
    us, vs = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for d in range(1, len(b)):
        same = b[d:] == b[:-d]
        # 책 안은 시각 순이라 d칸 떨어진 같은 책 쌍이 없으면 더 먼 쌍도 없다
        if not same.any():
            break
        lag = t[d:] - t[:-d]
        ok = same & (lag >= lo) & (lag <= hi) & (u[d:] != u[:-d])
        us.append(u[:-d][ok])
        vs.append(u[d:][ok])
    return np.concatenate(us), np.concatenate(vs)


class Tail:
    """fold 하나의 입력 이력과 판 설정별 이웃 그래프."""

    def __init__(self, f):
        self.f = f
        self.n_u = int(max(np.max(f.all_users), np.max(f.users)) + 1)
        self.H = Hist(f, self.n_u)

    def counts(self, max_r, lo, hi):
        A = count(*tail_pairs(self.f, max_r, lo, hi), self.n_u)
        return (A + A.T).tocsr()

    def graph(self, c):
        if c["rank"] == "ctrl":
            A = self.counts(c["R"], CTRL, CTRL + c["D"])
        else:
            A = self.counts(c["R"], 0, c["D"])
            if c["rank"] == "excess":
                A = (A - self.counts(c["R"], CTRL, CTRL + c["D"])).tocsr()
                A.data = np.maximum(A.data, 0)
                A.eliminate_zeros()
        return topk(A, c["K"])


class Meter:
    """상위 50의 recall과 이력 저자 밖, 인기 PROXY_N위 밖 정답의 hit(experiments/pop_tail.py proxy와 같은 정의)."""

    def __init__(self, f):
        self.f = f
        author = load_books().author.to_numpy()
        deg = np.bincount(f.h.book_id.to_numpy(), minlength=N_ITEMS)
        rank = np.empty(N_ITEMS, np.int64)
        rank[np.argsort(-deg, kind="stable")] = np.arange(1, N_ITEMS + 1)
        self.cond = np.array([author[y] not in set(author[q]) for y, q in zip(f.y, f.seq)]) & (rank[f.y] > PROXY_N)

    def __call__(self, books):
        got = (books == self.f.y[:, None]).any(1)
        return {"recall": float(got.mean()), "proxy": float((self.cond & got).mean())}


def measure(T, M, c):
    out, _ = score(T.f, T.H, T.graph(c), [c["w"]], W={c["w"]: wfun(c["w"])})
    return M(out[c["w"]])


def grid():
    R.mkdir(parents=True, exist_ok=True)
    res, cfg = {"fold5": {}, "fold7": {}}, {}
    t5 = Tail(Fold(SELECT))
    m5 = Meter(t5.f)
    log(f"fold5 사용자 {t5.f.n:,}명, 대리 지표 대상 {m5.cond.mean():.4f}")

    def r5(c):
        n = name(c)
        if n not in res["fold5"]:
            cfg[n] = c
            res["fold5"][n] = measure(t5, m5, c)
            log(f"fold5 {n}: {res['fold5'][n]}")
        return res["fold5"][n]["proxy"]

    def pick(cs):
        return max(cs, key=r5)

    def widen(best, ax, vals):
        # 고른 값이 범위 끝이면 끝 밖 값(처음은 WIDE, 그다음은 2배나 절반)을 재고, 넓힌 값이 더 낫지 않을 때까지 되풀이한다
        lo, hi = vals[0], vals[-1]
        while best[ax] in (lo, hi):
            if best[ax] == hi:
                hi = new = WIDE[ax][1] if hi == vals[-1] else hi * 2
            else:
                lo = new = WIDE[ax][0] if lo == vals[0] else lo // 2
                if new < 1:
                    break
            nb = pick([best, {**best, ax: new}])
            if nb is best:
                break
            best = nb
        return best

    best = pick([dict(D=D, R=r, rank=rk, K=KS[0], w=NB_W[0]) for D in WINDOWS for r in MAX_READERS for rk in RANKS])
    best = widen(widen(best, "D", WINDOWS), "R", MAX_READERS)
    best = widen(pick([{**best, "K": K, "w": w} for K in KS for w in NB_W]), "K", KS)
    top = sorted(res["fold5"], key=lambda n: res["fold5"][n]["proxy"], reverse=True)[:TOP_CONFIRM]
    t7 = Tail(Fold(CONFIRM))
    m7 = Meter(t7.f)
    for n in top:
        res["fold7"][n] = measure(t7, m7, cfg[n])
        log(f"fold7 {n}: {res['fold7'][n]}")
    del t7
    # fold7에서 fold5 1위가 상위 3개 중 1위가 아니면 두 fold 합 1위를 고른다(experiments/lead_graph.py와 같은 절차)
    p7 = {n: res["fold7"][n]["proxy"] for n in top}
    chosen = top[0] if max(p7, key=p7.get) == top[0] else max(top, key=lambda n: res["fold5"][n]["proxy"] + p7[n])
    res["chosen_name"], res["chosen"] = chosen, cfg[chosen]
    ctrl = {**cfg[chosen], "rank": "ctrl"}
    res["control"] = {"name": name(ctrl), "fold5": measure(t5, m5, ctrl)}
    p = res["fold5"][chosen]["proxy"]
    res["control"]["ratio5"] = res["control"]["fold5"]["proxy"] / p if p > 0 else None
    log(f"고른 판 {chosen} {res['fold5'][chosen]}, 대조군 {res['control']}")
    del t5
    t1 = Tail(Fold(REPORT))
    m1 = Meter(t1.f)
    res["fold1"] = {"chosen": measure(t1, m1, cfg[chosen]), "control": measure(t1, m1, ctrl)}
    log(f"fold1 {res['fold1']}")
    json.dump(res, open(R / "select.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def cand_cols(k, users, c, u, b):
    """후보 행(u는 users 순서, b는 책)마다 고른 판 c의 이웃 가중 합(ct_score), 최댓값(ct_max), 가중이 양수인 이웃 사건 수(ct_n),
    사용자 마지막 기록 뒤 POST일 안 판(ct_post), 첫 저자가 이력 첫 저자 밖인 후보만 남긴 합(ct_new)."""
    T = Tail(Fold(k, users))
    f, H = T.f, T.H
    G = sp.csc_matrix(T.graph(c))
    wf = wfun(c["w"])
    me, last = np.asarray(f.users, np.int64), f.last_ts / DAY
    code = pd.factorize(load_books().author.map(first_author))[0].astype(np.int64)
    na = int(code.max()) + 1
    hist_auth = np.unique(np.concatenate([i * na + code[s] for i, s in enumerate(f.seq)]))
    order = np.argsort(u, kind="stable")
    bounds = np.searchsorted(u[order], np.arange(f.n + 1))
    cols = {n: np.zeros(len(u), np.float32) for n in ("ct_score", "ct_max", "ct_n", "ct_post")}
    for s0 in range(0, f.n, BATCH):
        e = min(s0 + BATCH, f.n)
        g = G[:, me[s0:e]]
        own = np.repeat(np.arange(e - s0), np.diff(g.indptr))
        lu = g.indices
        n = H.ptr[lu + 1] - H.ptr[lu]
        pos = np.repeat(H.ptr[lu], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        o, w0 = np.repeat(own, n), np.repeat(g.data, n)
        dt = H.t[pos] - last[s0:e][o]
        x = w0 * wf(np.abs(dt).astype(np.float32))
        xp = (w0 * ((dt > 0) & (dt <= POST))).astype(np.float32)
        ok = (x > 0) | (xp > 0)
        if not ok.any():
            continue
        key, x, xp = o[ok] * N_ITEMS + H.book[pos][ok], x[ok], xp[ok]
        srt = np.argsort(key, kind="stable")
        key, x, xp = key[srt], x[srt], xp[srt]
        uk, start = np.unique(key, return_index=True)
        rows = order[bounds[s0]:bounds[e]]
        ck = (u[rows] - s0) * N_ITEMS + b[rows]
        j = np.minimum(np.searchsorted(uk, ck), len(uk) - 1)
        hit = uk[j] == ck
        r, j = rows[hit], j[hit]
        cols["ct_score"][r] = np.add.reduceat(x, start)[j]
        cols["ct_max"][r] = np.maximum.reduceat(x, start)[j]
        cols["ct_n"][r] = np.add.reduceat((x > 0).astype(np.float32), start)[j]
        cols["ct_post"][r] = np.add.reduceat(xp, start)[j]
    new = ~np.isin(u * na + code[b], hist_auth)
    cols["ct_new"] = np.where(new, cols["ct_score"], 0).astype(np.float32)
    return cols


if __name__ == "__main__":
    {"grid": grid}[sys.argv[1]]()
