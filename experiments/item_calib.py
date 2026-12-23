"""아이템별 점수 보정 묶음 ical(Aiolli, Million Song Dataset Challenge 2013).

참조 fold(학습 fold 3, 4, 6 중 대상 fold가 아닌 fold)의 후보 행에서 책마다 후보에 든 수와 정답 수, 정답 행의 sas14_rank,
blend_rank, efall_rank 분포를 세고 대상 후보 행마다 아래 열을 낸다. 같은 사용자의 참조 행은 빼고 센다.
  cb_cr: 후보 전환율(정답 수 / 후보 수)을 무리 prior 쪽으로 축소한 값
  cb_npos: 참조 fold당 정답 수
  cb_{sas,bl,ef}_pct: 책 정답 순위 분포와 무리 정답 순위 분포를 정답 수 대 a로 섞은 분포에서 후보 순위와 같거나 나쁜 순위의 비율
  cb_{sas,bl,ef}_lr: 후보 log 순위에서 같은 방식으로 축소한 정답 평균 log 순위를 뺀 값
무리는 전체, 인기 구간(행의 log2(1 + i_pop)), 출판사 무리, 시리즈 길이 무리다.

refs: 후보 표 cand{j}.pkl에서 참조 행을 ref{j}.npz로 뽑는다(FOLDS로 fold를 고른다, 기본 346).
select: 참조 fold 4, 6으로 fold 3 행을 재어 cb_cr의 (무리, a)는 후보 행 log loss로, 순위 열의 (무리, a)는 모델마다 정답 행
        log 순위 제곱 오차로 고르고, a가 범위 끝이면 넓혀 select.json에 쓴다.
cand_cols: select.json 판으로 fold k 후보 행의 열을 낸다(experiments/rerank.py ical).

서버: python -u -m experiments.item_calib refs results/rerank3   (OUT으로 결과 폴더)
      python -u -m experiments.item_calib select
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cf import N_ITEMS
from src.data import load_books
from src.features import normalize_publisher, parse_series

R = Path(os.environ.get("OUT", "results/item_calib"))
TRAIN = (3, 4, 6)
SELECT, SELECT_REFS = 3, (4, 6)
RANKS = {"sas": "sas14_rank", "bl": "blend_rank", "ef": "efall_rank"}
AS = (1, 3, 10, 30, 100)  # 축소 강도 격자
WIDE_A = (0.3, 300)  # 범위 끝에서 골리면 처음 재는 값, 그다음은 3배나 3분의 1
PRIORS = ("all", "pop", "pub", "ser")
POP_MAX = 15  # 인기 구간 상한
PUB_MIN = 100  # 출판사 무리로 따로 두는 최소 catalog 책 수
SER_EDGES = (1, 3, 6, 21)  # 시리즈 길이 무리 경계(권 수)
KEY = 1 << 20  # 순위 정렬 키 폭
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f}분] {msg}", flush=True)


def refs(out):
    R.mkdir(parents=True, exist_ok=True)
    for j in map(int, os.environ.get("FOLDS", "346")):
        c = pd.read_pickle(out / f"cand{j}.pkl")
        users = np.load(out / f"y{j}.npz")["users"]
        np.savez(R / f"ref{j}.npz", uid=np.asarray(users)[c.u.to_numpy()].astype(np.int64), book=c.book.to_numpy().astype(np.int64),
                 label=(c.label.to_numpy() == 1), pop=c.i_pop.to_numpy().astype(np.float32),
                 **{m: c[col].to_numpy().astype(np.float32) for m, col in RANKS.items()})
        log(f"ref{j}: 행 {len(c):,}, 정답 {int((c.label == 1).sum()):,}, 순위 결측 "
            + ", ".join(f"{m} {c[col].isna().mean():.4f}" for m, col in RANKS.items()))


def book_groups():
    """책별 출판사 무리(catalog 책 PUB_MIN권 이상인 정규화 출판사, 나머지 0)와 시리즈 길이 무리(0은 시리즈 없음)."""
    bk = load_books().sort_values("book_id").reset_index(drop=True)
    assert (bk.book_id.to_numpy() == np.arange(N_ITEMS)).all()
    pub = bk.publisher.map(normalize_publisher)
    vc = pub.value_counts()
    keep = list(vc.index[vc >= PUB_MIN])
    g_pub = (pd.Categorical(pub.where(pub.isin(keep)), categories=keep).codes + 1).astype(np.int64)
    key = bk.title.map(lambda t: (ps := parse_series(t)) and ps[0] if isinstance(t, str) else None)
    n = key.map(key.value_counts()).fillna(0).to_numpy()
    g_ser = np.searchsorted(SER_EDGES, n, side="right").astype(np.int64)
    return {"pub": g_pub, "ser": g_ser}


def row_group(kind, book, pop, G):
    if kind == "all":
        return np.zeros(len(book), np.int64)
    if kind == "pop":
        return np.minimum(np.log2(1 + pop).astype(np.int64), POP_MAX)
    return G[kind][book]


def irank(r):
    return np.round(r).astype(np.int64)


class Ref:
    """참조 fold 묶음의 책별, 무리별 통계."""

    def __init__(self, J, G):
        d = [np.load(R / f"ref{j}.npz") for j in J]
        cat = lambda k: np.concatenate([x[k] for x in d])
        self.n_f, self.G = len(J), G
        self.uid, self.book, self.lab, self.pop = cat("uid"), cat("book"), cat("label"), cat("pop")
        self.r = {m: cat(m) for m in RANKS}
        key = self.uid * N_ITEMS + self.book
        o = np.argsort(key, kind="stable")
        self.key, self.cs = key[o], np.concatenate([[0], np.cumsum(self.lab[o])])
        p = np.flatnonzero(self.lab)
        pk = key[p]
        po = np.argsort(pk, kind="stable")
        # 같은 사용자는 같은 책을 두 번 정답으로 갖지 않는다
        assert (np.diff(pk[po]) > 0).all()
        self.pkey, self.prow = pk[po], p[po]
        self.C = np.bincount(self.book, minlength=N_ITEMS).astype(np.float64)
        self.P = np.bincount(self.book[p], minlength=N_ITEMS).astype(np.float64)
        self.pos = {}
        for m in RANKS:
            q = p[np.isfinite(self.r[m][p])]
            lr = np.log(self.r[m][q])
            ik = np.sort(self.book[q] * KEY + irank(self.r[m][q]))
            self.pos[m] = {"rows": q, "n": np.bincount(self.book[q], minlength=N_ITEMS).astype(np.float64),
                           "s": np.bincount(self.book[q], lr, minlength=N_ITEMS), "ik": ik}
        self.cache = {}

    def target(self, uid, book, pop, ranks):
        """대상 행의 같은 사용자 참조 몫(후보 수, 정답 수, 정답 행 순위)."""
        key = uid * N_ITEMS + book
        lo, hi = np.searchsorted(self.key, key, "left"), np.searchsorted(self.key, key, "right")
        j = np.minimum(np.searchsorted(self.pkey, key), len(self.pkey) - 1)
        hit = self.pkey[j] == key
        own = {m: np.where(hit, self.r[m][self.prow[j]], np.nan) for m in RANKS}
        return {"book": book, "pop": pop, "r": ranks, "c_own": (hi - lo).astype(np.float64),
                "p_own": (self.cs[hi] - self.cs[lo]).astype(np.float64), "own": own}

    def groups(self, kind, rows):
        return row_group(kind, self.book[rows], self.pop[rows], self.G)

    def conv_prior(self, kind):
        """무리별 전환율 평균과 beta-binomial moment 축소 강도."""
        if ("conv", kind) not in self.cache:
            g = self.groups(kind, np.arange(len(self.book)))
            ng = int(g.max()) + 1
            C = np.bincount(g, minlength=ng).astype(np.float64)
            P = np.bincount(g[self.lab], minlength=ng).astype(np.float64)
            mu = np.where(C > 0, P / np.maximum(C, 1), P.sum() / C.sum())
            # (무리, 책) 칸의 후보 수와 정답 수
            cell = g * N_ITEMS + self.book
            uc, inv = np.unique(cell, return_inverse=True)
            n = np.bincount(inv).astype(np.float64)
            k = np.bincount(inv, self.lab.astype(np.float64))
            gc = uc // N_ITEMS
            s2 = np.bincount(gc, n * (k / n - mu[gc]) ** 2, minlength=ng) / np.maximum(np.bincount(gc, n, minlength=ng), 1)
            noise = mu * (1 - mu) * np.bincount(gc, minlength=ng) / np.maximum(np.bincount(gc, n, minlength=ng), 1)
            v = s2 - noise
            am = np.where(v > 0, mu * (1 - mu) / np.maximum(v, 1e-12) - 1, 1e6)
            self.cache[("conv", kind)] = (mu, np.clip(am, 1e-3, 1e6))
        return self.cache[("conv", kind)]

    def cr(self, t, kind, a):
        mu, am = self.conv_prior(kind)
        g = row_group(kind, t["book"], t["pop"], self.G)
        g = np.minimum(g, len(mu) - 1)
        a = am[g] if a == "moment" else a
        C = self.C[t["book"]] - t["c_own"]
        P = self.P[t["book"]] - t["p_own"]
        return ((P + a * mu[g]) / (C + a)).astype(np.float32)

    def rank_prior(self, m, kind):
        """무리별 정답 log 순위 합, 수, 정렬 키."""
        if (m, kind) not in self.cache:
            q = self.pos[m]["rows"]
            g = self.groups(kind, q)
            ng = int(g.max()) + 1 if len(g) else 1
            lr = np.log(self.r[m][q])
            n = np.bincount(g, minlength=ng).astype(np.float64)
            s = np.bincount(g, lr, minlength=ng)
            glob = lr.mean()
            mu = np.where(n > 0, s / np.maximum(n, 1), glob)
            self.cache[(m, kind)] = (n, mu, np.sort(g * KEY + irank(self.r[m][q])))
        return self.cache[(m, kind)]

    def mu(self, t, m, kind, a, rows=None):
        """축소한 정답 평균 log 순위."""
        rows = slice(None) if rows is None else rows
        b, own = t["book"][rows], t["own"][m][rows]
        _, gmu, _ = self.rank_prior(m, kind)
        g = np.minimum(row_group(kind, b, t["pop"][rows], self.G), len(gmu) - 1)
        hit = np.isfinite(own)
        n = self.pos[m]["n"][b] - hit
        s = self.pos[m]["s"][b] - np.where(hit, np.log(np.where(hit, own, 1)), 0)
        return (s + a * gmu[g]) / (n + a), n, g

    def pct(self, t, m, kind, a):
        r = t["r"][m]
        ok = np.isfinite(r)
        out = np.full(len(r), np.nan, np.float32)
        b, ri, own = t["book"][ok], irank(r[ok]), t["own"][m][ok]
        _, n, g = self.mu(t, m, kind, a, ok)
        ik = self.pos[m]["ik"]
        ci = np.searchsorted(ik, b * KEY + KEY) - np.searchsorted(ik, b * KEY + ri)
        ci = ci - (np.isfinite(own) & (np.round(np.where(np.isfinite(own), own, 0)) >= ri))
        gn, _, gk = self.rank_prior(m, kind)
        cg = np.searchsorted(gk, g * KEY + KEY) - np.searchsorted(gk, g * KEY + ri)
        fg = np.where(gn[g] > 0, cg / np.maximum(gn[g], 1), 0.5)
        out[ok] = (ci + a * fg) / (n + a)
        return out

    def lr(self, t, m, kind, a):
        r = t["r"][m]
        mu, _, _ = self.mu(t, m, kind, a)
        return (np.log(r) - mu).astype(np.float32)


def load_target(j):
    d = np.load(R / f"ref{j}.npz")
    return d["uid"], d["book"], d["label"], d["pop"], {m: d[m] for m in RANKS}


def select():
    G = book_groups()
    uid, book, lab, pop, ranks = load_target(SELECT)
    ref = Ref(SELECT_REFS, G)
    t = ref.target(uid, book, pop, ranks)
    log(f"fold{SELECT} 대상 행 {len(book):,}, 정답 {int(lab.sum()):,}, 참조 fold {SELECT_REFS} 행 {len(ref.book):,}, 같은 사용자 몫 후보 {t['c_own'].sum():,.0f}, 정답 {t['p_own'].sum():,.0f}")
    res = {"cr": {}, **{m: {} for m in RANKS}}

    def cr_loss(kind, a):
        x = np.clip(ref.cr(t, kind, a).astype(np.float64), 1e-7, 1 - 1e-7)
        return float(-np.mean(np.where(lab, np.log(x), np.log(1 - x))))

    def rk_err(m, kind, a):
        rows = lab & np.isfinite(ranks[m])
        mu, _, _ = ref.mu(t, m, kind, a, rows)
        return float(np.mean((np.log(ranks[m][rows]) - mu) ** 2))

    def run(target, f, extra=()):
        def ev(kind, a):
            n = f"{kind}_{a}"
            if n not in res[target]:
                res[target][n] = f(kind, a)
                log(f"{target} {n}: {res[target][n]:.6f}")
            return res[target][n]
        best = min([(kind, a) for kind in PRIORS for a in (*AS, *extra)], key=lambda c: ev(*c))
        # a가 범위 끝이면 넓힌 값이 더 낫지 않을 때까지 넓힌다
        lo, hi = min(AS), max(AS)
        while best[1] in (lo, hi):
            if best[1] == hi:
                hi = new = WIDE_A[1] if hi == max(AS) else hi * 3
            else:
                lo = new = WIDE_A[0] if lo == min(AS) else lo / 3
            nb = min([best, (best[0], new)], key=lambda c: ev(*c))
            if nb is best:
                break
            best = nb
        res[f"{target}_chosen"] = {"kind": best[0], "a": best[1]}
        log(f"{target} 고른 판 {best}")

    run("cr", cr_loss, ("moment",))
    for m in RANKS:
        run(m, lambda kind, a, m=m: rk_err(m, kind, a))
    mu, am = ref.conv_prior(res["cr_chosen"]["kind"])
    res["cr_prior"] = {"mu": mu.tolist(), "a_moment": am.tolist()}
    json.dump(res, open(R / "select.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def cand_cols(k, users, c):
    """fold k 후보 표 c(u는 users 순서)의 ical 열."""
    sel = json.load(open(R / "select.json", encoding="utf-8"))
    J = tuple(j for j in TRAIN if j != k)
    ref = Ref(J, book_groups())
    book = c.book.to_numpy().astype(np.int64)
    ranks = {m: c[col].to_numpy().astype(np.float32) for m, col in RANKS.items()}
    t = ref.target(np.asarray(users)[c.u.to_numpy()].astype(np.int64), book, c.i_pop.to_numpy().astype(np.float32), ranks)
    print(f"fold{k} 참조 fold {J}, 같은 사용자 몫 후보 {t['c_own'].sum():,.0f}, 정답 {t['p_own'].sum():,.0f}", flush=True)
    s = sel["cr_chosen"]
    cols = {"cb_cr": ref.cr(t, s["kind"], s["a"]),
            "cb_npos": ((ref.P[book] - t["p_own"]) / ref.n_f).astype(np.float32)}
    for m in RANKS:
        s = sel[f"{m}_chosen"]
        cols[f"cb_{m}_pct"] = ref.pct(t, m, s["kind"], s["a"])
        cols[f"cb_{m}_lr"] = ref.lr(t, m, s["kind"], s["a"])
    return cols


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "refs":
        refs(Path(sys.argv[2]))
    else:
        {"select": select}[cmd]()
