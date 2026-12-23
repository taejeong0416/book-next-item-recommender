"""학습 없는 그래프 모델(2-hop transition, RP3beta)과 transition 비교.

서버 CPU: python -u -m experiments.graph_cf results/graph 로 3개 fold를 병렬로 돌린다. 기준은 transition이다.
- 2-hop: transition 점수 상위 20개 책 b에서 다시 다음 책 표를 한 번 더 따라가 s(b) x P(c|b)를 γ배로 더한다
- RP3beta: 공개 구현 기본값(alpha 1, beta 0.6, topK 100). 전체 이력 합과 끝에서 20권 1/j 가중 합
결과 폴더에 fold별 transition 상위 100개 후보와 점수(e010_top{k}.npz)를 저장해 blend 실험에 쓴다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.baselines import _fill
from src.cf import N_ITEMS, rp3beta
from src.data import load_books, load_interactions
from src.features import mixed_transition, prob_table, reverse_tie_blocks, seq_pairs, user_seqs
from src.metrics import evaluate, ndcg_per_user
from src.runner import run_folds, summarize
from src.segments import answer_ts, segment_table, user_segments
from src.split import leave_last_out

RECIP20 = tuple(1 / (j + 1) for j in range(20))
BASE = "transition"
GAMMAS = (0.1, 0.3, 1.0)
VARIANTS = [f"2-hop γ {g}" for g in GAMMAS] + ["RP3beta 전체 이력", "RP3beta 최근 20권 1/j"]
OUT = None


def _rank_rows(S, users, seen, pop, block=2000):
    out = []
    for s in range(0, len(users), block):
        D = S[s:s + block].toarray()
        for i, u in enumerate(users[s:s + block]):
            r = D[i]
            idx = np.argpartition(-r, 200)[:200]
            idx = idx[np.argsort(-r[idx])]
            out.append(_fill(idx[r[idx] > 0], set(seen[u]), pop))
    return np.array(out)


def fold(k):
    df = load_interactions()
    books = load_books().set_index("book_id")
    hist, target = leave_last_out(df, k)
    users, y = target.index.to_numpy(), target.to_numpy()
    scored, pop, _ = mixed_transition(hist, users, RECIP20)
    seen = hist.groupby("user_id")["book_id"].agg(set)
    vc = hist["book_id"].value_counts()
    nxt = prob_table(*seq_pairs(reverse_tie_blocks(hist)), vc)
    none = (np.array([], dtype=np.int64), np.array([]))

    recs = {n: [] for n in [BASE] + VARIANTS}
    top_b = np.full((len(users), 100), -1, dtype=np.int64)
    top_s = np.zeros((len(users), 100), dtype=np.float32)
    for i, u in enumerate(users):
        r, sc = scored[i]
        recs[BASE].append(_fill(r, set(seen[u]), pop))
        top_b[i, :len(r[:100])], top_s[i, :len(r[:100])] = r[:100], sc[:100]
        hop = {}
        for b, q in zip(r[:20], sc[:20]):
            bs, ps = nxt.get(b, none)
            for c, p in zip(bs, ps):
                hop[c] = hop.get(c, 0.0) + q * p
        base = dict(zip(r, sc))
        for g in GAMMAS:
            tot = dict(base)
            for c, v in hop.items():
                tot[c] = tot.get(c, 0.0) + g * v
            ranked = sorted(tot, key=lambda b: (-tot[b], -vc.get(b, 0)))
            recs[f"2-hop γ {g}"].append(_fill(ranked, set(seen[u]), pop))
    if OUT:
        np.savez_compressed(Path(OUT) / f"e010_top{k}.npz", users=users, books=top_b, scores=top_s, y=y)

    W = rp3beta(hist)
    uidx = {u: i for i, u in enumerate(users)}
    real = user_seqs(reverse_tie_blocks(hist))
    for name, wfn in [("RP3beta 전체 이력", None), ("RP3beta 최근 20권 1/j", RECIP20)]:
        r_, c_, v_ = [], [], []
        for u in users:
            s = real[u]
            if wfn is None:
                items, w = np.unique(s), None
            else:
                items = s[-20:][::-1]
                w = np.array(wfn[:len(items)])
            r_.append(np.full(len(items), uidx[u])); c_.append(items)
            v_.append(np.ones(len(items)) if w is None else w)
        Xu = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(len(users), N_ITEMS))
        recs[name] = _rank_rows(Xu @ W, users, seen, pop)

    recs = {n: np.array(v) for n, v in recs.items()}
    lines = [f"[fold{k}]"]
    for n, rr in recs.items():
        e = evaluate(rr, y)
        lines.append(f"  {n}: ndcg20 {e['ndcg20']:.4f}, hit1 {e['hit1']:.4f}, hit20 {e['hit20']:.4f}")
    seg = user_segments(hist, users, y, answer_ts(df, k), books)
    segs = [segment_table(recs[n], y, seg, base=recs[BASE]).assign(변형=n) for n in VARIANTS]
    if OUT:
        for n in VARIANTS:
            np.save(Path(OUT) / f"recs{k}_{VARIANTS.index(n)}.npy", recs[n])
    return {"per": {n: ndcg_per_user(rr, y) for n, rr in recs.items()}, "seg": pd.concat(segs), "lines": lines}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT = sys.argv[1]
        Path(OUT).mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    results = run_folds(fold)
    for r in results:
        print("\n".join(r["lines"]))
    summarize(results, BASE)
