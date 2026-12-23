"""transition probe(SeqRules, PCTM)를 2-hop transition과 비교한다(Petrov et al., RecSys 2026).

- SeqRules: 첫 단계 다음 책 표를 거리 1..G 쌍을 1/d로 가중해 센다. 같은 시각 섞기와 2-hop은 2-hop transition과 같다
- PCTM: Σ_j (1/j) x log P̂(a | 끝에서 j번째 책) + λ x log p_pop(a). P̂ = (c + α p_pop) / (n + α)로 smoothing한다
  상수항을 빼면 Σ_j (1/j) x log(1 + c_ja / (α p_a)) + (Σ_j 1/j + λ) x log p_a라 이웃과 인기 상위 200권만 후보로 본다
서버 CPU: python -u -m experiments.trans_probe results/trans_probe
결과 폴더에 변형별 상위 100개 후보와 점수(v{i}_top{k}.npz, i는 2-hop transition 다음 VARIANTS 순서)를 저장해 blend에 쓴다. 기준은 2-hop transition이다.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import _fill
from src.data import load_books, load_interactions
from src.features import prob_table, reverse_tie_blocks, two_hop_transition, user_seqs
from src.metrics import evaluate, ndcg_per_user
from src.runner import run_folds, summarize
from src.segments import answer_ts, segment_table, user_segments
from src.split import leave_last_out

BASE = "2-hop transition"
GAPS = (2, 3, 5)
ALPHAS = (10, 100, 1000)
VARIANTS = [f"SeqRules 거리 {g}" for g in GAPS] + [f"PCTM α {a}" for a in ALPHAS]
OUT = None


def gap_pairs(real, g):
    u, b = real["user_id"].to_numpy(), real["book_id"].to_numpy()
    a_, b_, w_ = [], [], []
    for d in range(1, g + 1):
        m = u[d:] == u[:-d]
        a_.append(b[:-d][m]); b_.append(b[d:][m]); w_.append(np.full(m.sum(), 1 / d))
    return np.concatenate(a_), np.concatenate(b_), np.concatenate(w_)


def pctm(hist, users, alpha, lam=0.0, top=100):
    real = reverse_tie_blocks(hist)
    vc = hist["book_id"].value_counts()
    p_pop = (vc / vc.sum()).to_dict()
    u, b = real["user_id"].to_numpy(), real["book_id"].to_numpy()
    m = u[1:] == u[:-1]
    a_, b_ = b[:-1][m], b[1:][m]
    n_out = pd.Series(a_).value_counts().to_dict()
    nxt = prob_table(a_, b_, vc)
    seqs = user_seqs(real)
    seen = hist.groupby("user_id")["book_id"].agg(set)
    popular = vc.index.to_numpy()[:200]
    none = (np.array([], dtype=np.int64), np.array([]))
    top_b = np.full((len(users), top), -1, dtype=np.int64)
    top_s = np.zeros((len(users), top), dtype=np.float32)
    for i, x in enumerate(users):
        tail = seqs[x][-20:][::-1]
        score = {}
        for j, a in enumerate(tail):
            bs, ps = nxt.get(a, none)
            n = n_out.get(a, 0)
            for c, p in zip(bs, ps):
                score[c] = score.get(c, 0.0) + math.log1p(p * n / (alpha * p_pop[c])) / (j + 1)
        prior = sum(1 / (j + 1) for j in range(len(tail))) + lam
        for c in popular:
            score.setdefault(c, 0.0)
        tot = {c: v + prior * math.log(p_pop[c]) for c, v in score.items() if c not in seen[x]}
        ranked = sorted(tot, key=lambda c: -tot[c])[:top]
        top_b[i, :len(ranked)] = ranked
        # blend용 점수는 사용자 안 softmax로 쓰므로 log 점수 그대로 둔다
        top_s[i, :len(ranked)] = [tot[c] for c in ranked]
    return top_b, top_s, vc.index.to_numpy()


def fold(k):
    df = load_interactions()
    books = load_books().set_index("book_id")
    hist, target = leave_last_out(df, k)
    users, y = target.index.to_numpy(), target.to_numpy()
    seen = hist.groupby("user_id")["book_id"].agg(set)
    vc = hist["book_id"].value_counts()
    real = reverse_tie_blocks(hist)
    tops = {BASE: two_hop_transition(hist, users)}
    for g in GAPS:
        a, b, w = gap_pairs(real, g)
        tops[f"SeqRules 거리 {g}"] = two_hop_transition(hist, users, first=prob_table(a, b, vc, w=w))
    for al in ALPHAS:
        tops[f"PCTM α {al}"] = pctm(hist, users, al)

    recs = {}
    for i, (n, (tb, ts, pop)) in enumerate(tops.items()):
        recs[n] = np.array([_fill(r[r >= 0], set(seen[u]), pop) for r, u in zip(tb, users)])
        if OUT:
            np.savez_compressed(Path(OUT) / f"v{i}_top{k}.npz", users=users, books=tb, scores=ts, y=y)
    lines = [f"[fold{k}]"]
    for n, rr in recs.items():
        e = evaluate(rr, y)
        lines.append(f"  {n}: ndcg20 {e['ndcg20']:.4f}, hit1 {e['hit1']:.4f}, hit20 {e['hit20']:.4f}")
    seg = user_segments(hist, users, y, answer_ts(df, k), books)
    segs = [segment_table(recs[n], y, seg, base=recs[BASE]).assign(변형=n) for n in VARIANTS]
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
