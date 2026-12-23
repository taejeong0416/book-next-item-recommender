"""transition과 SASRec full CE 점수 blend.

transition 점수는 사용자별 합이 1이 되게 나누고, SASRec은 top-100 logit의 softmax를 쓴다.
blend 점수는 (1-w) x transition + w x SASRec이고 w를 0.1 간격으로 바꿔 3개 fold에서 transition과 짝지어 비교한다.
서버 CPU: python -u -m experiments.blend trans results/blend           # fold별 transition 상위 100개 후보와 점수
         python -u -m experiments.blend eval results/blend results/sasrec_tune <SASRec 설정>
"""
import sys
from pathlib import Path

import numpy as np

from src.baselines import _fill
from src.blend import blend
from src.data import load_interactions
from src.features import two_hop_transition
from src.metrics import evaluate, ndcg_per_user, paired
from src.runner import env_folds, run_folds
from src.split import leave_last_out

WS = [round(0.1 * i, 1) for i in range(1, 11)]
OUT = None


def trans(k):
    df = load_interactions()
    hist, target = leave_last_out(df, k)
    users, y = target.index.to_numpy(), target.to_numpy()
    top_b, top_s, pop = two_hop_transition(hist, users)
    seen = hist.groupby("user_id")["book_id"].agg(set)
    recs = np.array([_fill(r[r >= 0], set(seen[u]), pop) for r, u in zip(top_b, users)])
    np.savez_compressed(Path(OUT) / f"e036_top{k}.npz", users=users, books=top_b, scores=top_s, recs=recs, y=y)
    print(f"fold{k} transition ndcg20 {evaluate(recs, y)['ndcg20']:.4f}", flush=True)


def evaluate_blend(out, sas_dir, cfg):
    per = {"transition": []} | {w: [] for w in WS}
    for k in (1, 2, 3):
        t = np.load(out / f"e036_top{k}.npz")
        s = np.load(sas_dir / f"top{k}_{cfg}.npz")
        assert (np.load(sas_dir / f"users{k}.npy") == t["users"]).all()
        y = t["y"]
        per["transition"].append(ndcg_per_user(t["recs"], y))
        line = [f"fold{k} transition {per['transition'][-1].mean():.4f}"]
        for w in WS:
            r = blend(t["books"], t["scores"], s["books"], s["scores"], w)
            per[w].append(ndcg_per_user(r, y))
            line.append(f"w{w} {per[w][-1].mean():.4f}")
        print(", ".join(line), flush=True)
    print(f"\n짝지은 차이(blend - transition), SASRec {cfg}")
    for w in WS:
        d = paired(per[w], per["transition"])
        print(f"w {w}: fold " + ", ".join(f"{m:+.4f}({e:.4f})" for m, e in zip(d["fold"], d["fold_se"]))
              + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}, 평균 {np.mean([x.mean() for x in per[w]]):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "trans":
        OUT = sys.argv[2]
        Path(OUT).mkdir(parents=True, exist_ok=True)
        run_folds(trans, env_folds())
    else:
        evaluate_blend(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
