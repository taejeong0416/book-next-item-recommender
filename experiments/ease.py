"""EASE. 단독 점수와 blend용 상위 100개 후보를 만든다.

B = I - P / diag(P), P = (XᵀX + λI)^-1. 사용자 벡터는 다른 CF와 같이 끝에서 20권 1/j 가중이다.
46,629권 dense 역행렬이라 서버 CPU에서 fold를 차례로 돈다.
서버 CPU: python -u -m experiments.ease train results/ease [λ ...]
         python -u -m experiments.ease eval results/ease <λ> results/blend results/sasrec_tune results/cf_blend
eval은 네 모델 균등 blend(2-hop transition, SASRec, RP3beta, ItemKNN 각 0.25)에 EASE를 더하거나 CF 자리를 EASE로 바꾼 blend를 잰다.
첫 평가는 EASE를 더하는 비중 0.1-0.4와 CF 자리를 바꾸는 비중 0.3-0.5를 쟀다.
"""
import sys
from pathlib import Path

import numpy as np

from src.blend import blend_many, softmax, sum_norm
from src.cf import ease, user_top
from src.data import load_interactions
from src.metrics import evaluate, ndcg_per_user, paired
from src.runner import env_folds
from src.split import leave_last_out

LAMBDAS = (100, 500, 2000)


def train(out, lams):
    out.mkdir(parents=True, exist_ok=True)
    df = load_interactions()
    for k in env_folds():
        hist, target = leave_last_out(df, k)
        users, y = target.index.to_numpy(), target.to_numpy()
        for lam in lams:
            b, s = user_top(hist, users, ease(hist, lam))
            np.savez_compressed(out / f"ease{lam}_top{k}.npz", users=users, books=b, scores=s)
            print(f"fold{k} λ {lam} ndcg20 {evaluate(b[:, :20], y)['ndcg20']:.4f}", flush=True)


# (2-hop transition, SASRec, RP3beta, ItemKNN, EASE) 가중치. 첫 행이 기준이다.
# CF 자리를 EASE로 바꾸면 EASE 0.5까지 계속 올라 0.7까지 보고, CF를 조금 남기거나 2-hop transition과 SASRec 비율을 바꾼 조합을 함께 본다
WEIGHTS = [(0.25, 0.25, 0.25, 0.25, 0.0)] + [((1 - e) / 2, (1 - e) / 2, 0.0, 0.0, e) for e in (0.5, 0.6, 0.7)]
WEIGHTS += [((0.9 - e) / 2, (0.9 - e) / 2, 0.05, 0.05, e) for e in (0.4, 0.5, 0.6)]
WEIGHTS += [(0.15, 0.35, 0.0, 0.0, 0.5), (0.35, 0.15, 0.0, 0.0, 0.5)]


def evaluate_ease(out, lam, blend_dir, sas_dir, cf_dir):
    per = {w: [] for w in WEIGHTS}
    for k in (1, 2, 3):
        t = np.load(blend_dir / f"e036_top{k}.npz")
        y = t["y"]
        s = np.load(sas_dir / f"top{k}_len200_drop02.npz")
        m = [np.load(cf_dir / f"rp3_top{k}.npz"), np.load(cf_dir / f"knn_top{k}.npz"), np.load(out / f"ease{lam}_top{k}.npz")]
        assert all((x["users"] == t["users"]).all() for x in m)
        books = [t["books"], s["books"]] + [x["books"] for x in m]
        probs = [sum_norm(t["scores"]), softmax(s["scores"])] + [sum_norm(x["scores"]) for x in m]
        for w in WEIGHTS:
            per[w].append(ndcg_per_user(blend_many(books, probs, w), y))
        print(f"fold{k} 끝", flush=True)
    base = per[WEIGHTS[0]]
    for w in WEIGHTS:
        d = paired(per[w], base)
        print("가중치 " + " ".join(f"{x:.3f}" for x in w) + f": 평균 {np.mean([v.mean() for v in per[w]]):.4f}, 기준 대비 fold "
              + ", ".join(f"{x:+.4f}" for x in d["fold"]) + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(Path(sys.argv[2]), [int(x) for x in sys.argv[3:]] or LAMBDAS)
    else:
        evaluate_ease(Path(sys.argv[2]), int(sys.argv[3]), *(Path(x) for x in sys.argv[4:7]))
