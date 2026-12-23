"""transition과 SASRec blend에 순서를 쓰지 않는 CF 점수를 더한다.

CF 후보는 학습 없는 item-item 유사도 두 가지다. 사용자 벡터는 끝에서 20권 1/j 가중이다.
CF 점수는 사용자 안 합 1로 나눠 2-hop transition, SASRec과 가중합한다(src/blend.py blend_many).
- rp3: RP3beta(alpha 1, beta 0.6, topK 100)
- knn: ItemKNN cosine(shrink 10, topK 100)
서버 CPU: python -u -m experiments.cf_blend cands results/cf_blend            # fold별 CF 상위 100개 후보와 점수
         python -u -m experiments.cf_blend eval results/cf_blend results/blend/e036_top{k}.npz results/sasrec_tune
         python -u -m experiments.cf_blend grid results/cf_grid   # fold5 단독 격자와 fold7 확인(best.json)
transition 파일 경로의 {k}에 fold 번호가 들어간다. 2-hop transition 대신 SeqRules 변형(results/trans_probe2/v1_top{k}.npz 등)을 넣을 수 있다.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.blend import blend_many, softmax, sum_norm
from src.cf import itemknn, rp3beta, user_top
from src.data import load_interactions
from src.metrics import evaluate, ndcg_per_user, paired
from src.runner import env_folds, run_folds
from src.split import leave_last_out

SAS = "len200_drop02"
CF = ("rp3", "knn")
# CF 전체 비중과 그중 RP3beta 몫. 나머지 비중은 2-hop transition과 SASRec이 반씩 나눈다(SASRec 비중 0.4, 0.6은 0.5보다 낮았다)
CF_SHARE = (0.0, 0.3, 0.4, 0.5, 0.6)
RP3_FRAC = (1.0, 0.5, 0.0)
OUT = None


def cands(k):
    df = load_interactions()
    hist, target = leave_last_out(df, k)
    users = target.index.to_numpy()
    for name, fn in (("rp3", rp3beta), ("knn", itemknn)):
        b, s = user_top(hist, users, fn(hist))
        np.savez_compressed(Path(OUT) / f"{name}_top{k}.npz", users=users, books=b, scores=s)
        print(f"fold{k} {name} ndcg20 {evaluate(b[:, :20], target.to_numpy())['ndcg20']:.4f}", flush=True)


def evaluate_cf(out, trans, sas_dir):
    combos = [(c, f) for c in CF_SHARE for f in RP3_FRAC if c or f == 1.0]
    per = {x: [] for x in combos}
    for k in (1, 2, 3):
        t = np.load(trans.format(k=k))
        s = np.load(sas_dir / f"top{k}_{SAS}.npz")
        cf = {c: np.load(out / f"{c}_top{k}.npz") for c in CF}
        assert all((cf[c]["users"] == t["users"]).all() for c in CF)
        y = t["y"]
        books = [t["books"], s["books"]] + [cf[c]["books"] for c in CF]
        probs = [sum_norm(t["scores"]), softmax(s["scores"])] + [sum_norm(cf[c]["scores"]) for c in CF]
        for c, f in combos:
            w = ((1 - c) / 2, (1 - c) / 2, c * f, c * (1 - f))
            per[(c, f)].append(ndcg_per_user(blend_many(books, probs, w), y))
        print(f"fold{k} 끝", flush=True)
    base = per[(0.0, 1.0)]
    print(f"\n기준 transition과 SASRec 반반(CF 0): 평균 {np.mean([x.mean() for x in base]):.4f}")
    for x in combos:
        d = paired(per[x], base)
        print(f"CF {x[0]} 중 RP3beta {x[1]}: 평균 {np.mean([v.mean() for v in per[x]]):.4f}, "
              f"기준 대비 fold " + ", ".join(f"{m:+.4f}" for m in d["fold"]) + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}")


# 격자. 범위는 Ferrari Dacrema et al., TOIS 2021 Table 24
DEFAULT = {"rp3": {"alpha": 1.0, "beta": 0.6, "top_k": 100}, "iknn": {"shrink": 10.0, "top_k": 100}}
AXES = {"alpha": (0.25, 0.5, 0.75, 1.0, 1.25, 1.5), "beta": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        "shrink": (0.0, 10.0, 30.0, 100.0, 300.0, 1000.0), "top_k": (20, 50, 100, 200, 500, 1000)}
LIMIT = {"alpha": (0.0, 2.0), "beta": (0.0, 2.0), "shrink": (0.0, 1000.0), "top_k": (5, 1000)}
LOG_AXES = ("shrink", "top_k")
TOP_RECHECK = 3


class Fold:
    """fold k의 입력과 정답. SAMPLE이 있으면 사용자를 그만큼 고정 seed로 뽑는다(표본 실행용)"""

    def __init__(self, k):
        self.k = k
        self.hist, target = leave_last_out(load_interactions(), k)
        n = int(os.environ.get("SAMPLE", "0"))
        if n:
            target = target.sample(n, random_state=0).sort_index()
        self.users, self.y = target.index.to_numpy(), target.to_numpy()
        self.cache = {}

    def score(self, model, p):
        key = (model, tuple(sorted(p.items())))
        if key not in self.cache:
            t = time.time()
            fn = rp3beta if model == "rp3" else itemknn
            b, _ = user_top(self.hist, self.users, fn(self.hist, **p), top=20)
            self.cache[key] = evaluate(b, self.y)["ndcg20"]
            print(f"fold{self.k} {model} {p} ndcg20 {self.cache[key]:.4f} ({time.time() - t:.0f}초)", flush=True)
        return self.cache[key]


def next_value(axis, vals, edge_hi):
    """격자 끝 바깥 한 칸. 선형 축은 간격만큼, log 축은 비율만큼 넓힌다. 범위를 넘으면 None"""
    a, b = (vals[-1], vals[-2]) if edge_hi else (vals[0], vals[1])
    v = a * a / b if axis in LOG_AXES and b else 2 * a - b
    v = round(v) if axis == "top_k" else round(v, 4)
    lo, hi = LIMIT[axis]
    return v if lo <= v <= hi and v != a else None


def climb(f, model, base, axis):
    """base에서 axis만 격자로 바꿔 재고, 최고가 격자 끝이면 범위 안에서 한 칸씩 넓힌다"""
    vals = sorted(set(AXES[axis]) | {base[axis]})
    while True:
        res = {v: f.score(model, {**base, axis: v}) for v in vals}
        best = max(res, key=res.get)
        nxt = next_value(axis, vals, best == vals[-1]) if best in (vals[0], vals[-1]) else None
        if nxt is None:
            return {**base, axis: best}
        vals = sorted(vals + [nxt])


def grid(out):
    f5 = Fold(5)
    best = {}
    # RP3beta: alpha x beta 격자(topK 100) 뒤 끝에서 고른 축은 넓히고 topK를 고른다. ItemKNN: shrink 뒤 topK
    for a in AXES["alpha"]:
        for b in AXES["beta"]:
            f5.score("rp3", {**DEFAULT["rp3"], "alpha": a, "beta": b})
    p = max(((dict(k[1]), v) for k, v in f5.cache.items() if k[0] == "rp3"), key=lambda x: x[1])[0]
    for axis in ("alpha", "beta", "top_k"):
        p = climb(f5, "rp3", p, axis)
    best["rp3"] = p
    p = DEFAULT["iknn"]
    for axis in ("shrink", "top_k"):
        p = climb(f5, "iknn", p, axis)
    best["iknn"] = p
    # fold7 확인: fold5 상위 설정과 기본값을 다시 재어 fold7 1위를 쓴다
    f7 = Fold(7)
    rec = {}
    for m in ("rp3", "iknn"):
        ranked = sorted(((dict(k[1]), v) for k, v in f5.cache.items() if k[0] == m), key=lambda x: -x[1])
        cand = [q for q, _ in ranked[:TOP_RECHECK]]
        cand += [DEFAULT[m]] if DEFAULT[m] not in cand else []
        s7 = [(q, f7.score(m, q)) for q in cand]
        best[m] = max(s7, key=lambda x: x[1])[0]
        rec[m] = {"fold5_top": ranked[:TOP_RECHECK], "fold5_default": f5.score(m, DEFAULT[m]), "fold7": s7, "chosen": best[m]}
        print(f"{m} 고른 값 {best[m]}, fold7 " + ", ".join(f"{q} {s:.4f}" for q, s in s7), flush=True)
    json.dump({**best, "record": rec}, open(Path(out) / "best.json", "w"), indent=1)
    print("grid 끝", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        grid(sys.argv[2])
    elif sys.argv[1] == "cands":
        OUT = sys.argv[2]
        Path(OUT).mkdir(parents=True, exist_ok=True)
        run_folds(cands, env_folds())
    else:
        evaluate_cf(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
