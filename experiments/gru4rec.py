"""GRU4Rec 계열 base 모델. SASRec fold5_best와 같은 학습(full CE, 학습 CE 마스킹, sliding window,
최대 길이 200)에서 backbone만 GRU 1층으로 바꾼다(src/sasrec.py GRURec).

tune은 fold5(입력 2건 이상 사용자, experiments/sasrec_fold5.py와 같은 사용자)에서 CONFIGS 중 고른 이름을 seed 0으로 재고
trials.jsonl에 쌓는다. out은 FOLDS(기본 1)의 fold마다 top{k}_<이름>{_s<seed>}.npz(users, books, scores=logit)를 만든다.
FOLDS에 0을 넣으면 전체 interactions로 학습해 제출 사용자 순서로 낸다.
GPU 서버: CUDA_VISIBLE_DEVICES=N python -u -m experiments.gru4rec tune results/gru4rec <이름 ...>
         [FOLDS=1] [SEED=n] CUDA_VISIBLE_DEVICES=N python -u -m experiments.gru4rec out results/gru4rec <이름>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.data import load_interactions, load_user_ids
from src.metrics import evaluate
from src.split import leave_last_out

BASE = dict(arch="gru", d=256, dropout=0.2, max_len=200, bs=128, lr=1e-3, mask_seen=True, sample="window")
CONFIGS = {
    "g256": BASE,
    "g256_d4": {**BASE, "dropout": 0.4},
    "g512": {**BASE, "d": 512},
    "g512_d4": {**BASE, "d": 512, "dropout": 0.4},
    "g256_lr5": {**BASE, "lr": 5e-4},
    "g128": {**BASE, "d": 128},
    # dropout 0.4가 첫 격자 끝이라 넓힌다
    "g256_d5": {**BASE, "d": 256, "dropout": 0.5},
    "g256_d6": {**BASE, "d": 256, "dropout": 0.6},
    "g512_d5": {**BASE, "d": 512, "dropout": 0.5},
    "g512_d6": {**BASE, "d": 512, "dropout": 0.6},
    # g512_d6이 dropout과 d 모두 격자 끝이라 넓힌다
    "g512_d7": {**BASE, "d": 512, "dropout": 0.7},
    "g768_d6": {**BASE, "d": 768, "dropout": 0.6},
}


def tune(out, names):
    from src.sasrec import fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    df = load_interactions()
    hist, target = leave_last_out(df, 5)
    n = hist.groupby("user_id").size()
    users = n.index[n >= 2].to_numpy()
    y = target.reindex(users).to_numpy()
    hist = hist[hist.user_id.isin(users)]
    for name in names:
        seed_everything(0)
        t0 = time.time()
        print(f"[fold5 {name}]", flush=True)
        books, val = fit_predict(hist, users, log=lambda m: print("   ", m, flush=True), **CONFIGS[name])
        e = evaluate(books[:, :20], y)
        r = {"name": name, "cfg": CONFIGS[name], "ndcg20": e["ndcg20"], "se": e["se"], "hit1": e["hit1"], "val": val,
             "minutes": (time.time() - t0) / 60}
        with open(out / "trials.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  {name} -> fold5 ndcg20 {e['ndcg20']:.4f}, {r['minutes']:.0f}분", flush=True)


def output(out, name):
    from src.sasrec import fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    df = load_interactions()
    seed = int(os.environ.get("SEED", "0"))
    tag = f"_s{seed}" if seed else ""
    for k in map(int, os.environ.get("FOLDS", "1")):
        if k == 0:
            hist, users, y = df, load_user_ids(), None
        else:
            hist, target = leave_last_out(df, k)
            users, y = target.index.to_numpy(), target.to_numpy()
        seed_everything(seed)
        print(f"[fold{k} {name}{tag}]", flush=True)
        (books, logit), val = fit_predict(hist, users, k=100, scores=True, log=lambda m: print(" ", m, flush=True), **CONFIGS[name])
        np.savez_compressed(out / f"top{k}_{name}{tag}.npz", users=users, books=books, scores=logit)
        msg = f"  best val {val:.4f}"
        if y is not None:
            e = evaluate(books[:, :20], y)
            msg += f", fold ndcg20 {e['ndcg20']:.4f}, hit1 {e['hit1']:.4f}"
        print(msg, flush=True)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "tune":
        tune(out, sys.argv[3:])
    else:
        output(out, sys.argv[3])
