"""새 base 모델 1차 검사.

fold1 상위 100개 출력(users, books, scores가 든 npz)마다 단독 NDCG@20, 후보 풀(results/rerank3/cand1.pkl)에
상위 50개를 더했을 때 풀 밖 정답 회수, 기준 blend(2-hop transition 0.25, SASRec fold5_best seed 3개 0.25, EASE 0.5)에 섞은 이득,
정답 간격 구간별 점수를 기준 blend와 비교한다. 점수는 사용자 안 합이 1이 되게 나눠 섞는다(0 이하는 빈 칸).
서버 CPU: python -u -m experiments.first_check <npz> [<npz> ...]
SOFTMAX=1을 주면 scores를 logit으로 보고 softmax로 나눈다(SASRec 계열 출력).
SWAP=1을 주면 이미 쓰는 EASE의 변형으로 보고 기준 blend의 EASE 자리(0.5)를 바꾼 점수도 낸다.
SWAP=e036을 주면 transition 계열로 보고 2-hop transition 자리(0.25)를 바꾼 점수도 낸다.
SWAP=sas를 주면 경로 셋을 SASRec 계열의 seed 0-2로 보고 기준 blend의 SASRec 자리를 바꾼 점수도 낸다.
"""
import os
import sys

import numpy as np
import pandas as pd

from experiments.cand_sources import DAY, Fold
from src.blend import blend_many, softmax, sum_norm
from src.cf import N_ITEMS
from src.metrics import evaluate, ndcg_per_user, paired

# 기준 blend에 섞는 비중. 텍스트 kNN 1차 검사의 범위다
W = (0.0, 0.05, 0.1, 0.2, 0.3)
SEGS = [-np.inf, 0, DAY, 30 * DAY, 365 * DAY, np.inf]
SEG_NAMES = ["같은 시각", "1일 미만", "1-30일", "30일-1년", "1년 이상"]


def main(paths):
    t = np.load("results/blend/e036_top1.npz")
    e = np.load("results/ease/ease100_top1.npz")
    sas = [np.load(f"results/sasrec_tune/top1_fold5_best{x}.npz") for x in ("", "_s1", "_s2")]
    f = Fold(1, t["users"])
    y = t["y"]
    base_b = [t["books"], *(z["books"] for z in sas), e["books"]]
    base_p = [sum_norm(t["scores"]), *(softmax(z["scores"]) for z in sas), sum_norm(e["scores"])]
    base = ndcg_per_user(blend_many(base_b, base_p, (0.25, 0.25 / 3, 0.25 / 3, 0.25 / 3, 0.5)), y)
    c = pd.read_pickle("results/rerank3/cand1.pkl")[["u", "book", "label"]]
    pool = np.sort(c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy())
    in_pool = np.zeros(len(y), bool)
    in_pool[c.u[c.label == 1].to_numpy()] = True
    seg = pd.cut(f.gap, SEGS, labels=SEG_NAMES)
    print(f"기준 blend fold1 {base.mean():.4f}, 후보 풀 recall {in_pool.mean():.4f}", flush=True)
    # GROUP(사용자 순서의 bool npy)을 주면 풀 밖 회수와 blend 이득을 그 무리 안팎으로 나눠 낸다
    grp = np.load(os.environ["GROUP"]) if os.environ.get("GROUP") else None
    assert grp is None or len(grp) == len(y)
    if os.environ.get("SWAP") == "sas":
        # 경로 셋을 같은 SASRec 계열의 seed 0-2로 보고 기준 blend의 SASRec 자리(seed 3개, 0.25)를 바꾼다
        new = [np.load(x) for x in paths]
        # users가 없는 이전 SASRec 출력은 model_sources처럼 행 수만 본다
        assert len(new) == 3 and all((z["users"] == t["users"]).all() if "users" in z.files else len(z["books"]) == len(y)
                                     for z in new)
        per = ndcg_per_user(blend_many([t["books"], *(z["books"] for z in new), e["books"]],
                                       [base_p[0], *(softmax(z["scores"]) for z in new), base_p[-1]],
                                       (0.25, 0.25 / 3, 0.25 / 3, 0.25 / 3, 0.5)), y)
        d = paired([per], [base])
        print(f"기준 blend의 SASRec 자리를 seed 3개로 바꾸면: {per.mean():.4f}, 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
    for path in paths:
        z = np.load(path)
        assert (z["users"] == t["users"]).all()
        kb = z["books"]
        ks = softmax(z["scores"]) if os.environ.get("SOFTMAX") == "1" else np.where(kb >= 0, z["scores"], 0)
        single = ndcg_per_user(kb[:, :20], y)
        top50 = kb[:, :50]
        keys = np.arange(len(y))[:, None] * N_ITEMS + top50
        new = (top50 >= 0) & ~np.isin(keys, pool)
        gotu = ~in_pool & (new & (top50 == y[:, None])).any(1)
        got = gotu.mean()
        print(f"\n{path}: 단독 ndcg20 {single.mean():.4f}, hit1 {evaluate(kb[:, :20], y)['hit1']:.4f}, "
              f"풀 밖 정답 회수 {got:.4f}(새 후보 사용자당 {new.sum(1).mean():.1f}개)", flush=True)
        if grp is not None:
            print(f"  무리 안(사용자 {grp.mean():.4f}) 풀 밖 정답 회수 {gotu[grp].mean():.4f}, 단독 ndcg20 "
                  f"{single[grp].mean():.4f}(기준 {base[grp].mean():.4f}). 무리 밖 {gotu[~grp].mean():.4f}, "
                  f"{single[~grp].mean():.4f}(기준 {base[~grp].mean():.4f})", flush=True)
        if os.environ.get("SWAP") == "1":
            per = ndcg_per_user(blend_many(base_b[:4] + [kb], base_p[:4] + [sum_norm(ks)], (0.25, *(0.25 / 3,) * 3, 0.5)), y)
            d = paired([per], [base])
            print(f"  기준 blend의 EASE 자리를 바꾸면: {per.mean():.4f}, 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
        elif os.environ.get("SWAP") == "e036":
            per = ndcg_per_user(blend_many([kb] + base_b[1:], [sum_norm(ks)] + base_p[1:], (0.25, *(0.25 / 3,) * 3, 0.5)), y)
            d = paired([per], [base])
            print(f"  기준 blend의 2-hop transition 자리를 바꾸면: {per.mean():.4f}, 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
        for x in W[1:]:
            w = (0.25 * (1 - x), *(0.25 / 3 * (1 - x),) * 3, 0.5 * (1 - x), x)
            per = ndcg_per_user(blend_many(base_b + [kb], base_p + [sum_norm(ks)], w), y)
            d = paired([per], [base])
            print(f"  기준 blend에 {x:.2f}: {per.mean():.4f}, 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
            if grp is not None:
                di, do = paired([per[grp]], [base[grp]]), paired([per[~grp]], [base[~grp]])
                print(f"    무리 안 {di['mean']:+.4f} se {di['se']:.4f}, 무리 밖 {do['mean']:+.4f} se {do['se']:.4f}",
                      flush=True)
        tab = pd.DataFrame({"구간": seg, "모델": single, "기준": base}).groupby("구간", observed=True).agg(
            사용자=("모델", "size"), 모델=("모델", "mean"), 기준=("기준", "mean"))
        print(tab.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
