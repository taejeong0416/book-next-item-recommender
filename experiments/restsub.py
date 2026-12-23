"""로컬 판정을 통과한 REST 45열을 test 표에 만들고 그 열이 든 신경망을 제출 학습한다.

후보 표를 통째로 읽고 쓰는 기존 열 함수(experiments/rerank.py)를 그대로 부르되, 쓰는 열만 읽히고 새 열만 cand0_side_rest_*.pkl에 따로 쓴다.

서버: GAPF=alp14l100 python -u -m experiments.restsub pick results/rerank3 out.json            (CPU. plrwide 자리를 바꾸거나 더한 구성과 가중을 고른다)
      FOLDS=0 SEED=s python -u -m experiments.restsub a2 results/rerank3 results/sasrec_tune   (GPU. A2의 fold0 후보 전체 확률)
      python -u -m experiments.restsub cols results/rerank3 0 cpu|gpu                          (CPU. cand0_side_rest_<이름>.pkl)
      python -u -m experiments.restsub train results/rerank3 plrrestwide 0,1,2 5               (GPU. submissions/cache/member_plrrestwide*_test.npy)
      python -u -m experiments.restsub blend out.json TAG                                      (CPU. submissions/pending/TAG_avg.csv)
"""
import json
import os
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import experiments.nnsub as N
import experiments.rerank as R

P, S = N.P, N.S
NEW = "plrrestwide"
NEED = ["u", "book", "label", "i_pop", "sas14", "sas14_rank", "blend_rank", "efall_rank"]
PARTS = {"cpu": ("upop", "csls", "ctail", "ical"), "gpu": ("gru", "a2full")}
S.ARCH[NEW] = dict(arch="rest", wide=True)


def pick(src):
    """plr, plrwide 구성에서 plrwide를 새 판으로 바꾸거나 새 판을 더한 구성을 fold2 A에서 고르고, 앞선 완성본과 fold1, fold2 B에서 견준다.
    nnsub가 고른 판(pick120.json)이 있으면 그 판도 함께 구성에 넣는다"""
    p = Path("results/plrnn/pick120.json")
    extra = [m for m in json.load(open(p))["net"] if m not in N.NOW] if p.exists() else []
    opt = ["plrwide", *extra]
    nets = [("plr", NEW, *c) for r in range(len(opt) + 1) for c in combinations(opt, r)]
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in S.split2(src, n[2]))
    u, l, z = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = S.rows(k)
        for m in (*N.NOW, NEW, *extra, P.BASE):
            d = N.NA if m == "plrna" else src
            seeds = [f"_s{i}" if i else "" for i in range(6 if m == "plr" else 3)]
            z[k, m] = sum(S.user_z(u[k], np.load(d / f"fold{k}_{m}{s}_pred.npy"), n[k]) for s in seeds) / len(seeds)

    def ev(k, c, w):
        return S.metrics(S.pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, P.BASE], n[k]))

    a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
    c, i = max(a, key=a.get)
    f1 = S.cmp([ev(1, c, i / 10)], [ev(1, N.NOW, 0.6)])
    f2 = S.cmp([ev(2, c, i / 10)], [ev(2, N.NOW, 0.6)], b_users)
    print(f"PICK {'+'.join(c)} 가중 {i / 10:.1f}, 앞선 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
          f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}", flush=True)
    json.dump({"net": list(c) if N.ok({"fold1": f1, "fold2_b": f2}) else [], "w": i / 10, "fold1": f1, "fold2_b": f2},
              open(sys.argv[3], "w"), ensure_ascii=False, indent=1)


def a2(src):
    """experiments/sasrec_tune.py full을 fold0에서 돌린다. 후보 (u, book)은 cand0 대신 저장된 행 순서에서 읽는다"""
    from experiments import sasrec_tune as T
    ub = np.load("submissions/cache/member_cand0_ub.npz")
    c = pd.DataFrame({"u": ub["u"], "book": ub["book"]})
    real = pd.read_pickle
    pd.read_pickle = lambda p, *a, **k: c if Path(p).name == "cand0.pkl" else real(p, *a, **k)
    T.full(Path(sys.argv[3]), src)


def build(src, k, groups):
    """기존 열 함수를 불러 묶음의 열만 돌려준다. 후보 표는 쓰는 열만 읽고 다시 쓰지 않는다"""
    real, got = pd.read_pickle, {}

    def read(p, *a, **kw):
        m = re.fullmatch(r"cand(\d)\.pkl", Path(p).name)
        return R.read_cand(src, int(m[1]), NEED) if m else real(p, *a, **kw)

    saved = pd.DataFrame.to_pickle, os.replace
    pd.read_pickle, os.replace = read, lambda a, b: None
    pd.DataFrame.to_pickle = lambda c, p, *a, **kw: got.update({x: c[x].to_numpy(np.float32) for x in c if x not in NEED})
    os.environ["FEAT"] = "gru"
    if "ical" in groups:
        from experiments import item_calib as C
        if not (C.R / "ref6.npz").exists():  # refs가 마지막에 쓰는 fold
            C.refs(src)
    for g in groups:
        (R.feat if g == "gru" else getattr(R, g))(src, k)
    pd.read_pickle = real
    pd.DataFrame.to_pickle, os.replace = saved
    return got


def cols(src):
    k, part = int(sys.argv[3]), sys.argv[4]
    got = build(src, k, PARTS[part])
    want = [x for g in PARTS[part] for x in R.GROUPS[g]] + (R.GROUPS["a2fs"] if part == "gpu" else [])
    c = R.read_cand(src, k, ["u", "book"])
    for x in want:
        c[x] = got[x]
    out = src / f"cand{k}_side_rest_{part}.pkl"
    c.to_pickle(f"{out}.tmp")
    os.replace(f"{out}.tmp", out)
    print(f"{out} {len(c):,}행, 열 {len(want)}개, 결측 비율 " + ", ".join(f"{x} {np.isnan(c[x]).mean():.2f}" for x in want), flush=True)


if __name__ == "__main__":
    {"pick": pick, "a2": a2, "cols": cols, "train": S.train, "blend": N.blend}[sys.argv[1]](Path(sys.argv[2]))
