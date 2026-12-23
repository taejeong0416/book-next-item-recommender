"""신경망 입력에 결측 표시 열을 더한다.

서버: python -u -m experiments.plrmiss fit results/rerank3 [wide]        (GPU. 이름 plrmiss, wide면 plrnn의 WIDE 열까지 더한 plrmisswide)
      GAPF=alp14l100 python -u -m experiments.plrmiss judge results/rerank3 out.json   (표시를 더한 판과 더하지 않은 판을 짝짓는다)
"""
import json
import sys
from pathlib import Path

import numpy as np

from experiments import plrnn as P

PAIRS = (("plrmiss", "plr"), ("plrmisswide", "plrwide"))
base, cols = P.load, []


def load(*args, **kw):
    """plrnn.load의 입력 뒤에 결측이면 CLIP, 값이 있으면 0인 열을 붙인다. 결측 모양이 같은 열은 첫 열 하나만 둔다"""
    d = base(*args, **kw)
    x = d["x"]
    if not cols:
        seen = {}
        for j in range(x.shape[1]):
            m = np.isnan(x[:, j])
            if m.any():
                seen.setdefault(np.packbits(m).tobytes(), j)
        cols.extend(seen.values())
        print(f"결측 표시 열 {len(cols)}개", flush=True)
    d["x"] = np.concatenate([x, np.isnan(x[:, cols]).astype(np.float16) * np.float16(P.CLIP)], 1)
    return d


def fit(src):
    P.load = load
    P.fit(src, arch="miss", wide="wide" in sys.argv)


def judge(src):
    """같은 열에 표시를 더한 판과 더하지 않은 판을 BASE와 0.5씩 섞어 fold1과 fold2 B에서 짝짓는다"""
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    b = P.split2(src, n[2])[1]
    b = b[~np.isin(b, es)]
    r = {k: P.rows(k) for k in (1, 2)}

    def z(k, m):
        return sum(P.user_z(r[k][0], np.load(src / f"fold{k}_{m}{s}_pred.npy"), n[k]) for s in P.SEEDS) / len(P.SEEDS)

    def ev(k, m):
        return P.metrics(P.pos_rank(*r[k], z(k, m) + z(k, P.BASE), n[k]))

    rep = {}
    for a, c in PAIRS:
        f1, f2 = P.cmp([ev(1, a)], [ev(1, c)]), P.cmp([ev(2, a)], [ev(2, c)], b)
        rep[f"{a}-{c}"] = {"fold1": f1, "fold2_b": f2}
        print(f"JM {a} - {c}: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
              f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}", flush=True)
    json.dump(rep, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"fit": fit, "judge": judge}[sys.argv[1]](Path(sys.argv[2]))
