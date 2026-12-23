"""통과한 신경망 판을 앞선 제출(plr + plrwide) 구성에 더한다.

서버: GAPF=alp14l100 python -u -m experiments.nnsub pick results/rerank3 out.json   (CPU. 통과한 판을 더한 구성과 가중을 고른다)
      python -u -m experiments.nnsub train results/rerank3 plrmiss 0,1,2 6           (GPU. 판, seed, 멈추는 epoch. submissions/cache/member_<판>_s{seed}_test.npy)
      python -u -m experiments.nnsub blend out.json TAG                              (CPU. submissions/pending/TAG_avg.csv)
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import experiments.plrsub as S

P = S.P
NOW = ("plr", "plrwide")
NA = Path("results/newauth/rr")


def ok(r):
    return r["fold1"]["ndcg"]["mean"] > 0 and r["fold2_b"]["ndcg"]["mean"] >= 0


def passed():
    """plrmiss, domnn, newauth 판정에서 fold1 양수이고 fold2 B 0 이상인 새 판. 판정 파일이 없으면 통과하지 않은 것으로 본다"""
    out = []
    for f in ("judge_misspair", "judge_dom"):
        p = Path(f"results/plrnn/{f}.json")
        for pair, r in (json.load(open(p)) if p.exists() else {}).items():
            if ok(r):
                out.append(pair.split("-")[0])
        print(f, "있음" if p.exists() else "없음", flush=True)
    p = Path("results/plrnn/judge_na.json")
    if p.exists():
        r = json.load(open(p))
        if ok(r["판정"]) and "plrna" in r["net"]:
            out.append("plrna")
    print("judge_na", "있음" if p.exists() else "없음", flush=True)
    return out


def pick(src):
    """plr, plrwide에 통과한 판을 더한 구성마다 가중을 움직여 fold2 A에서 하나를 고르고, 앞선 완성본과 fold1, fold2 B에서 견준다"""
    new = passed()
    print("통과한 판:", new, flush=True)
    if not new:
        json.dump({"net": [], "w": 0}, open(sys.argv[3], "w"))
        return
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in S.split2(src, n[2]))
    u, l, z = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = S.rows(k)
        for m in (*NOW, *new, P.BASE):
            d = NA if m == "plrna" else src
            seeds = [f"_s{i}" if i else "" for i in range(6 if m == "plr" else 3)]
            z[k, m] = sum(S.user_z(u[k], np.load(d / f"fold{k}_{m}{s}_pred.npy"), n[k]) for s in seeds) / len(seeds)

    def ev(k, c, w):
        return S.metrics(S.pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, P.BASE], n[k]))

    nets = [(*NOW, *c) for r in range(1, len(new) + 1) for c in combinations(new, r)]
    a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
    c, i = max(a, key=a.get)
    f1 = S.cmp([ev(1, c, i / 10)], [ev(1, NOW, 0.6)])
    f2 = S.cmp([ev(2, c, i / 10)], [ev(2, NOW, 0.6)], b_users)
    print(f"PICK {'+'.join(c)} 가중 {i / 10:.1f}, 앞선 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
          f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}", flush=True)
    json.dump({"net": list(c) if ok({"fold1": f1, "fold2_b": f2}) else [], "w": i / 10, "fold1": f1, "fold2_b": f2},
              open(sys.argv[3], "w"), ensure_ascii=False, indent=1)


def setup(name, src):
    """로컬 판과 같은 입력 코드를 붙이고 후보 표 폴더를 돌려준다"""
    if name == "plrna":
        from experiments import newauth as A
        A.GROUPS["newauth"] = A.COLS
        P.FEAT_GROUPS = [*P.FEAT_GROUPS, "newauth"]
        src = NA
    else:
        from experiments import domnn as D
        if name == "plrdommiss":
            D.M.base = D.load
        P.load = D.M.load
    S.ARCH[name] = dict(arch=name[3:])
    return src


def train(src):
    S.train(setup(sys.argv[3], src))


def blend(js):
    import pandas as pd

    S.blend(js)
    new, old = (pd.read_csv(f"submissions/{f}_avg.csv").iloc[:, 1:].to_numpy() for f in (f"pending/{sys.argv[3]}", "submitted/nnmix"))
    print(f"앞선 제출과 1위 일치 {(old[:, 0] == new[:, 0]).mean():.3f}, 상위 20개 겹침 "
          f"{np.mean([len(set(a) & set(b)) / 20 for a, b in zip(old, new)]):.3f}", flush=True)


if __name__ == "__main__":
    {"pick": pick, "train": train, "blend": blend}[sys.argv[1]](Path(sys.argv[2]))
