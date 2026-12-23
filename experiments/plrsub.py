"""판정을 통과한 PLR 신경망 판의 제출 학습과 블렌드.

서버: GAPF=alp14l100 python -u -m experiments.plrsub pick results/rerank3 out.json   (CPU. 통과한 판을 합쳐 섞을 구성과 가중을 고른다)
      python -u -m experiments.plrsub train results/rerank3 plrset 0,1,2 6 [1234]    (GPU. 판, seed, 멈추는 epoch, 학습 fold. submissions/cache/member_<판>_s{seed}_test.npy)
      python -u -m experiments.plrsub blend out.json TAG [1234]                      (CPU. l100sp seed 0-11과 섞어 submissions/pending/TAG_avg.csv)
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import experiments.plrnn as P
from experiments.gap_prior import cmp, metrics, rows, split2
from experiments.gap_prior2 import pos_rank, user_z

ARCH = {"plr": {}, "plrset": dict(arch="set"), "plrrel": dict(arch="rel"), "plrwide": dict(wide=True)}


def passed():
    """plrnn 판정 파일에서 fold1 양수이고 fold2 B 0 이상인 구성의 새 판을 모은다"""
    nets = set()
    for f in ("judge2", "judge_wide"):
        r = json.load(open(f"results/plrnn/{f}.json"))
        if r["판정"]["fold1"]["ndcg"]["mean"] > 0 and r["판정"]["fold2_b"]["ndcg"]["mean"] >= 0:
            nets |= set(r["net"])
    return sorted(nets - {"plr"})


def pick(src):
    """plr에 통과한 판을 더한 구성마다 가중을 움직여 fold2 A에서 하나를 고르고, plr seed 0-5 완성본과 fold1, fold2 B에서 견준다"""
    new = passed()
    print("통과한 판:", new, flush=True)
    if not new:
        json.dump({"net": [], "w": 0.5}, open(sys.argv[3], "w"))
        return
    ms = ("plr", *new)
    nets = [("plr", *c) for r in range(1, len(new) + 1) for c in combinations(new, r)]
    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in split2(src, n[2]))
    u, l, z = {}, {}, {}
    for k in (1, 2):
        u[k], l[k] = rows(k)
        for m in (*ms, P.BASE):
            z[k, m] = sum(user_z(u[k], np.load(src / f"fold{k}_{m}{s}_pred.npy"), n[k]) for s in P.SEEDS) / len(P.SEEDS)
        z[k, "plr3"] = sum(user_z(u[k], np.load(src / f"fold{k}_plr_s{s}_pred.npy"), n[k]) for s in (3, 4, 5)) / 3

    def ev(k, c, w):
        return metrics(pos_rank(u[k], l[k], w * sum(z[k, m] for m in c) / len(c) + (1 - w) * z[k, P.BASE], n[k]))

    a = {(c, i): ev(2, c, i / 10)["ndcg"][a_users].mean() for c in nets for i in range(10 + 1)}
    c, i = max(a, key=a.get)
    f1 = cmp([ev(1, c, i / 10)], [ev(1, ("plr", "plr3"), 0.5)])
    f2 = cmp([ev(2, c, i / 10)], [ev(2, ("plr", "plr3"), 0.5)], b_users)
    print(f"PICK {'+'.join(c)} 가중 {i / 10:.1f}, plr seed 0-5 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
          f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}", flush=True)
    ok = f1["ndcg"]["mean"] > 0 and f2["ndcg"]["mean"] >= 0
    json.dump({"net": list(c) if ok else [], "w": i / 10, "fold1": f1, "fold2_b": f2}, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)


def train(src):
    name, seeds, ep = sys.argv[3], sys.argv[4], int(sys.argv[5])
    t = sys.argv[6] if len(sys.argv) > 6 else ""
    tag = name + ("t" + t if t else "")
    cache = Path("submissions/cache")
    out = cache / f"nn_{tag}_{seeds.replace(',', '')}"
    out.mkdir(exist_ok=True)
    for q in seeds.split(","):
        (cache / f"member_{tag}{'' if q == '0' else f'_s{q}'}_test.npy").unlink(missing_ok=True)  # 학습이 실패했을 때 옛 예측을 섞지 않게 한다
    os.environ["CACHE"] = str(out)
    P.SUB_EPOCH = ep
    P.fit(src, sub=[int(i) for i in seeds.split(",")], folds=tuple(map(int, t)), **ARCH[name])
    for s in seeds.split(","):
        x = "" if s == "0" else f"_s{s}"
        for suf in ("test.npy", "net.pt"):
            (out / f"member_plr{x}_{suf}").rename(cache / f"member_{tag}{x}_{suf}")
    out.rmdir()


def blend(js):
    import pandas as pd

    from src.data import load_user_ids
    from src.submission import write_submission
    from submissions.member_avg import SUBMITTED
    from submissions.member_rerank import CACHE, top20

    cfg, tag = json.load(open(js)), sys.argv[3]
    t = "t" + sys.argv[4] if len(sys.argv) > 4 else ""
    users = load_user_ids()
    n, ub = len(users), np.load(CACHE / "member_cand0_ub.npz")
    u, book = ub["u"], ub["book"]

    def z(m, seeds):
        ps = [np.load(CACHE / f"member_{m}{f'_s{s}' if s else ''}_test.npy") for s in seeds]
        assert all(len(p) == len(u) for p in ps)
        return sum(user_z(u, p, n) for p in ps) / len(ps)

    # plr은 seed 0-5, 새 판은 seed 0-2다
    nn = sum(z(m + t, range(6 if m == "plr" else 3)) for m in cfg["net"]) / len(cfg["net"])
    recs = top20(u, book, cfg["w"] * nn + (1 - cfg["w"]) * z("nestl100sp", range(12)), n)
    out = Path("submissions/pending") / f"{tag}_avg.csv"
    write_submission(users, recs, out)
    print(f"{out} 형식 검사 통과, 신경망 {'+'.join(m + t for m in cfg['net'])} 가중 {cfg['w']}", flush=True)
    for prev in ("pending/plrmix_avg.csv", "submitted/splice15_avg.csv"):
        if not (SUBMITTED.parent / prev).exists():  # 새 환경에는 대조할 옛 제출이 없다
            continue
        old = pd.read_csv(SUBMITTED.parent / prev).iloc[:, 1:].to_numpy()
        print(f"{prev}와 1위 일치 {(old[:, 0] == recs[:, 0]).mean():.3f}, 상위 20개 겹침 "
              f"{np.mean([len(set(a) & set(b)) / 20 for a, b in zip(old, recs)]):.3f}", flush=True)


if __name__ == "__main__":
    {"pick": pick, "train": train, "blend": blend}[sys.argv[1]](Path(sys.argv[2]))
