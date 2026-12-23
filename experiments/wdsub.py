"""로컬 판정을 통과한 weight decay 0.1 판(c4)을 제출 학습하고 plr + plrrestwide 구성에 더해 섞는다.

서버: GAPF=alp14l100 python -u -m experiments.wdsub train results/rerank3 plrrestwd 120,121,122 6   (GPU. submissions/cache/member_plrrestwd{,_s1,_s2}_test.npy)
      python -u -m experiments.wdsub blend results/plrnn/judge_set.json TAG                         (CPU. submissions/pending/TAG_avg.csv)
      GAPF=alp14l100 python -u -m experiments.wdsub gate results/rerank3                            (CPU. 사용자 구간별 블렌드 가중 판정)
      python -u -m experiments.wdsub gateblend results/plrnn/judge_gate.json TAG                    (CPU. 같은 gate로 최종 구성원 test 예측을 섞는다)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import experiments.restsub as R

P, S = R.P, R.S
NEW = "plrrestwd"
WD = 0.1
S.ARCH[NEW] = S.ARCH[R.NEW]


def train(src):
    """로컬 판정과 같은 seed로 학습하고, 블렌드가 읽는 seed 번호 0, 1, 2 이름으로 바꾼다"""
    cache, seeds = Path("submissions/cache"), sys.argv[4].split(",")
    # 학습 fold 인자(sys.argv[6])가 있으면 plrsub.train처럼 이름에 t<fold>를 붙인다
    t = "t" + sys.argv[6] if len(sys.argv) > 6 else ""
    new = {(s, suf): cache / f"member_{NEW}{t}{f'_s{i}' if i else ''}_{suf}" for i, s in enumerate(seeds) for suf in ("test.npy", "net.pt")}
    for f in new.values():
        f.unlink(missing_ok=True)
    P.WD = WD
    S.train(src)
    for (s, suf), f in new.items():
        (cache / f"member_{NEW}{t}_s{s}_{suf}").rename(f)


def blend(js):
    r = json.load(open(js))
    out = Path("results/plrnn/pick124.json")
    json.dump({"net": [NEW if m == "c4" else m for m in r["net"]], "w": r["w"]}, open(out, "w"))
    S.blend(out)
    if not Path("submissions/submitted/nnmix3_avg.csv").exists():  # 새 환경에는 대조할 옛 제출이 없다
        return
    new, old = (pd.read_csv(f"submissions/{t}_avg.csv").iloc[:, 1:].to_numpy() for t in (f"pending/{sys.argv[3]}", "submitted/nnmix3"))
    print(f"앞선 제출과 1위 일치 {(old[:, 0] == new[:, 0]).mean():.3f}, 상위 20개 겹침 "
          f"{np.mean([len(set(a) & set(b)) / 20 for a, b in zip(old, new)]):.3f}", flush=True)


# 신경망 묶음과 GBDT 묶음의 가중을 사용자 구간마다 고른다
GATE_W = [i / 10 for i in range(10 + 1)]
GATE_Q = 3
GATE_TOP = 20


def user_rank(u, s):
    """사용자 안 점수 내림차순 순위(0부터)"""
    o = np.lexsort((-s, u))
    uo = u[o]
    start = np.flatnonzero(np.r_[True, uo[1:] != uo[:-1]])
    r = np.empty(len(u), np.int64)
    r[o] = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    return r


def gate_feats(u, nn, gb, n, ulen):
    """사용자마다 이력 길이, 두 묶음 1위 일치(0, 1), 두 묶음 상위 GATE_TOP개 겹침 비율"""
    rn, rg = user_rank(u, nn), user_rank(u, gb)
    agree = np.bincount(u, ((rn == 0) & (rg == 0)).astype(float), n)
    over = np.bincount(u, ((rn < GATE_TOP) & (rg < GATE_TOP)).astype(float), n) / GATE_TOP
    return {"len": ulen.astype(float), "agree": agree, "over": over}


def gate_bins(f, cut):
    """구간 번호. 이력 길이는 fold2 A 경계 cut, 1위 일치는 값 그대로, 겹침은 그 fold 사용자의 3분위"""
    return {"len": np.digitize(f["len"], cut), "agree": f["agree"].astype(int),
            "over": np.digitize(f["over"], np.quantile(f["over"], [i / GATE_Q for i in range(1, GATE_Q)]))}


def fold_len(k, users):
    from src.data import load_interactions
    from src.split import leave_last_out
    h = leave_last_out(load_interactions(), k)[0] if k else load_interactions()
    return h.user_id.value_counts().reindex(users).fillna(0).to_numpy()


def gate(src):
    """최종 완성본 구성원으로 gate 후보마다 구간별 가중을 fold2 A에서 고르고, fold2 A 최고인 gate를 최종 완성본과 fold1, fold2 B에서 짝짓는다"""
    from experiments.mvae import base
    ref, w0 = base()

    def files(m):
        if m[1:].isdigit():
            return [f"plrrestwide_s{30 * int(m[1:]) + s}" for s in range(3)]
        return [f"{m}{f'_s{s}' if s else ''}" for s in range(6 if m == "plr" else 3)]

    n = {k: len(np.load(src / f"y{k}.npz")["users"]) for k in (1, 2)}
    es = np.concatenate([np.load(src / f"fold2_{P.BASE}{s}_es.npy") for s in P.SEEDS])
    a_users, b_users = (q[~np.isin(q, es)] for q in S.split2(src, n[2]))
    nd, f = {}, {}
    for k in (1, 2):
        u, l = S.rows(k)
        z = {m: sum(S.user_z(u, np.load(src / f"fold{k}_{x}_pred.npy"), n[k]) for x in files(m)) / len(files(m)) for m in (*ref, P.BASE)}
        nn, gb = sum(z[m] for m in ref) / len(ref), z[P.BASE]
        # 가중마다 사용자별 지표. 구간별 가중을 고르면 사용자마다 그 가중의 값을 고른다
        nd[k] = [S.metrics(S.pos_rank(u, l, w * nn + (1 - w) * gb, n[k])) for w in GATE_W]
        f[k] = gate_feats(u, nn, gb, n[k], fold_len(k, np.load(src / f"y{k}.npz")["users"]))
    cut = np.quantile(f[2]["len"][a_users], [i / GATE_Q for i in range(1, GATE_Q)])
    i0 = GATE_W.index(w0)
    rep, best = {"ref": list(ref), "ref_w": w0, "len_cut": cut.tolist()}, None
    for g in ("len", "agree", "over"):
        b2 = gate_bins(f[2], cut)[g]
        wi = []
        for b in range(b2.max() + 1):
            us = a_users[b2[a_users] == b]
            wi.append(int(np.argmax([nd[2][i]["ndcg"][us].mean() for i in range(len(GATE_W))])) if len(us) else i0)
        score = np.mean([nd[2][wi[b2[x]]]["ndcg"][x] for x in a_users])
        share = np.bincount(b2[a_users], minlength=len(wi)) / len(a_users)
        print(f"gate {g}: 구간별 가중 {[GATE_W[i] for i in wi]}, 구간 사용자 비율 {np.round(share, 3).tolist()}, fold2 A {score:.5f}"
              f" (전역 {w0} {nd[2][i0]['ndcg'][a_users].mean():.5f})", flush=True)
        rep[g] = {"w": [GATE_W[i] for i in wi], "fold2_a": float(score), "share": share.tolist()}
        if best is None or score > rep[best]["fold2_a"]:
            best = g
    rep["gate"] = best

    def gated(k, g):
        b = gate_bins(f[k], cut)[g]
        idx = np.array([GATE_W.index(w) for w in rep[g]["w"]])[b]
        return {key: np.choose(idx, [nd[k][i][key] for i in range(len(GATE_W))]) for key in nd[k][0]}

    ok = None
    for g in ("len", "agree", "over"):
        f1 = S.cmp([gated(1, g)], [nd[1][i0]])
        f2 = S.cmp([gated(2, g)], [nd[2][i0]], b_users)
        d = gated(1, g)["ndcg"] - nd[1][i0]["ndcg"]
        pse = float(d.std(ddof=1) / np.sqrt(9254))
        key = "판정" if g == best else "참고 " + g
        rep[key] = {"gate": g, "fold1": f1, "fold2_b": f2, "public_se": pse}
        print(f"JG {key} gate {g}, {'+'.join(ref)} 가중 {w0} 완성본 대비: fold1 {f1['ndcg']['mean']:+.5f} se {f1['ndcg']['se'][0]:.5f}, "
              f"fold2 B {f2['ndcg']['mean']:+.5f} se {f2['ndcg']['se'][0]:.5f}, fold1 recall@20 {f1['recall']['mean']:+.5f}, public se {pse:.5f}", flush=True)
        if g == best:
            ok = f1["ndcg"]["mean"] > 0 and f2["ndcg"]["mean"] >= 0
    rep["통과"] = bool(ok)
    print(f"JG 통과 {ok}", flush=True)
    json.dump(rep, open("results/plrnn/judge_gate.json", "w"), ensure_ascii=False, indent=1)


def gateblend(js):
    """judge_gate.json이 고른 gate와 구간별 가중으로 최종 구성원 test 예측을 섞는다(experiments/plrsub.py blend와 같은 파일)"""
    from src.data import load_user_ids
    from src.submission import write_submission
    from submissions.member_rerank import CACHE, top20

    r, tag = json.load(open(js)), sys.argv[3]
    g = r["gate"]
    users = load_user_ids()
    n, ub = len(users), np.load(CACHE / "member_cand0_ub.npz")
    u, book = ub["u"], ub["book"]

    def z(m, seeds):
        ps = [np.load(CACHE / f"member_{m}{f'_s{s}' if s else ''}_test.npy") for s in seeds]
        assert all(len(p) == len(u) for p in ps)
        return sum(S.user_z(u, p, n) for p in ps) / len(ps)

    net = [NEW if m == "c4" else m for m in r["ref"]]
    nn = sum(z(m, range(6 if m == "plr" else 3)) for m in net) / len(net)
    gb = z("nestl100sp", range(12))
    b = gate_bins(gate_feats(u, nn, gb, n, fold_len(0, users)), np.array(r["len_cut"]))[g]
    w = np.array(r[g]["w"])[b]
    share = np.bincount(b, minlength=len(r[g]["w"])) / n
    print(f"gate {g} 구간별 가중 {r[g]['w']}, test 구간 사용자 비율 {np.round(share, 3).tolist()}, fold2 A {np.round(r[g]['share'], 3).tolist()}", flush=True)
    recs = top20(u, book, w[u] * nn + (1 - w[u]) * gb, n)
    out = Path("submissions/pending") / f"{tag}_avg.csv"
    write_submission(users, recs, out)
    old = pd.read_csv("submissions/submitted/nnmix4_avg.csv").iloc[:, 1:].to_numpy()
    print(f"{out} 형식 검사 통과. 앞선 제출과 1위 일치 {(old[:, 0] == recs[:, 0]).mean():.3f}, 상위 20개 겹침 "
          f"{np.mean([len(set(a) & set(c)) / 20 for a, c in zip(old, recs)]):.3f}", flush=True)


if __name__ == "__main__":
    {"train": train, "blend": blend, "gate": gate, "gateblend": gateblend}[sys.argv[1]](Path(sys.argv[2]))
