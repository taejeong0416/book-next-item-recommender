"""embedding 이웃 hubness 축소 1차 검사.

범용 텍스트 embedding(results/text_emb/qwen06b.npy)과 공동 독서 쌍 fine-tune embedding(ft_note_400k_d1024)에
CSLS(책 쪽 K 5, 10, 50 행 옮김, K 10 전체 옮김, 양쪽 K 10), 가우시안 mutual proximity(무작위 책 표본 거리 분포), mutual kNN,
centering을 걸어 catalog 전체에서 이웃 top 100을 다시 뽑는다. 대조군은 원 cosine, 원 cosine 행 옮김(ctl_<embedding>_rowcos),
ACE λ 0, 50, 5000이고 고르는 후보에 넣지 않는다. 판은 fold5 출처 단독 recall@50으로
embedding마다 축소 판 상위 3개를 fold7에서 다시 재 하나를 고르고(experiments/pair_emb.py select와 같은 절차), ACE 판은 fold5로 고른다.
고른 판, 원 판, ACE 판, 행 옮김 판, CSLS K 10 판의 fold1 출력을 만들어 experiments/first_check.py와 같은 기준 blend, 풀 밖 회수를 재고,
축소 판과 기준 판(원, 행 옮김, ACE 중 높은 쪽), 행 옮김 판과 원, ACE 중 높은 쪽의 사용자별 차이를 짝지어 se를 낸다. 결과는 out/hub_select.json이고 출력 이름은 hub_<embedding>_<판>이다.
서버: CUDA_VISIBLE_DEVICES=N python -u -m experiments.hub_emb results/pair_emb
이웃 행렬 저장: CUDA_VISIBLE_DEVICES=N python -u -m experiments.hub_emb results/pair_emb save
HUB_SAMPLE=1이면 범용 embedding에 CSLS K 10, ACE λ 50만 건다(표본 실행).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from experiments.cover_emb import Fold
from experiments.first_check import W as BLEND_W
from experiments.pair_emb import CONFIRM, REPORT, SELECT, TOP_CONFIRM, embedding, neighbors, unit
from src.blend import blend_many, softmax, sum_norm
from src.cf import N_ITEMS
from src.data import load_interactions
from src.metrics import ndcg_per_user, paired

TOP_K = 100  # 이웃 수(experiments/pair_emb.py neighbors와 같다)
CSLS_K = (5, 10, 50)
CSLS_WIDE = {5: 2, 50: 100}  # 범위 끝 K가 골라지면 더 재는 값
MKNN_K = 50
MP_SAMPLE = 2000
ACE_L = (0, 50, 5000)
BLOCK = 4096
EMBS = {"raw": "raw", "note": "ft_note_400k_d1024"}
# 표본 실행: 범용 embedding 하나에 판마다 값 하나만 걸어 모든 경로를 실제 규모로 지난다(출력 이름이 같아 본 실행이 다시 쓴다)
if os.environ.get("HUB_SAMPLE") == "1":
    EMBS, CSLS_K, ACE_L = {"raw": "raw"}, (10,), (50,)
AGGS = ("last", "u20")
EPS = 1e-3


def hub_W(E, kind, k=10):
    """E 행끼리 축소 점수로 catalog 전체에서 top 100을 뽑은 이웃 행렬(자기 자신 제외).
    csls, cslsg: cos - r(d) / 2, cslsq: cos - (r(q) + r(d)) / 2, rowcos: cos, mp: 가우시안 mutual proximity.
    csls와 rowcos는 값을 행마다 100번째 값만큼 옮기고, cslsg와 cslsq는 전체 최솟값만큼 옮긴 뒤 EPS를 더한다
    (행마다 옮기면 cslsq의 r(q) 항이 지워진다)"""
    import torch

    d = torch.from_numpy(np.ascontiguousarray(E, np.float32)).cuda()
    n = len(E)
    if kind in ("csls", "cslsg", "cslsq"):
        r = torch.empty(n, device="cuda")
        for s in range(0, n, BLOCK):
            e = min(s + BLOCK, n)
            S = d[s:e] @ d.T
            S[torch.arange(e - s), torch.arange(s, e)] = -1
            r[s:e] = S.topk(k, dim=1).values.mean(1)
    if kind == "mp":
        g = torch.Generator(device="cuda").manual_seed(0)
        idx = torch.randperm(n, generator=g, device="cuda")[:MP_SAMPLE]
        D0 = 1 - d @ d[idx].T
        mu, sd = D0.mean(1), D0.std(1).clamp_min(1e-6)
    rows, cols, vals = [], [], []
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        S = d[s:e] @ d.T
        if kind in ("csls", "cslsg"):
            S = S - r[None, :] / 2
        elif kind == "cslsq":
            S = S - (r[s:e, None] + r[None, :]) / 2
        elif kind == "mp":
            dist = 1 - S
            S = (1 - torch.special.ndtr((dist - mu[s:e, None]) / sd[s:e, None])) * \
                (1 - torch.special.ndtr((dist - mu[None, :]) / sd[None, :]))
        S[torch.arange(e - s), torch.arange(s, e)] = -np.inf
        v, ix = S.topk(TOP_K, dim=1)
        if kind in ("csls", "rowcos"):
            v = v - v[:, -1:] + EPS
        rows.append(np.repeat(np.arange(s, e), TOP_K))
        cols.append(ix.cpu().numpy().ravel())
        vals.append(v.cpu().numpy().ravel())
    vals = np.concatenate(vals)
    if kind in ("cslsg", "cslsq"):
        vals = vals - vals.min() + EPS
    W = sp.csr_matrix((np.maximum(vals, 0), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    W.eliminate_zeros()
    return W


def mknn_W(E):
    """원 cosine에서 서로의 top MKNN_K에 든 쌍만 남긴 이웃 행렬"""
    B = neighbors(E, E, top_k=MKNN_K)
    return B.multiply((B.T > 0).astype(np.float32)).tocsr()


def ace_E(E, lam):
    """ACE 특이값 축소 sqrt(σ²/(σ²+λ))(experiments/pair_emb.py ace를 embedding을 받게 옮긴 것)"""
    U, S, _ = np.linalg.svd(E.astype(np.float32), full_matrices=False)
    return unit(U * np.sqrt(S ** 2 / (S ** 2 + lam)))


def variants(out, e):
    """embedding e의 판 이름 -> 이웃 행렬을 만드는 함수. 원 판과 범용 ACE 판은 experiments/pair_emb.py 이름을 그대로 쓴다"""
    E = embedding(out, EMBS[e])[1]
    v = {EMBS[e]: lambda: neighbors(E, E)}
    for lam in ACE_L:
        v[f"ace{lam}" if e == "raw" else f"hub_{e}_ace{lam}"] = lambda lam=lam: (lambda A: neighbors(A, A))(ace_E(E, lam))
    for k in CSLS_K:
        v[f"hub_{e}_csls{k}"] = lambda k=k: hub_W(E, "csls", k)
    v[f"hub_{e}_cslsg10"] = lambda: hub_W(E, "cslsg", 10)
    v[f"hub_{e}_cslsq10"] = lambda: hub_W(E, "cslsq", 10)
    v[f"ctl_{e}_rowcos"] = lambda: hub_W(E, "rowcos")
    v[f"hub_{e}_mp"] = lambda: hub_W(E, "mp")
    v[f"hub_{e}_mknn{MKNN_K}"] = lambda: mknn_W(E)
    v[f"hub_{e}_center"] = lambda: (lambda C: neighbors(C, C))(unit(E - E.mean(0)))
    return v, E


def run(f, out, name, make, aggs=AGGS):
    need = any(not (out / f"{name}_{a}_top{f.k}.npz").exists() for a in aggs)
    return f.run(out, make() if need else None, name, aggs)


def check(paths):
    """fold1 출력마다 experiments/first_check.py와 같은 기준 blend 이득(비중 BLEND_W)과 풀 밖 정답 회수, 최고 비중의 사용자별 NDCG@20"""
    import pandas as pd

    t = np.load("results/blend/e036_top1.npz")
    e = np.load("results/ease/ease100_top1.npz")
    sas = [np.load(f"results/sasrec_tune/top1_fold5_best{x}.npz") for x in ("", "_s1", "_s2")]
    y = t["y"]
    bb = [t["books"], *(z["books"] for z in sas), e["books"]]
    bp = [sum_norm(t["scores"]), *(softmax(z["scores"]) for z in sas), sum_norm(e["scores"])]
    base = ndcg_per_user(blend_many(bb, bp, (0.25, 0.25 / 3, 0.25 / 3, 0.25 / 3, 0.5)), y)
    c = pd.read_pickle("results/rerank3/cand1.pkl")[["u", "book", "label"]]
    pool = np.sort(c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy())
    in_pool = np.zeros(len(y), bool)
    in_pool[c.u[c.label == 1].to_numpy()] = True
    res = {}
    for path in paths:
        z = np.load(path)
        assert (z["users"] == t["users"]).all()
        kb = z["books"]
        top50 = kb[:, :50]
        new = (top50 >= 0) & ~np.isin(np.arange(len(y))[:, None] * N_ITEMS + top50, pool)
        got_u = (~in_pool & (new & (top50 == y[:, None])).any(1)).astype(np.float64)
        got = float(got_u.mean())
        per = {}
        for x in BLEND_W[1:]:
            w = (0.25 * (1 - x), *(0.25 / 3 * (1 - x),) * 3, 0.5 * (1 - x), x)
            per[x] = ndcg_per_user(blend_many(bb + [kb], bp + [sum_norm(np.where(kb >= 0, z["scores"], 0))], w), y)
        gain = {x: paired([v], [base]) for x, v in per.items()}
        bx = max(gain, key=lambda x: gain[x]["mean"])
        res[path] = {"풀 밖 회수": got, "비중": bx, "이득": float(gain[bx]["mean"]), "se": float(gain[bx]["se"]), "per": per[bx], "got_u": got_u}
        print(f"{path}: 풀 밖 정답 회수 {got:.4f}, 기준 blend 최고 비중 {bx} 이득 {gain[bx]['mean']:+.5f} se {gain[bx]['se']:.5f}",
              flush=True)
    return res


def main(out):
    df = load_interactions()
    f5, f7, f1 = Fold(df, SELECT), Fold(df, CONFIRM), Fold(df, REPORT)
    res, paths = {}, {}
    for e in EMBS:
        v, E = variants(out, e)
        score = {(n, a): r for n, mk in v.items() for a, r in run(f5, out, n, mk).items()}
        best_k = max(CSLS_K, key=lambda k: max(score[f"hub_{e}_csls{k}", a] for a in AGGS))
        if best_k in CSLS_WIDE:
            k2 = CSLS_WIDE[best_k]
            v[f"hub_{e}_csls{k2}"] = lambda k2=k2: hub_W(E, "csls", k2)
            score |= {(f"hub_{e}_csls{k2}", a): r for a, r in run(f5, out, f"hub_{e}_csls{k2}", v[f"hub_{e}_csls{k2}"]).items()}
        top = sorted((c for c in score if c[0].startswith(f"hub_{e}_") and "_ace" not in c[0]), key=score.get, reverse=True)[:TOP_CONFIRM]
        conf = {c: run(f7, out, c[0], v[c[0]], (c[1],))[c[1]] for c in top}
        # fold7에서 fold5 1위가 상위 3개 중 1위가 아니면 두 fold recall@50 평균 1위를 고른다(experiments/pair_emb.py select)
        hub = top[0] if max(conf, key=conf.get) == top[0] else max(top, key=lambda c: score[c] + conf[c])
        ace = max((c for c in score if "ace" in c[0]), key=score.get)
        orig = max((c for c in score if c[0] == EMBS[e]), key=score.get)
        row = max((c for c in score if c[0] == f"ctl_{e}_rowcos"), key=score.get)
        h1 = max((c for c in score if c[0] == f"hub_{e}_csls10"), key=score.get)
        res[e] = {"fold5": {"/".join(c): round(r, 5) for c, r in sorted(score.items(), key=lambda x: -x[1])},
                  "fold7": {"/".join(c): round(r, 5) for c, r in conf.items()},
                  "축소 판": "/".join(hub), "ACE 판": "/".join(ace), "원 판": "/".join(orig), "행 옮김 판": "/".join(row)}
        paths[e] = {}
        for role, (n, a) in (("원", orig), ("ACE", ace), ("행 옮김", row), ("H1", h1), ("축소", hub)):
            run(f1, out, n, v[n], (a,))
            paths[e][role] = str(out / f"{n}_{a}_top{REPORT}.npz")
        print(f"{e}: 원 {orig} {score[orig]:.4f}, ACE {ace} {score[ace]:.4f}, 축소 {hub} {score[hub]:.4f}", flush=True)
    chk = check(list(dict.fromkeys(p for e in paths for p in paths[e].values())))
    for e, ps in paths.items():
        h = chk[ps["축소"]]
        ref = max(("원", "행 옮김", "ACE"), key=lambda r: chk[ps[r]]["이득"])
        d = paired([h["per"]], [chk[ps[ref]]["per"]])
        pref = max(("원", "행 옮김", "ACE"), key=lambda r: chk[ps[r]]["풀 밖 회수"])
        rref = max(("원", "ACE"), key=lambda r: chk[ps[r]]["이득"])
        dr = paired([chk[ps["행 옮김"]]["per"]], [chk[ps[rref]]["per"]])
        dp = paired([h["got_u"]], [chk[ps[pref]]["got_u"]])
        res[e]["fold1"] = {r: {k: x for k, x in chk[p].items() if k not in ("per", "got_u")} for r, p in ps.items()}
        res[e]["축소 대 기준"] = {"기준": ref, "차이": float(d["mean"]), "se": float(d["se"])}
        res[e]["풀 밖 축소 대 기준"] = {"기준": pref, "차이": float(dp["mean"]), "se": float(dp["se"])}
        res[e]["행 옮김 대 기준"] = {"기준": rref, "차이": float(dr["mean"]), "se": float(dr["se"])}
        print(f"R {e}: 축소 판 blend 이득 {h['이득']:+.5f}, 기준({ref}) {chk[ps[ref]]['이득']:+.5f}, 차이 {d['mean']:+.5f} se {d['se']:.5f}, "
              f"풀 밖 회수 {h['풀 밖 회수']:.4f}, 기준({pref}) 대비 {dp['mean']:+.5f} se {dp['se']:.5f}", flush=True)
        print(f"R {e}: 행 옮김 판 blend 이득 {chk[ps['행 옮김']]['이득']:+.5f}, 기준({rref}) 대비 {dr['mean']:+.5f} se {dr['se']:.5f}", flush=True)
    (out / "hub_select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


SAVE_BIG = (100, 200)  # 큰 K 후보


def save(out):
    """1차 검사를 통과한 범용 CSLS 행 옮김 판(hub_W kind csls)의 이웃 행렬을 K 10과 큰 K로 저장한다(experiments/rerank.py csls).
    큰 K는 SAVE_BIG 중 fold5 u20 recall@50 상위 둘을 fold7에서 다시 봐 고른다(main과 같은 규칙)"""
    df = load_interactions()
    f5, f7 = Fold(df, SELECT), Fold(df, CONFIRM)
    E = embedding(out, EMBS["raw"])[1]
    W = {k: hub_W(E, "csls", k) for k in (10, *SAVE_BIG)}
    r5 = {k: run(f5, out, f"hub_raw_csls{k}", lambda k=k: W[k], ("u20",))["u20"] for k in W}
    top = sorted(SAVE_BIG, key=r5.get, reverse=True)[:2]
    r7 = {k: run(f7, out, f"hub_raw_csls{k}", lambda k=k: W[k], ("u20",))["u20"] for k in top}
    big = top[0] if max(r7, key=r7.get) == top[0] else max(top, key=lambda k: r5[k] + r7[k])
    sp.save_npz(out / "csls_raw_W10.npz", W[10])
    sp.save_npz(out / "csls_raw_Wbig.npz", W[big])
    res = {"fold5 u20": r5, "fold7 u20": r7, "큰 K": big}
    (out / "csls_save.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"CSLS 저장: K 10, 큰 K {big}, fold5 u20 " + ", ".join(f"K {k} {v:.4f}" for k, v in r5.items()), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "save":
        save(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
