"""책 attribute tag를 넣은 EASE.

CEASE(M1, Jeunen et al., RecSys 2020)는 채널 c의 tag-item 행렬 T_c를 행 가중 √(α_c w_t)로 X 아래 쌓아
Gram에 Σ α_c T_cᵀ diag(w) T_c를 더한다. w_t = 1 / (tag 책 수)^γ다.
add-EASE(W1)는 X로 푼 B_X와 tag Gram만으로 푼 B_T를 (1 - a) B_X + a B_T로 섞는다.
열을 넓힌 EASE(M2)는 입력 Z = X[I, βTᵀ]에서 책 열만 복원하고, 책 j에서 j로 가는 경로 합 m_jᵀB_j(m_j = [e_j; βT_j])를
0으로 묶는다. P = (G_Z + λI)^-1, C = ZᵀX에서 B_j = P C_j - (m_jᵀ P C_j / m_jᵀ P m_j) P m_j이고 점수 행렬은 S = [I, βTᵀ]B다.
S4는 책 입력을 0으로 둔 복제 행(가중 ρ)을 더해 G_Z의 attribute 블록에 ρβ² T G Tᵀ, C의 attribute 행에 ρβ T G를 더한다.
M3는 attribute 열(X Tᵀ)만으로 책을 복원한다(m_j = T_j). β 0인 M2는 지금 EASE와 같다.
값은 fold5 단독 NDCG@20(끝 20권 1/j 사용자 벡터)으로 고른다.
서버: python -u -m experiments.cease tags results/cease
     CUDA_VISIBLE_DEVICES=N CH=author,genre python -u -m experiments.cease grid results/cease   (채널별 α, γ 격자)
     CUDA_VISIBLE_DEVICES=N python -u -m experiments.cease comb results/cease   (고른 채널 합치기, λ, W1)
     CUDA_VISIBLE_DEVICES=N OMP_NUM_THREADS=24 python -u -m experiments.cease wide results/cease   (M2, S4, M3)
     CUDA_VISIBLE_DEVICES=N python -u -m experiments.cease fold7 results/cease   (상위 판 fold7 순위)
     CUDA_VISIBLE_DEVICES=N OMP_NUM_THREADS=24 python -u -m experiments.cease out results/cease   (가족별 최고 판 fold1 상위 100권)
     CUDA_VISIBLE_DEVICES=N python -u -m experiments.cease gwide results/cease   (M1 γ 끝값 채널 넓히기, m1_wide.json)
     CUDA_VISIBLE_DEVICES=N FOLDS=1 python -u -m experiments.cease full results/cease   (후보 전체 원점수, CAND/cefull{k}.npz)
FOLD로 격자 fold를(표본 실행), AS로 α 격자를, BETAS로 β 격자를 바꾼다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ease_var import TOP, Data, dev, ndcg, score
import torch  # noqa: E402  (ease_var가 CUDA 할당 설정을 먼저 한다)

from src.cf import N_ITEMS
from src.data import load_books
from src.features import VOL_EDGES, first_author, normalize_publisher

LAM = 100
LAMS = (30, 300)
AS = tuple(float(x) for x in os.environ.get("AS", "0.3,1,3,10,30").split(","))
STEP = 3
GAMMAS = (0, 0.5)
MIN_BOOKS = 2
LAM_T = (1, 10, 100)
MIX = (0.05, 0.1, 0.2, 0.3, 0.5)
BETAS = tuple(float(x) for x in os.environ.get("BETAS", "0.3,1,3").split(","))
RHOS = (0, 1)
LAM_A = (10, 100, 1000)
STEP_A = 10
CHUNK = 4096
TOL = 0.0005
BASE5 = 0.34407
CH_ALL = ("author", "series", "publisher", "genre", "character", "franchise", "year", "pages", "servol")
WIDE_CH = ("author", "series", "publisher")
FOLD = int(os.environ.get("FOLD", "5"))


def build_tags(out):
    """채널마다 catalog 책 MIN_BOOKS권 이상인 tag의 (tag 번호, 책) 쌍을 tags.npz에 쓴다."""
    from experiments.sasrec_tune import YEAR_EDGES, attr_table
    out.mkdir(parents=True, exist_ok=True)
    bk = load_books()
    assert len(bk) == N_ITEMS
    key, vol = attr_table(keys_only=True)
    vol = np.asarray(vol, dtype=float)
    attrs = pd.read_pickle("results/llm_attr/attrs.pkl").attr.reindex(range(N_ITEMS)).tolist()

    def llm(k):
        res = []
        for a in attrs:
            v = a.get(k) if isinstance(a, dict) else None
            v = v if isinstance(v, list) else ([v] if v else [])
            res.append([str(t).strip().lower() for t in v if str(t).strip()])
        return res

    year = pd.to_datetime(bk.publication_date, errors="coerce").dt.year.to_numpy(dtype=float)
    page = bk.num_page.to_numpy(dtype=float)
    vb = np.digitize(np.nan_to_num(vol), VOL_EDGES)
    ch = {
        "author": [[first_author(a)] if isinstance(a, str) else [] for a in bk.author],
        "series": [[k] if k else [] for k in key],
        "publisher": [[p] if p else [] for p in map(normalize_publisher, bk.publisher)],
        "genre": llm("genre"),
        "character": llm("characters"),
        "franchise": [["f:" + t for t in f] + ["e:" + t for t in e] for f, e in zip(llm("franchise"), llm("event"))],
        "year": [[] if np.isnan(y) else [int(np.digitize(y, YEAR_EDGES))] for y in year],
        "pages": [[int(np.log2(p))] if p >= 1 else [] for p in page],
        "servol": [[f"{k}#{b}"] if k and not np.isnan(v) else [] for k, v, b in zip(key, vol, vb)],
    }
    arrs = {}
    for c, lists in ch.items():
        lists = [sorted(set(map(str, x))) for x in lists]
        b = np.repeat(np.arange(N_ITEMS), [len(x) for x in lists])
        codes, _ = pd.factorize(np.array([t for x in lists for t in x], dtype=object))
        keep = np.bincount(codes)[codes] >= MIN_BOOKS
        t, _ = pd.factorize(codes[keep])
        arrs[c + "_t"], arrs[c + "_b"] = t, b[keep]
        n = np.bincount(t)
        print(f"{c}: tag {len(n):,}, tag 있는 책 {len(np.unique(b[keep])) / N_ITEMS:.3f}, "
              f"tag당 책 중앙값 {np.median(n):.0f}, 최대 {n.max():,}", flush=True)
    np.savez(out / "tags.npz", **arrs)


def tag_mat(out, c, gamma, d=dev):
    """채널 c의 (tag 수, 책 수) 행렬. 행에 √w_t = (tag 책 수)^(-γ/2)를 곱해 TᵀT가 w_t 가중이 된다."""
    z = np.load(out / "tags.npz")
    t, b = z[c + "_t"], z[c + "_b"]
    n = np.bincount(t)
    T = torch.zeros(len(n), N_ITEMS, device=d)
    T[torch.tensor(t, device=d), torch.tensor(b, device=d)] = 1.0
    return T * torch.tensor(n, dtype=torch.float32, device=d).pow(-gamma / 2)[:, None]


def solve_g(build):
    """B = I - P / diag(P), 대각 0(experiments/ease_var.py solve와 같은 열 묶음 풀이). build()는 λ를 더한 Gram을 내고,
    cholesky_solve가 L을 한 벌 더 잡으므로 Gram은 Cholesky 뒤 바로 놓는다(호출한 쪽이 쥐고 있으면 GPU 24GB를 넘는다)."""
    L = torch.linalg.cholesky(build())
    torch.cuda.empty_cache()
    B = torch.empty(N_ITEMS, N_ITEMS)
    for s in range(0, N_ITEMS, CHUNK):
        e = min(s + CHUNK, N_ITEMS)
        eye = torch.zeros(N_ITEMS, e - s, device=dev)
        eye[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)] = 1.0
        P = torch.cholesky_solve(eye, L)
        P /= -P[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)]
        P[torch.arange(s, e, device=dev), torch.arange(e - s, device=dev)] = 0.0
        B[:, s:e] = P.cpu()
    del L, eye, P
    torch.cuda.empty_cache()
    return B


def add_tags(G, out, chans):
    """G에 Σ α_c T_cᵀ diag(w) T_c를 열 묶음마다 더한다. chans는 [채널, γ, α] 목록."""
    for c, g, a in chans:
        if a == 0:
            continue
        T = tag_mat(out, c, g)
        for s in range(0, N_ITEMS, CHUNK):
            e = min(s + CHUNK, N_ITEMS)
            G[:, s:e].addmm_(T.T, T[:, s:e], alpha=a)
        del T
    return G


def x_gram(data):
    """XᵀX를 CPU에 한 번만 만들어 둔다."""
    if not hasattr(data, "G0"):
        data.G0 = data.gram(0.0).cpu()
        torch.cuda.empty_cache()
    return data.G0


def cease_B(data, out, chans, lam):
    def build():
        G = x_gram(data).to(dev)
        add_tags(G, out, chans)
        G.diagonal().add_(lam)
        return G
    return solve_g(build)


def tag_B(data, out, chans, lam_t):
    """tag Gram만으로 푼 EASE(W1의 B_T). tag가 없는 책은 열이 0이다."""
    def build():
        G = torch.zeros(N_ITEMS, N_ITEMS, device=dev)
        add_tags(G, out, chans)
        G.diagonal().add_(lam_t)
        return G
    return solve_g(build)


def wide_parts(data, out):
    """M2, M3가 쓰는 XᵀX, T(WIDE_CH 셋, γ 0), XᵀX Tᵀ, T XᵀX Tᵀ를 CPU에 둔다."""
    G0 = x_gram(data).to(dev)
    T = torch.cat([tag_mat(out, c, 0) for c in WIDE_CH])
    GT = G0 @ T.T
    TGT = T @ GT
    parts = (data.G0, T.cpu(), GT.cpu(), TGT.cpu())
    del G0, T, GT, TGT
    torch.cuda.empty_cache()
    return parts


def wide_solve(parts, beta, rho, lam):
    """M2(ρ 0)와 S4(ρ > 0)의 책 x 책 점수 행렬 S = [I, βTᵀ]B(CPU)."""
    G0, T, GT, TGT = parts
    n = N_ITEMS
    Gz = torch.empty(n + len(T), n + len(T))
    Gz[:n, :n] = G0
    Gz[:n, n:] = beta * GT
    Gz[n:, :n] = beta * GT.T
    Gz[n:, n:] = (1 + rho) * beta ** 2 * TGT
    Gz.diagonal().add_(lam)
    L = torch.linalg.cholesky(Gz)
    del Gz
    P = torch.cholesky_inverse(L)
    del L
    # P G_Z = I의 책 열에서 P C = I[:, :n] - λ P[:, :n] + ρβ P[:, n:] T XᵀX
    B = -lam * P[:, :n]
    B[:n].diagonal().add_(1.0)
    if rho:
        B.addmm_(P[:, n:], GT.T, alpha=rho * beta)
    PM = P[:, :n] + beta * (P[:, n:] @ T)
    del P
    num = B[:n].diagonal() + beta * (T * B[n:]).sum(0)
    den = PM[:n].diagonal() + beta * (T * PM[n:]).sum(0)
    B -= PM * (num / den)
    del PM
    return B[:n] + beta * (T.T @ B[n:])


def attr_solve(parts, lam):
    """M3: attribute 열 X Tᵀ만으로 책을 복원하고 책 자신의 attribute 경로 합을 0으로 묶은 S = TᵀB(CPU)."""
    _, T, GT, TGT = parts
    Ga = TGT.clone()
    Ga.diagonal().add_(lam)
    P = torch.cholesky_inverse(torch.linalg.cholesky(Ga))
    B = P @ GT.T
    PM = P @ T
    num, den = (T * B).sum(0), (T * PM).sum(0)
    # attribute가 없는 책은 경로가 없어 제약이 비어 있다
    B -= PM * torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(den))
    return T.T @ B


def build_S(data, out, cfg, parts=None):
    """설정 하나의 책 x 책 점수 행렬(CPU)."""
    k = cfg["kind"]
    if k == "cease":
        return cease_B(data, out, cfg["chans"], cfg["lam"])
    if k == "add":
        return (1 - cfg["a"]) * cease_B(data, out, [], LAM) + cfg["a"] * tag_B(data, out, cfg["chans"], cfg["lam_t"])
    parts = parts or wide_parts(data, out)
    if k == "m2":
        return wide_solve(parts, cfg["beta"], cfg["rho"], LAM)
    return attr_solve(parts, cfg["lam"])


def evaluate(data, S):
    S = S.to(dev)
    r = ndcg(data, score(data, S, 0.0, "last20")[0])
    del S
    torch.cuda.empty_cache()
    return r


def widen(f, grid, res, step):
    """grid 끝값에서 골리면 step배씩 넓히고 더 낫지 않으면 멈춘다. res는 값별 점수, f는 값 하나를 재는 함수."""
    best = max(grid, key=res.get)
    if best not in (min(grid), max(grid)) or len(grid) < 2:
        return
    m = step if best == max(grid) else 1 / step
    v = best
    while True:
        w = v * m
        res[w] = f(w)
        if res[w] <= res[v]:
            return
        v = w


def grid(out):
    """채널마다 γ와 α 격자(넓히기 포함)의 fold5 점수를 grid_<채널>.json에 쓴다."""
    data = Data(FOLD)
    base = evaluate(data, cease_B(data, out, [], LAM))
    print(f"fold{FOLD} 기준(α 0, λ {LAM}) {base:.5f}", flush=True)
    if FOLD == 5 and abs(base - BASE5) > TOL:
        print(f"예상 밖: 기준이 ease_var tune {BASE5}과 {TOL} 넘게 다르다", flush=True)
    for c in os.environ["CH"].split(","):
        rows = []
        for g in GAMMAS:
            res = {}

            def f(a):
                r = evaluate(data, cease_B(data, out, [[c, g, a]], LAM))
                print(f"fold{FOLD} {c} γ {g} α {a:g}: {r:.5f} ({r - base:+.5f})", flush=True)
                return r

            for a in AS:
                res[a] = f(a)
            widen(f, AS, res, STEP)
            rows += [[g, a, r] for a, r in res.items()]
        (out / f"grid_{c}.json").write_text(json.dumps({"base": base, "rows": rows}), encoding="utf-8")


def chosen(out):
    """채널마다 기준보다 높은 최고 (γ, α). 없으면 그 채널은 뺀다(α 0)."""
    res = []
    for c in CH_ALL:
        z = json.loads((out / f"grid_{c}.json").read_text(encoding="utf-8"))
        g, a, r = max(z["rows"], key=lambda x: x[2])
        print(f"{c}: 최고 γ {g} α {a:g} {r:.5f}(기준 {z['base']:.5f})", flush=True)
        if r > z["base"]:
            res.append([c, g, a, r])
    # 시리즈 키와 권 구간 tag는 시리즈 키 채널 대신 쓰므로 둘 중 높은 쪽만 남긴다
    sv = [x for x in res if x[0] in ("series", "servol")]
    if len(sv) > 1:
        res.remove(min(sv, key=lambda x: x[3]))
    return [x[:3] for x in res]


def comb(out):
    """고른 채널을 합친 판의 λ, W1 add-EASE의 λ_T와 a를 fold5에서 재 comb.json에 쓴다."""
    data = Data(FOLD)
    chans = chosen(out)
    print(f"합칠 채널 {chans}", flush=True)
    rows = []
    res = {}

    def f(lam):
        r = evaluate(data, cease_B(data, out, chans, lam))
        print(f"fold{FOLD} 합친 판 λ {lam:g}: {r:.5f}", flush=True)
        rows.append([{"kind": "cease", "chans": chans, "lam": lam}, r])
        return r

    # 고른 채널이 없으면 λ만 바꾼 EASE라 M1 가족 판을 만들지 않는다
    if chans:
        for lam in (LAM, *LAMS):
            res[lam] = f(lam)
        widen(f, sorted(res), res, STEP)
    # W1: chans가 비면 I1 세 채널을 가중 1로 쓴다
    wch = chans or [[c, 0, 1] for c in WIDE_CH]
    BX = cease_B(data, out, [], LAM)
    for lam_t in LAM_T:
        BT = tag_B(data, out, wch, lam_t)
        for a in MIX:
            r = evaluate(data, (1 - a) * BX + a * BT)
            print(f"fold{FOLD} W1 λ_T {lam_t:g} a {a:g}: {r:.5f}", flush=True)
            rows.append([{"kind": "add", "chans": wch, "lam_t": lam_t, "a": a}, r])
        del BT
    (out / "comb.json").write_text(json.dumps(rows), encoding="utf-8")


def wide(out):
    """M2 β 격자(넓히기 포함), 최고 β의 S4 ρ, M3 λ_a 격자의 fold5 점수를 wide.json에 쓴다."""
    data = Data(FOLD)
    parts = wide_parts(data, out)
    print(f"attribute 열 {len(parts[1]):,}개, Gram {N_ITEMS + len(parts[1]):,}열", flush=True)
    # β 0인 M2는 지금 EASE와 같아야 한다(예상 밖 갈래)
    d = (wide_solve(parts, 0.0, 0, LAM) - cease_B(data, out, [], LAM)).abs().max().item()
    print(f"β 0 M2와 지금 EASE 점수 행렬 최대 차 {d:.2e}", flush=True)
    rows = []
    res = {}

    def f(beta):
        r = evaluate(data, wide_solve(parts, beta, 0, LAM))
        print(f"fold{FOLD} M2 β {beta:g}: {r:.5f}", flush=True)
        rows.append([{"kind": "m2", "beta": beta, "rho": 0}, r])
        return r

    for b in BETAS:
        res[b] = f(b)
    widen(f, BETAS, res, STEP)
    beta = max(res, key=res.get)
    for rho in RHOS[1:]:
        r = evaluate(data, wide_solve(parts, beta, rho, LAM))
        print(f"fold{FOLD} S4 β {beta:g} ρ {rho:g}: {r:.5f}", flush=True)
        rows.append([{"kind": "m2", "beta": beta, "rho": rho}, r])
    res3 = {}

    def f3(lam):
        r = evaluate(data, attr_solve(parts, lam))
        print(f"fold{FOLD} M3 λ_a {lam:g}: {r:.5f}", flush=True)
        rows.append([{"kind": "m3", "lam": lam}, r])
        return r

    for lam in LAM_A:
        res3[lam] = f3(lam)
    widen(f3, LAM_A, res3, STEP_A)
    (out / "wide.json").write_text(json.dumps({"m2_beta0_diff": d, "rows": rows}), encoding="utf-8")


def family(cfg):
    return "m1" if cfg["kind"] == "cease" else "w1" if cfg["kind"] == "add" else "m3" if cfg["kind"] == "m3" else "m2"


def all_rows(out):
    rows = json.loads((out / "comb.json").read_text(encoding="utf-8"))
    rows += json.loads((out / "wide.json").read_text(encoding="utf-8"))["rows"]
    return rows


def base5(out):
    return json.loads((out / f"grid_{CH_ALL[0]}.json").read_text(encoding="utf-8"))["base"]


def picks(out):
    """가족(M1, W1, M2와 S4, M3)마다 fold5 최고 판."""
    best = {}
    for cfg, r in all_rows(out):
        f = family(cfg)
        if f not in best or r > best[f][1]:
            best[f] = (cfg, r)
    return best


def fold7(out):
    """가족마다 fold5 최고 판과 지금 EASE를 fold7에서 다시 재 fold7.json에 쓴다(기록만 하고 판을 바꾸지 않는다)."""
    data = Data(7)
    top = list(picks(out).values())
    res = [[{"kind": "cease", "chans": [], "lam": LAM}, base5(out), evaluate(data, cease_B(data, out, [], LAM))]]
    print(f"fold7 지금 EASE {res[0][2]:.5f}", flush=True)
    parts = wide_parts(data, out) if any(family(c) in ("m2", "m3") for c, _ in top) else None
    for cfg, r5 in top:
        r = evaluate(data, build_S(data, out, cfg, parts))
        print(f"fold7 {cfg}: {r:.5f}(fold5 {r5:.5f})", flush=True)
        res.append([cfg, r5, r])
    (out / "fold7.json").write_text(json.dumps(res), encoding="utf-8")


def output(out):
    """fold5에서 지금 EASE를 넘은 가족 최고 판과 대조군 지금 EASE(base)의 fold1 상위 TOP권을 top1_<가족>.npz로 쓴다."""
    data = Data(1)
    b5 = base5(out)
    best = {f: x for f, x in picks(out).items() if x[1] > b5}
    print(f"fold5 기준 {b5:.5f}을 넘은 가족 {sorted(best)}", flush=True)
    if not best:
        print("fold5에서 지금 EASE를 넘은 판이 없다", flush=True)
    best["base"] = ({"kind": "cease", "chans": [], "lam": LAM}, b5)
    parts = wide_parts(data, out) if {"m2", "m3"} & set(best) else None
    for f, (cfg, r5) in best.items():
        S = build_S(data, out, cfg, parts).to(dev)
        books, scores = score(data, S, 0.0, "last20")
        del S
        torch.cuda.empty_cache()
        assert books.shape[1] == TOP
        np.savez_compressed(out / f"top1_{f}.npz", users=data.users, books=books, scores=scores)
        print(f"fold1 {f} {cfg}: {ndcg(data, books):.5f}(fold5 {r5:.5f})", flush=True)
    (out / "picks.json").write_text(json.dumps(best), encoding="utf-8")


def gwide(out):
    """picks.json M1 판에서 γ가 격자 끝(GAMMAS 최댓값)인 채널의 γ를 2배씩 넓히며 α를 그대로와 STEP배로 함께 잰다.
    채널마다 더 낫지 않으면 멈추고, 고른 판을 m1_wide.json에 쓴다."""
    data = Data(FOLD)
    cfg, r0 = json.loads((out / "picks.json").read_text(encoding="utf-8"))["m1"]
    chans = [list(x) for x in cfg["chans"]]
    best = evaluate(data, cease_B(data, out, chans, cfg["lam"]))
    print(f"fold{FOLD} M1 다시 잼 {best:.5f}(앞선 값 {r0:.5f})", flush=True)
    rows = [[chans, best]]
    for i, (c, g, a) in enumerate(cfg["chans"]):
        if g != max(GAMMAS):
            continue
        while True:
            g2, cur, up = chans[i][1] * 2, chans[i], None
            for a2 in (cur[2], cur[2] * STEP):
                trial = [x if j != i else [c, g2, a2] for j, x in enumerate(chans)]
                r = evaluate(data, cease_B(data, out, trial, cfg["lam"]))
                print(f"fold{FOLD} {c} γ {g2:g} α {a2:g}: {r:.5f}({r - best:+.5f})", flush=True)
                rows.append([trial, r])
                if r > best and (up is None or r > up[1]):
                    up = (trial, r)
            if up is None:
                break
            chans, best = up
    pick = {"kind": "cease", "chans": chans, "lam": cfg["lam"]}
    print(f"고른 판 {pick}: {best:.5f}", flush=True)
    # fold7 순위는 기록만 하고 판을 바꾸지 않는다
    del data
    d7 = Data(7)
    f7 = {"m1": evaluate(d7, cease_B(d7, out, cfg["chans"], cfg["lam"]))}
    if chans != cfg["chans"]:
        f7["pick"] = evaluate(d7, cease_B(d7, out, chans, cfg["lam"]))
    print(f"fold7 {f7}", flush=True)
    (out / "m1_wide.json").write_text(json.dumps({"pick": [pick, best], "rows": rows, "fold7": f7}), encoding="utf-8")


def full(out):
    """후보 전체 CEASE 원점수. m1_wide.json의 고른 판 B를 fold마다 그 fold 이력으로 풀어 전체 이력(all)과 끝 20권 1/j(last20)
    사용자 벡터 점수를 내고, CAND/cand{k}.pkl의 (u, book) 위치에서 원점수를 뽑아 행 순서대로 CAND/cefull{k}.npz에 쓴다
    (experiments/ease_var.py full과 같은 풀이)."""
    cand = Path(os.environ.get("CAND", "results/rerank3"))
    cfg = json.loads((out / "m1_wide.json").read_text(encoding="utf-8"))["pick"][0]
    print(f"판 {cfg}", flush=True)
    for k in map(int, os.environ.get("FOLDS", "1")):
        c = pd.read_pickle(cand / f"cand{k}.pkl")
        u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy().astype(np.int64)
        del c
        data = Data(k)
        # 후보의 u는 y{k}.npz 사용자 위치다
        assert (data.users == np.load(cand / f"y{k}.npz")["users"]).all()
        order = np.argsort(u, kind="stable")
        bounds = np.searchsorted(u[order], np.arange(len(data.users) + 1))
        B = cease_B(data, out, cfg["chans"], cfg["lam"]).to(dev)
        res = {kind: np.full(len(u), np.nan, np.float32) for kind in ("all", "last20")}
        bs = int(os.environ.get("BS", "2048"))
        for s in range(0, len(data.users), bs):
            e = min(s + bs, len(data.users))
            rows = order[bounds[s]:bounds[e]]
            ru, rb = torch.tensor(u[rows] - s, device=dev), torch.tensor(b[rows], device=dev)
            for kind in res:
                x, _ = data.vec(kind, s, e)
                res[kind][rows] = (x @ B)[ru, rb].cpu().numpy()
        del B, data
        torch.cuda.empty_cache()
        np.savez(cand / f"cefull{k}.npz", u=u, book=b, cefall=res["all"], ceflast=res["last20"])
        print(f"fold{k} cefull 끝, 행 {len(u):,}, 결측 all {np.isnan(res['all']).mean():.4f}, "
              f"last20 {np.isnan(res['last20']).mean():.4f}", flush=True)


if __name__ == "__main__":
    {"tags": build_tags, "grid": grid, "comb": comb, "wide": wide, "fold7": fold7, "out": output, "gwide": gwide,
     "full": full}[sys.argv[1]](Path(sys.argv[2]))
