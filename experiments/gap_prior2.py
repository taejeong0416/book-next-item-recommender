"""간격 구간 확률 개선과 EM 붕괴 원인.

사용자 간격 이력 feature(src.features.gap_history)를 넣은 간격 분류기로 gap_prior의 간격 구간 reranker 점수(gapf)를 다시 섞는다.
분류기 입력 판(처리 없음, 자리표시와 동률 처리, 처리와 학습 가중)은 fold1, fold2 B, fold3 세 곳의 log loss로 고르고,
분류기 형태(multi, log 간격 분위수 회귀)와 보정(없음, TS, VS, BCTS)은 fold2 A에서 고른다. EM은 보정 posterior 평균을 source prior로
둔다(Alexandari et al., ICML 2020). 진단으로 구성 추정용 분류기(u_to_end 뺌), BBSE soft와 특이값(Lipton et al., ICML 2018),
구간별 reliability를 남기고, 결합 변형으로 FWLS(Sill et al., 2009), 라우팅, 최소 순위 결합을 잰다.
서버: python -u -m experiments.gap_prior2 results/rerank3           (결과 results/gap_prior2/report.json)
      python -u -m experiments.gap_prior2 results/rerank3 reval ugap (ugap 묶음 reranker의 fold1, fold2 B 짝지은 차이, reval_ugap.json)
      python -u -m experiments.gap_prior2 results/rerank3 seedn alp14x6 alp14,...,alp14_s5 alp14,alp14_s1,alp14_s2 (seed 묶음 둘의 순위 평균 비교, seedn_alp14x6.json)
      python -u -m experiments.gap_prior2 results/rerank3 splice p98 alp14,alp14_s1,alp14_s2 alp14l100sp,alp14l100sp_s1,alp14l100sp_s2 (이어 붙이기, splice_p98.json)
      python -u -m experiments.gap_prior2 results/rerank3 core5 c5 alp14l100c5,... alp14l100,... (5회 미만 책 진단과 test 꼴 비교, core5_c5.json)
      python -u -m experiments.gap_prior2 results/rerank3 blend    (reranker 변형 출력 블렌드, blend_sel.json. P20_POOL로 구성원을 줄인다)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from experiments.gap_prior import NJ, SEEDS, T_GRID, UCOLS, K, _lgb, adjust, cmp, em_prior, metrics, mix, nll, ranks, rows, seedrank, soft, split2, usoftmax
from experiments.gap_prior import R as R1
from experiments.rerank import GAP_EDGES, UGAP_COLS, ugap_frame
from src.data import load_interactions
from src.segments import answer_ts
from src.split import leave_last_out

R = Path("results/gap_prior2")
FOLDS = (0, 1, 2, 3, 4, 6)
DAY = 86400.0
# log 간격 분위수 회귀의 분위수
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
# 구간 softmax 온도(gap_prior가 fold2 A에서 고른 값, results/gap_prior/report.json t_mix)
T_MIX = 2
# 직전 기록이 자리표시인 사용자의 분류기 학습 가중
PH_W = 0.5
N_REL = 10
ROUTE_QS = (0.5, 0.6, 0.7, 0.8, 0.9)
LOW = np.array(GAP_EDGES[:-1], dtype=float)
EPS = 1e-12
UG = [f"ug_{x}" for x in UGAP_COLS]
UX = [f"ux_{x}" for x in UGAP_COLS]
SETS = {"base": list(UCOLS), "raw": [*UCOLS, *UX], "handled": [*UCOLS, *UG]}


def frames(out):
    """fold별 사용자 표. gap_prior ufeat(UCOLS, gap, pos)에 간격 이력 feature, 데이터 끝까지 일수(bound), 정답 간격 일수(gapd)를 붙인다"""
    df = load_interactions()
    end = df.ts.max()
    fr = {}
    for k in FOLDS:
        f = R / f"uf{k}.pkl"
        if f.exists():
            fr[k] = pd.read_pickle(f)
            continue
        users = np.load(out / f"y{k}.npz")["users"]
        uf = pd.read_pickle(R1 / f"ufeat{k}.pkl").reset_index(drop=True)
        uf = pd.concat([uf, ugap_frame(k, users)], axis=1)
        hist, _ = leave_last_out(df, k)
        last = hist.groupby("user_id").ts.max().reindex(users).to_numpy()
        uf["bound"] = (end - last) / DAY
        uf["gapd"] = (answer_ts(df, k).reindex(users).to_numpy() - last) / DAY if k else np.nan
        uf.to_pickle(f)
        fr[k] = uf
    return fr


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_multi(tr, va, cols, w=None):
    m, es = _lgb("multiclass")
    m.fit(tr[cols], tr.gap, sample_weight=w, eval_set=[(va[cols], va.gap)], callbacks=[es])
    return lambda x: m.predict_proba(x[cols])


def quant_bins(q):
    """log(1 + 간격 일수)의 분위수 행렬로 구간 확률. 분위수 사이는 선형, 바깥은 끝 구간 기울기로 0과 1까지 늘린다"""
    lo = q[:, 0] - (q[:, 1] - q[:, 0]) * QS[0] / (QS[1] - QS[0])
    hi = q[:, -1] + (q[:, -1] - q[:, -2]) * (1 - QS[-1]) / (QS[-1] - QS[-2])
    pts = np.column_stack([lo, q, hi])
    lv = np.r_[0.0, QS, 1.0]
    edges = np.log1p(LOW[1:])
    cdf = np.stack([[np.interp(e, row, lv) for e in edges] for row in pts])
    p = np.diff(np.column_stack([np.zeros(len(q)), cdf, np.ones(len(q))]), axis=1)
    p = np.clip(p, EPS, None)
    return p / p.sum(1, keepdims=True)


def fit_quant(tr, va, cols):
    """log 간격 분위수 회귀(후보 표 "log 간격 분포 회귀"). 학습 설정은 _lgb와 같다"""
    import lightgbm as lgb

    y, yv = np.log1p(np.clip(tr.gapd, 0, None)), np.log1p(np.clip(va.gapd, 0, None))
    ms = []
    for a in QS:
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=2000, learning_rate=0.05, num_leaves=31,
                              min_child_samples=100, random_state=0, n_jobs=NJ, verbose=-1, deterministic=True, force_row_wise=True)
        m.fit(tr[cols], y, eval_set=[(va[cols], yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
        ms.append(m)
    return lambda x: quant_bins(np.sort(np.stack([m.predict(x[cols]) for m in ms], 1), 1))


def fit_cal(p, y, kind):
    """fold2 A NLL로 맞춘 보정. TS는 log 확률에 scale 하나, VS는 class별 scale과 bias, BCTS는 scale 하나와 class별 bias"""
    if kind == "none":
        return lambda q: q
    z = np.log(np.clip(p, EPS, None))
    form = {"ts": lambda th, z: z * th[0], "vs": lambda th, z: z * th[:K] + th[K:], "bcts": lambda th, z: z * th[0] + th[1:]}[kind]
    x0 = {"ts": np.ones(1), "vs": np.r_[np.ones(K), np.zeros(K)], "bcts": np.r_[np.ones(1), np.zeros(K)]}[kind]
    th = minimize(lambda t: nll(softmax(form(t, z)), y), x0, method="L-BFGS-B").x
    return lambda q: softmax(form(th, np.log(np.clip(q, EPS, None))))


def truncate(p, bound):
    """정답 간격은 데이터 끝까지 일수를 넘을 수 없으므로 아래 경계가 그보다 큰 구간을 0으로 둔다"""
    ok = LOW[None, :] <= bound[:, None]
    q = np.where(ok, p, 0.0)
    s = q.sum(1, keepdims=True)
    return np.where(s > 0, q / np.where(s > 0, s, 1), p)


def bbse_soft(pa, ya, pt):
    """soft confusion matrix로 대상 구성 추정. 행렬의 최소 특이값과 condition number를 함께 낸다"""
    pya = np.bincount(ya, minlength=K) / len(ya)
    c = np.stack([pa[ya == j].sum(0) / len(ya) for j in range(K)], 1)
    w = np.linalg.lstsq(c, pt.mean(0), rcond=None)[0]
    q = np.clip(w * pya, 0, None)
    sv = np.linalg.svd(c, compute_uv=False)
    return q / q.sum(), {"sigma_min": float(sv[-1]), "cond": float(sv[0] / sv[-1])}


def reliability(p, y):
    """구간별 reliability(예측 확률 구간마다 평균 예측과 실제 비율)와 ECE"""
    out = {}
    for j in range(K):
        b = np.minimum((p[:, j] * N_REL).astype(int), N_REL - 1)
        rows_ = [(float(p[b == i, j].mean()), float((y[b == i] == j).mean()), int((b == i).sum())) for i in range(N_REL) if (b == i).any()]
        out[j] = {"bins": rows_, "ece": float(sum(n * abs(a - o) for a, o, n in rows_) / len(y))}
    return out


def nll_at(pred, cal, uf):
    return float(nll(cal(pred(uf)), uf.gap.to_numpy()))


def choose_inputs(fr, tr, va, vb):
    """처리 없음, 처리, 처리와 학습 가중 판을 fold1, fold2 B, fold3(fold 4, 6으로 학습) 세 곳의 log loss로 비교한다"""
    tr46 = tr[tr.fold != 3]
    f1, f3 = fr[1].dropna(subset=UCOLS), fr[3].dropna(subset=UCOLS)
    res = {}
    for name, cols, wt in (("base", SETS["base"], False), ("raw", SETS["raw"], False), ("handled", SETS["handled"], False),
                           ("handled_w", SETS["handled"], True)):
        w = lambda d: np.where(d.ug_lastph == 1, PH_W, 1.0) if wt else None
        pred = fit_multi(tr, va, cols, w(tr))
        cal = fit_cal(pred(va), va.gap.to_numpy(), "ts")
        pred3 = fit_multi(tr46, va, cols, w(tr46))
        cal3 = fit_cal(pred3(va), va.gap.to_numpy(), "ts")
        res[name] = {"fold1": nll_at(pred, cal, f1), "fold2b": nll_at(pred, cal, vb), "fold3": nll_at(pred3, cal3, f3)}
        print(f"입력 {name}: log loss {res[name]}", flush=True)
    wins = lambda a, b: sum(res[a][x] < res[b][x] for x in ("fold1", "fold2b", "fold3"))
    pick = "handled" if wins("handled", "raw") >= 2 else "raw"
    use_w = pick == "handled" and wins("handled_w", "handled") >= 2
    return res, pick, use_w


def main(out):
    R.mkdir(parents=True, exist_ok=True)
    fr = frames(out)
    for k in FOLDS:
        fr[k]["fold"] = k
    tr = pd.concat([fr[k].dropna(subset=UCOLS) for k in (3, 4, 6)], ignore_index=True)
    n1, n2 = len(fr[1]), len(fr[2])
    a_users, b_users = split2(out, n2)
    va, vb = fr[2].iloc[a_users].dropna(subset=UCOLS), fr[2].iloc[b_users].dropna(subset=UCOLS)
    rep = {}

    # 1. 입력 판
    rep["inputs"], pick, use_w = choose_inputs(fr, tr, va, vb)
    rep["input_pick"], rep["input_weight"] = pick, bool(use_w)
    rep["bundle"] = "ugap" if pick == "handled" else "ugapx"
    cols = SETS[pick]
    w_tr = np.where(tr.ug_lastph == 1, PH_W, 1.0) if use_w else None
    print(f"입력 판 {pick}, 학습 가중 {use_w}, reranker 묶음 {rep['bundle']}", flush=True)

    # 2. 분류기 형태와 보정(fold2 A)
    forms = {"multi": fit_multi(tr, va, cols, w_tr), "quant": fit_quant(tr, va, cols),
             "p008": fit_multi(tr, va, SETS["base"])}
    ya = va.gap.to_numpy()
    cal_res, cals = {}, {}
    for f, pred in forms.items():
        pa = pred(va)
        for kind in ("none", "ts", "vs", "bcts"):
            cals[f, kind] = fit_cal(pa, ya, kind)
            cal_res[f"{f}_{kind}"] = {"a": float(nll(cals[f, kind](pa), ya)), "b": nll_at(pred, cals[f, kind], vb)}
    rep["classifier"] = cal_res
    form = min(("multi", "quant"), key=lambda f: min(cal_res[f"{f}_{c}"]["a"] for c in ("none", "ts", "vs", "bcts")))
    kind = min(("none", "ts", "vs", "bcts"), key=lambda c: cal_res[f"{form}_{c}"]["a"])
    pred, cal = forms[form], cals[form, kind]
    rep["chosen"] = {"form": form, "cal": kind}
    rep["prior_t"] = (np.bincount(tr.gap, minlength=K) / len(tr)).round(4).tolist()
    print(f"분류기 {json.dumps(cal_res)}", flush=True)
    print(f"고른 분류기 {form}, 보정 {kind}", flush=True)

    def post_of(uf, pred_, cal_, q_fill):
        p = np.tile(q_fill, (len(uf), 1))
        ok = uf[UCOLS].notna().all(1).to_numpy()
        p[ok] = cal_(pred_(uf[ok]))
        return p

    # 3. 구성 추정(EM은 보정 posterior 평균을 source prior로)과 진단
    actual = {k: (np.bincount(fr[k].gap, minlength=K) / len(fr[k])).round(4).tolist() for k in (1, 2)}
    rep["actual"] = actual
    pa_raw = forms[form](va)
    comp = {}
    noend = fit_multi(tr, va, [c for c in cols if c != "u_to_end"], w_tr)
    for c in ("none", "ts", "vs", "bcts"):
        cf = cals[form, c]
        qs = cf(pa_raw).mean(0)
        comp[c] = {k: em_prior(post_of(fr[k], pred, cf, qs), qs).round(4).tolist() for k in (0, 1, 2)}
    cn = fit_cal(noend(va), ya, kind)
    qn = cn(noend(va)).mean(0)
    comp["noend"] = {k: em_prior(post_of(fr[k], noend, cn, qn), qn).round(4).tolist() for k in (0, 1, 2)}
    p8 = forms["p008"]
    c8 = cals["p008", "ts"]
    comp["p008_freq"] = {k: em_prior(post_of(fr[k], p8, c8, np.array(rep["prior_t"])), np.array(rep["prior_t"])).round(4).tolist()
                         for k in (0, 1, 2)}
    pa_cal = cal(pa_raw)
    bb = {}
    for k in (0, 1):
        q, info = bbse_soft(pa_cal, ya, post_of(fr[k], pred, cal, pa_cal.mean(0)))
        bb[k] = {"q": q.round(4).tolist(), **info}
    rep["composition"], rep["bbse"] = comp, bb
    rep["reliability"] = reliability(post_of(vb, pred, cal, pa_cal.mean(0)), vb.gap.to_numpy())
    for c, v in comp.items():
        print(f"구성 추정 {c}: fold1 {v[1]} (실제 {actual[1]}), test {v[0]}", flush=True)
    print(f"BBSE soft {bb}", flush=True)

    # 4. 주 변형 M과 섞기 변형
    qs = pa_cal.mean(0)
    post = {k: post_of(fr[k], pred, cal, qs) for k in (1, 2)}
    trunc = {k: truncate(post[k], fr[k].bound.to_numpy()) for k in (1, 2)}
    q_em = {k: em_prior(trunc[k], qs) for k in (1, 2)}
    w = {k: adjust(trunc[k], qs, q_em[k]) for k in (1, 2)}
    rep["m_composition"] = {k: q_em[k].round(4).tolist() for k in (1, 2)}
    u1, l1 = rows(1)
    u2, l2 = rows(2)
    g = {k: [[np.load(out / f"fold{k}_gapf{s}_g{j}_pred.npy") for j in range(K)] for s in SEEDS] for k in (1, 2)}
    base = {1: [np.load(out / f"fold1_bpabc{s}_pred.npy") for s in SEEDS], 2: [np.load(out / f"fold2_bpabc2{s}_pred.npy") for s in SEEDS]}
    uu, ll, nn = {1: u1, 2: u2}, {1: l1, 2: l2}, {1: n1, 2: n2}
    sm = {k: [soft(uu[k], g[k][i], T_MIX, nn[k]) for i in range(len(SEEDS))] for k in (1, 2)}
    m_score = {k: [mix(uu[k], sm[k][i], w[k]) for i in range(len(SEEDS))] for k in (1, 2)}
    fixed1 = adjust(trunc[1], qs, np.array(actual[1]))
    var1 = {"M": m_score[1],
            "M_notrunc": [mix(u1, sm[1][i], adjust(post[1], qs, em_prior(post[1], qs))) for i in range(len(SEEDS))],
            "M_none": [mix(u1, sm[1][i], trunc[1]) for i in range(len(SEEDS))],
            "M_fixed": [mix(u1, sm[1][i], fixed1) for i in range(len(SEEDS))],
            "minrank": [minrank(u1, g[1][i]) for i in range(len(SEEDS))]}
    p_long = {k: w[k][:, 2:].sum(1) for k in (1, 2)}
    fw = fwls(fr, uu, ll, nn, base, m_score, p_long, a_users)
    var1["fwls"] = fw["score"][1]
    rt = route(uu, ll, nn, base, m_score, p_long, a_users)
    var1["route"] = rt["score"][1]
    rep["fwls"] = {k: v for k, v in fw.items() if k != "score"}
    rep["route"] = {k: v for k, v in rt.items() if k != "score"}
    b1 = [metrics(ranks(u1, l1, x, n1)) for x in base[1]]
    b2 = [metrics(ranks(u2, l2, x, n2)) for x in base[2]]
    rep["fold1"] = {}
    for m, sc in var1.items():
        v = [metrics(ranks(u1, l1, x, n1)) for x in sc]
        rep["fold1"][m] = {"ndcg": [float(x["ndcg"].mean()) for x in v], "vs_base": cmp(v, b1)}
        d = rep["fold1"][m]["vs_base"]
        print(f"fold1 {m}: bpabc 대비 seed {np.round(d['ndcg']['seed'], 4)} 평균 {d['ndcg']['mean']:+.4f}(양수 {d['ndcg']['pos']}), "
              f"recall@20 {d['recall']['mean']:+.4f}", flush=True)
    var2 = {"M": m_score[2], "fwls": fw["score"][2], "route": rt["score"][2]}
    rep["fold2_b"] = {m: cmp([metrics(ranks(u2, l2, x, n2)) for x in sc], b2, b_users) for m, sc in var2.items()}
    for m, d in rep["fold2_b"].items():
        print(f"fold2 B {m}: seed {np.round(d['ndcg']['seed'], 4)} 평균 {d['ndcg']['mean']:+.4f}(양수 {d['ndcg']['pos']})", flush=True)
    json.dump(rep, open(R / "report.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def minrank(u, preds):
    """구간 reranker 점수 4개의 사용자 안 순위 중 가장 좋은 순위로 정렬하는 대조군"""
    r = np.stack([pd.Series(p).groupby(u).rank(ascending=False, method="first").to_numpy() for p in preds])
    # 최소 순위가 같으면 평균 순위로 끊는다(행 순서로 끊으면 후보 표 순서가 결과를 정한다)
    return -(r.min(0) + r.mean(0) / (r.max() + 1))


def fwls(fr, uu, ll, nn, base, m_score, p_long, a_users):
    """bpabc 점수의 사용자 안 softmax p0와 주변화 확률 pm을 (1 - ω) p0 + ω pm으로 섞는다. ω = sigmoid(Z θ)이고
    Z는 [1, 긴 간격 확률, log(1 + 이력 길이), log(1 + 간격 중앙값)]이다. θ와 p0 온도는 fold2 A 정답 log likelihood로 맞춘다"""
    def zmat(k):
        f = fr[k]
        return np.column_stack([np.ones(len(f)), p_long[k], np.log1p(f.u_len.fillna(0).clip(lower=0)),
                                np.log1p(f.ug_q50.fillna(f.ug_q50.median()).clip(lower=0))])
    z = {k: zmat(k) for k in (1, 2)}
    out = {"score": {1: [], 2: []}, "t0": [], "theta": []}
    lab2 = ll[2] == 1
    in_a = np.isin(uu[2], a_users) & lab2
    for i in range(len(SEEDS)):
        best = None
        for t0 in T_GRID:
            p0 = usoftmax(uu[2], base[2][i] / t0, nn[2])
            a0, am, za = p0[in_a], m_score[2][i][in_a], z[2][uu[2][in_a]]

            def negll(th):
                om = 1 / (1 + np.exp(-za @ th))
                return -np.log(np.clip((1 - om) * a0 + om * am, EPS, None)).mean()
            res = minimize(negll, np.zeros(z[2].shape[1]), method="L-BFGS-B")
            if best is None or res.fun < best[0]:
                best = (res.fun, t0, res.x)
        _, t0, th = best
        out["t0"].append(float(t0))
        out["theta"].append(th.round(4).tolist())
        for k in (1, 2):
            p0 = usoftmax(uu[k], base[k][i] / t0, nn[k])
            om = (1 / (1 + np.exp(-z[k] @ th)))[uu[k]]
            out["score"][k].append((1 - om) * p0 + om * m_score[k][i])
    return out


def route(uu, ll, nn, base, m_score, p_long, a_users):
    """긴 간격 확률이 경계보다 큰 사용자는 주변화 확률, 나머지는 bpabc 점수로 정렬한다. 경계는 fold2 A NDCG로 고른다"""
    cands = np.quantile(p_long[2][a_users], ROUTE_QS)

    def score(k, i, c):
        r0 = pd.Series(base[k][i]).groupby(uu[k]).rank(ascending=False, method="first").to_numpy()
        rm = pd.Series(m_score[k][i]).groupby(uu[k]).rank(ascending=False, method="first").to_numpy()
        return -np.where(p_long[k][uu[k]] > c, rm, r0)
    res = {float(c): float(np.mean([metrics(ranks(uu[2], ll[2], score(2, i, c), nn[2]))["ndcg"][a_users].mean()
                                    for i in range(len(SEEDS))])) for c in cands}
    c = max(res, key=res.get)
    return {"grid": res, "c": c, "score": {k: [score(k, i, c) for i in range(len(SEEDS))] for k in (1, 2)}}


def reval(out, name):
    """name reranker의 fold1 기준 대비와 fold2 B 기준 대비 짝지은 차이. 기준은 REF1(기본 bpabc)과
    REF2(기본 bpabc2)이고, 비교 기준을 바꾼 뒤에는 둘 다 그 기준 이름(예: ugls)으로 준다"""
    ref1, ref2 = os.environ.get("REF1", "bpabc"), os.environ.get("REF2", "bpabc2")
    n1, n2 = len(np.load(out / "y1.npz")["users"]), len(np.load(out / "y2.npz")["users"])
    a_users, b_users = split2(out, n2)
    u1, l1 = rows(1)
    u2, l2 = rows(2)
    m = lambda k, u, l, n, nm: [metrics(ranks(u, l, np.load(out / f"fold{k}_{nm}{s}_pred.npy"), n)) for s in SEEDS]
    m2, r2 = m(2, u2, l2, n2, name), m(2, u2, l2, n2, ref2)
    # fold2_a는 설정 고르기용(γ 선택), fold2_b는 판정용이다
    rep = {"fold1": cmp(m(1, u1, l1, n1, name), m(1, u1, l1, n1, ref1)),
           "fold2_a": cmp(m2, r2, a_users), "fold2_b": cmp(m2, r2, b_users)}
    for k, d in rep.items():
        print(f"R {name} {k}: seed {np.round(d['ndcg']['seed'], 4)} 평균 {d['ndcg']['mean']:+.4f}(양수 {d['ndcg']['pos']}), "
              f"recall@20 {d['recall']['mean']:+.4f}", flush=True)
    json.dump(rep, open(R / f"reval_{name}.json", "w"), ensure_ascii=False, indent=1)


def seedn(out, tag, a, b):
    """seed 묶음 a와 b(이름 목록)의 사용자 안 순위 평균 예측을 fold1 전체, fold2 A, fold2 B에서 짝지어 비교한다"""
    n1, n2 = len(np.load(out / "y1.npz")["users"]), len(np.load(out / "y2.npz")["users"])
    # 새 seed의 early stopping 사용자는 fold2 A, B에서 뺀다
    es = np.concatenate([np.load(out / f"fold2_{nm}_es.npy") for nm in a + b])
    a_users, b_users = (x[~np.isin(x, es)] for x in split2(out, n2))
    print(f"fold2 A {len(a_users)}명, B {len(b_users)}명", flush=True)
    rep = {}
    for k, n, groups in ((1, n1, {"fold1": None}), (2, n2, {"fold2_a": a_users, "fold2_b": b_users})):
        u, l = rows(k)
        ma, mb = (metrics(ranks(u, l, seedrank(u, [np.load(out / f"fold{k}_{nm}_pred.npy") for nm in names]), n)) for names in (a, b))
        for key, users in groups.items():
            rep[key] = cmp([ma], [mb], users)
            d = rep[key]
            print(f"S {tag} {key}: ndcg {d['ndcg']['mean']:+.5f} se {d['ndcg']['se'][0]:.5f}, recall@20 {d['recall']['mean']:+.5f}, "
                  f"hit1 {d['hit1']['mean']:+.5f}", flush=True)
    json.dump({"a": a, "b": b, **rep}, open(R / f"seedn_{tag}.json", "w"), ensure_ascii=False, indent=1)


# test 입력은 5-core라 모든 책이 이 횟수 이상 나온다
CORE = 5


def core5(out, tag, a, b):
    """fold 입력에서 CORE회 미만이 된 책(test 입력에는 없다)을 reranker가 정답 신호로 쓰는지 보고,
    그 책 후보와 그 책이 정답인 사용자를 뺀 test 꼴 평가에서 seed 묶음 a와 b의 순위 평균을 짝지어 비교한다"""
    from src.cf import N_ITEMS

    n1, n2 = len(np.load(out / "y1.npz")["users"]), len(np.load(out / "y2.npz")["users"])
    es = np.concatenate([np.load(out / f"fold2_{nm}_es.npy") for nm in a + b])
    a_users, b_users = (x[~np.isin(x, es)] for x in split2(out, n2))
    df = load_interactions()
    rep = {"a": a, "b": b}
    for k, n, groups in ((1, n1, {"fold1": None}), (2, n2, {"fold2_a": a_users, "fold2_b": b_users})):
        u, l = rows(k)
        f = R / f"book{k}.npy"
        if not f.exists():
            np.save(f, pd.read_pickle(out / f"cand{k}.pkl")["book"].to_numpy())
        book = np.load(f)
        assert len(book) == len(u)
        hist, target = leave_last_out(df, k)
        vc = hist["book_id"].value_counts().reindex(range(N_ITEMS), fill_value=0).to_numpy()
        ipop = vc[book]
        ans = vc[target.reindex(np.load(out / f"y{k}.npz")["users"]).to_numpy()]
        preds = {nm: np.load(out / f"fold{k}_{nm}_pred.npy") for nm in a + b}
        sa = seedrank(u, [preds[nm] for nm in a])
        ra = ranks(u, l, sa, n)
        rr = pd.Series(sa).groupby(u).rank(ascending=False, method="first").to_numpy()
        # seed마다 사용자 안 z-score의 평균
        z = 0
        for nm in a:
            g = pd.Series(preds[nm].astype(np.float64)).groupby(u)
            z = z + ((preds[nm] - g.transform("mean").to_numpy()) / (g.transform("std").to_numpy() + 1e-9)) / len(a)
        low = ipop < CORE
        d = {"low_books": int(((vc > 0) & (vc < CORE)).sum()), "low_answer_users": int((ans < CORE).sum()), "users": n}
        mt = metrics(ra)
        # 정답 책 등장 수 구간별 a의 NDCG@20과 1위 적중
        for name, m in (("ans_lt5", ans < CORE), ("ans_5_7", (ans >= CORE) & (ans <= 7)), ("ans_ge8", ans >= 8)):
            d[name] = {"users": int(m.sum()), "ndcg": float(mt["ndcg"][m].mean()), "hit1": float(mt["hit1"][m].mean())}
        # 후보 등장 수 구간별 정답 비율, 평균 예측 점수, 상위 20위 비율
        for name, m in (("cand_lt5", low), ("cand_5_7", (ipop >= CORE) & (ipop <= 7))):
            t20 = m & (rr <= 20)
            d[name] = {"rows": int(m.sum()), "pos_rate": float(l[m].mean()), "mean_pred": float(z[m].mean()), "top20": float((rr[m] <= 20).mean()),
                       "top20_pos_rate": float(l[t20].mean()) if t20.any() else None}
        print(f"C {tag} fold{k}: {json.dumps(d, ensure_ascii=False)}", flush=True)
        # test 꼴 평가: CORE회 미만 책 후보를 빼고 그 책이 정답인 사용자도 뺀다
        keep = ~low
        uk, lk = u[keep], l[keep]
        ma, mb = (metrics(ranks(uk, lk, seedrank(uk, [preds[nm][keep] for nm in names]), n)) for names in (a, b))
        fa, fb = (metrics(ranks(u, l, seedrank(u, [preds[nm] for nm in names]), n)) for names in (a, b))
        ok = np.flatnonzero(ans >= CORE)
        for key, users in groups.items():
            sel = ok if users is None else np.intersect1d(users, ok)
            d[key] = {"testlike": cmp([ma], [mb], sel), "full": cmp([fa], [fb], users), "testlike_users": int(len(sel)),
                      "testlike_a_ndcg": float(ma["ndcg"][sel].mean()), "testlike_b_ndcg": float(mb["ndcg"][sel].mean())}
            t, w = d[key]["testlike"]["ndcg"], d[key]["full"]["ndcg"]
            print(f"S {tag} {key}: test 꼴 {len(sel)}명 ndcg {t['mean']:+.5f} se {t['se'][0]:.5f}, 전체 ndcg {w['mean']:+.5f} se {w['se'][0]:.5f}",
                  flush=True)
        rep[f"fold{k}"] = d
    json.dump(rep, open(R / f"core5_{tag}.json", "w"), ensure_ascii=False, indent=1)


# 이어 붙이기 경계 k 격자
K_SPLICE = (1, 2, 3, 5, 7, 10, 15)


def splice(out, tag, a, b):
    """상위 k위는 b(l100sp) 완성본, 나머지는 a(slow) 완성본 순위로 채운 이어 붙이기와 a, b 구성원 순위 평균을
    a, b 완성본과 짝지어 비교한다. k와 결합 방식은 fold2 A NDCG@20으로 고른다"""
    n1, n2 = len(np.load(out / "y1.npz")["users"]), len(np.load(out / "y2.npz")["users"])
    es = np.concatenate([np.load(out / f"fold2_{nm}_es.npy") for nm in a + b])
    a_users, b_users = (x[~np.isin(x, es)] for x in split2(out, n2))
    print(f"fold2 A {len(a_users)}명, B {len(b_users)}명", flush=True)
    sets = {1: {"fold1": None}, 2: {"fold2_a": a_users, "fold2_b": b_users}}
    m, rep = {}, {}
    for k, n in ((1, n1), (2, n2)):
        u, l = rows(k)
        pa, pb = ([np.load(out / f"fold{k}_{nm}_pred.npy") for nm in names] for names in (a, b))
        sa, sb = seedrank(u, pa), seedrank(u, pb)
        rb = pd.Series(sb).groupby(u).rank(ascending=False, method="first").to_numpy()
        var = {"slow": sa, "l100": sb, "avg": seedrank(u, pa + pb)}
        for kk in K_SPLICE:
            var[f"k{kk}"] = np.where(rb <= kk, 1e6 - rb, sa)
        for nm, sc in var.items():
            r = ranks(u, l, sc, n)
            m[(k, nm)] = {**metrics(r), "ndcg5": np.where(r <= 5, 1 / np.log2(np.minimum(r, 5) + 1), 0.0),
                          "recall5": (r <= 5).astype(float)}
    keys = ("ndcg", "ndcg5", "recall", "recall5", "hit1")
    for nm in ["l100", "avg"] + [f"k{kk}" for kk in K_SPLICE]:
        rep[nm] = {}
        for k, groups in sets.items():
            for g, users in groups.items():
                rep[nm][g] = {}
                for ref in ("slow", "l100"):
                    d = {}
                    for key in keys:
                        x = m[(k, nm)][key] - m[(k, ref)][key]
                        x = x[users] if users is not None else x
                        d[key] = (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))))
                    rep[nm][g][ref] = d
                    if nm != ref:
                        print(f"P {tag} {nm} {g} 대 {ref}: ndcg {d['ndcg'][0]:+.5f} se {d['ndcg'][1]:.5f}, ndcg5 {d['ndcg5'][0]:+.5f}, "
                              f"recall {d['recall'][0]:+.5f}, recall5 {d['recall5'][0]:+.5f}, hit1 {d['hit1'][0]:+.5f}", flush=True)
    # 결합 방식은 fold2 A NDCG@20(slow 대비 차이)으로 하나만 고른다
    cands = ["avg"] + [f"k{kk}" for kk in K_SPLICE]
    rep["pick"] = max(cands, key=lambda nm: rep[nm]["fold2_a"]["slow"]["ndcg"][0])
    p = rep[rep["pick"]]
    print(f"고른 판 {rep['pick']}: fold1 대 slow {p['fold1']['slow']['ndcg'][0]:+.5f}, 대 l100 {p['fold1']['l100']['ndcg'][0]:+.5f}, "
          f"fold2 B 대 slow {p['fold2_b']['slow']['ndcg'][0]:+.5f}, 대 l100 {p['fold2_b']['l100']['ndcg'][0]:+.5f}", flush=True)
    json.dump({"a": a, "b": b, **rep}, open(R / f"splice_{tag}.json", "w"), ensure_ascii=False, indent=1)


# 출력 블렌드 구성원. gapf와 gapw1은 fold1 정답 정보를 담아 뺀다
POOL = ("sas14", "lser", "ugap", "stem", "ser2", "sas17a", "ugls", "lall", "lgen", "lrule", "bpabc2")
BLEND_W = (0.1, 0.2, 0.3, 0.4, 0.5)
# 끝값 0.5가 골라질 때 넓히는 가중
BLEND_W_WIDE = (0.6, 0.7)
MAX_ADD = 3


def user_rank(u, s):
    """사용자 안 평균 순위의 음수(높을수록 위)"""
    return -pd.Series(s).groupby(u).rank(ascending=False, method="average").to_numpy(np.float32)


def user_z(u, s, n):
    """사용자 안 z-score"""
    s = s.astype(np.float64)
    c = np.maximum(np.bincount(u, minlength=n), 1)
    m = np.bincount(u, s, n) / c
    sd = np.sqrt(np.maximum(np.bincount(u, s * s, n) / c - m * m, EPS))
    return ((s - m[u]) / sd[u]).astype(np.float32)


def pos_rank(u, label, score, n):
    """ranks와 같은 정답 순위(동점은 행 순서). 정답보다 점수가 높거나, 같고 앞 행인 후보 수로 센다"""
    pi = np.flatnonzero(label == 1)
    ps, pidx = np.full(n, np.nan), np.full(n, -1)
    ps[u[pi]], pidx[u[pi]] = score[pi], pi
    t, ti = ps[u], pidx[u]
    ahead = (score > t) | ((score == t) & (np.arange(len(u)) < ti))
    out = np.full(n, np.inf)
    out[u[pi]] = np.bincount(u[ahead], minlength=n)[u[pi]] + 1
    return out


def blend_select(out):
    """구성원 예측을 사용자 안 순위(rank)나 z-score(z)로 바꿔 가중 평균한다. 기준 P20_BASE(기본 sas14)에서
    시작해 fold2 A seed 평균 NDCG@20을 가장 올리는 (구성원, 가중)을 이득이 없을 때까지 MAX_ADD번 더하고,
    같은 seed의 기준과 fold2 B, fold1에서 짝짓는다. P20_BASE_AVG=1이면 기준을 seed 셋 평균으로 고정하고,
    P20_REF를 주면 기준 seed 평균과 그 구성원 seed 평균을 견준다"""
    base = os.environ.get("P20_BASE", "sas14")
    pool = os.environ.get("P20_POOL", ",".join(POOL)).split(",")
    n1, n2 = len(np.load(out / "y1.npz")["users"]), len(np.load(out / "y2.npz")["users"])
    a_users, b_users = split2(out, n2)
    uu, ll, nn = {}, {}, {1: n1, 2: n2}
    for k in (1, 2):
        uu[k], ll[k] = rows(k)
    ma = np.isin(uu[2], a_users)
    ua, la = uu[2][ma], ll[2][ma]
    tf = {"rank": lambda k, s: user_rank(uu[k], s), "z": lambda k, s: user_z(uu[k], s, nn[k])}
    x, t0 = {}, time.time()
    for name in pool:
        for s in SEEDS:
            for k in (1, 2):
                p = np.load(out / f"fold{k}_{name}{s}_pred.npy")
                for kind, f in tf.items():
                    x[kind, k, name, s] = f(k, p)
        print(f"{name} 변환 끝 {time.time() - t0:.0f}초", flush=True)
    raw = {(k, s): np.load(out / f"fold{k}_{base}{s}_pred.npy") for k in (1, 2) for s in SEEDS}
    # pos_rank가 ranks와 같은 순위를 내는지
    assert np.array_equal(pos_rank(uu[1], ll[1], raw[1, ""], n1), ranks(uu[1], ll[1], raw[1, ""], n1))
    base_avg = os.environ.get("P20_BASE_AVG") == "1"
    if base_avg:
        # 기준을 seed 셋 평균으로 고정하고 구성원만 seed별로 둔다(제출 구성과 같은 꼴)
        for kind in tf:
            for k in (1, 2):
                avg = sum(x[kind, k, base, s] for s in SEEDS) / len(SEEDS)
                for s in SEEDS:
                    x[kind, k, base, s] = avg

    def score(kind, k, s, members, rows_=None):
        return sum(w * (x[kind, k, m, s] if rows_ is None else x[kind, k, m, s][rows_]) for m, w in members)

    def a_ndcg(kind, members):
        return float(np.mean([metrics(pos_rank(ua, la, score(kind, 2, s, members, ma), n2))["ndcg"][a_users].mean()
                              for s in SEEDS]))

    def add(members, m, w):
        return [(a, b * (1 - w)) for a, b in members] + [(m, w)]

    rep = {"pool": pool, "a_users": len(a_users), "b_users": len(b_users)}
    base1 = [metrics(pos_rank(uu[1], ll[1], raw[1, s], n1)) for s in SEEDS]
    base2 = [metrics(pos_rank(uu[2], ll[2], raw[2, s], n2)) for s in SEEDS]
    bases = {kind: (base1, base2) for kind in tf}
    for kind in tf:
        if base_avg:
            bases[kind] = ([metrics(pos_rank(uu[1], ll[1], x[kind, 1, base, s], n1)) for s in SEEDS],
                           [metrics(pos_rank(uu[2], ll[2], x[kind, 2, base, s], n2)) for s in SEEDS])
        base1, base2 = bases[kind]
        members = [(base, 1.0)]
        best = a_ndcg(kind, members)
        steps = [{"members": members, "a": best}]
        print(f"{kind}: {base} 단독 fold2 A {best:.5f}", flush=True)
        for _ in range(MAX_ADD):
            rest = [m for m in pool if m not in dict(members)]
            if not rest:
                break
            res ={(m, w): a_ndcg(kind, add(members, m, w)) for m in rest for w in BLEND_W}
            if max(res, key=res.get)[1] == BLEND_W[-1]:
                res |= {(m, w): a_ndcg(kind, add(members, m, w)) for m in rest for w in BLEND_W_WIDE}
            (m, w), v = max(res.items(), key=lambda q: q[1])
            print(f"{kind}: 후보 최고 {m} 가중 {w} fold2 A {v:.5f}(지금 {best:.5f})", flush=True)
            if v <= best:
                break
            members, best = add(members, m, w), v
            steps.append({"members": members, "a": best})
        r = {"steps": steps, "members": members, "a": best, "a_gain": best - steps[0]["a"]}
        v1 = [metrics(pos_rank(uu[1], ll[1], score(kind, 1, s, members), n1)) for s in SEEDS]
        v2 = [metrics(pos_rank(uu[2], ll[2], score(kind, 2, s, members), n2)) for s in SEEDS]
        r["fold1_ndcg"] = [float(v["ndcg"].mean()) for v in v1]
        r["fold1"], r["fold2_b"] = cmp(v1, base1), cmp(v2, base2, b_users)
        rep[kind] = r
        print(f"{kind}: 구성 {[(a, round(b, 3)) for a, b in members]}, fold1 {np.round(r['fold1_ndcg'], 4)}", flush=True)
        for key in ("fold1", "fold2_b"):
            d = r[key]
            print(f"R {kind} {key}: seed {np.round(d['ndcg']['seed'], 5)} 평균 {d['ndcg']['mean']:+.5f}(양수 {d['ndcg']['pos']}), "
                  f"recall@20 {d['recall']['mean']:+.5f}", flush=True)
    # 고른 구성원의 균등 평균, 기준 seed 3개 평균(분산 감소만으로 얻는 몫)
    for kind in tf:
        base1, base2 = bases[kind]
        eq = [(m, 1 / len(rep[kind]["members"])) for m, _ in rep[kind]["members"]]
        sa = {k: sum(x[kind, k, base, s] for s in SEEDS) / len(SEEDS) for k in (1, 2)}
        for name, f in (("equal", lambda k, s: score(kind, k, s, eq)), (f"{base}_seedavg", lambda k, s: sa[k])):
            v1 = [metrics(pos_rank(uu[1], ll[1], f(1, s), n1)) for s in SEEDS]
            v2 = [metrics(pos_rank(uu[2], ll[2], f(2, s), n2)) for s in SEEDS]
            rep[kind][name] = {"fold1": cmp(v1, base1), "fold2_b": cmp(v2, base2, b_users)}
            for key in ("fold1", "fold2_b"):
                d = rep[kind][name][key]
                print(f"R {kind} {name} {key}: seed {np.round(d['ndcg']['seed'], 5)} 평균 {d['ndcg']['mean']:+.5f}"
                      f"(양수 {d['ndcg']['pos']}), recall@20 {d['recall']['mean']:+.5f}", flush=True)
    ref = os.environ.get("P20_REF")
    if ref:
        # 기준 seed 평균과 ref seed 평균의 짝지은 차이(로컬 기준 교체 판단)
        for kind in tf:
            ba = {k: sum(x[kind, k, base, s] for s in SEEDS) / len(SEEDS) for k in (1, 2)}
            ra = {k: sum(tf[kind](k, np.load(out / f"fold{k}_{ref}{s}_pred.npy")) for s in SEEDS) / len(SEEDS) for k in (1, 2)}
            v = {k: [metrics(pos_rank(uu[k], ll[k], ba[k], nn[k]))] * len(SEEDS) for k in (1, 2)}
            w = {k: [metrics(pos_rank(uu[k], ll[k], ra[k], nn[k]))] * len(SEEDS) for k in (1, 2)}
            rep[kind]["ref_seedavg"] = {"ref": ref, "fold1": cmp(v[1], w[1]), "fold2_b": cmp(v[2], w[2], b_users)}
            for key in ("fold1", "fold2_b"):
                d = rep[kind]["ref_seedavg"][key]
                print(f"R {kind} {base}_seedavg vs {ref}_seedavg {key}: {d['ndcg']['mean']:+.5f}, recall@20 {d['recall']['mean']:+.5f}",
                      flush=True)
    rep["main"] = max(tf, key=lambda q: rep[q]["a"])
    print(f"주 변형 {rep['main']}, 전체 {time.time() - t0:.0f}초", flush=True)
    json.dump(rep, open(R / os.environ.get("P20_OUT", "blend_sel.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "reval":
        R.mkdir(parents=True, exist_ok=True)
        reval(Path(sys.argv[1]), sys.argv[3])
    elif len(sys.argv) > 2 and sys.argv[2] == "seedn":
        R.mkdir(parents=True, exist_ok=True)
        seedn(Path(sys.argv[1]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","))
    elif len(sys.argv) > 2 and sys.argv[2] == "core5":
        R.mkdir(parents=True, exist_ok=True)
        core5(Path(sys.argv[1]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","))
    elif len(sys.argv) > 2 and sys.argv[2] == "splice":
        R.mkdir(parents=True, exist_ok=True)
        splice(Path(sys.argv[1]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","))
    elif len(sys.argv) > 2 and sys.argv[2] == "blend":
        R.mkdir(parents=True, exist_ok=True)
        blend_select(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
