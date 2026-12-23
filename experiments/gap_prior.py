"""정답 간격 prior 보정.

rerank.fit을 GAPF=1로 돌린 간격 구간 reranker의 구간별 점수를 사용자 안 softmax 확률로 바꾸고, 사용자 feature로 간격 구간을 맞히는
분류기의 구간 확률로 섞는다. 대상 사용자(보고 fold1, 제출 test)의 구간 구성은 라벨 없이 EM으로 추정해 분류기 출력을 다시 가중한다
(Saerens et al., Neural Computation 2002). 분류기 형태, 분류기 온도, 구간 softmax 온도 T는 fold2의 early stopping 표본 밖 사용자 반쪽(A)에서
고르고, 나머지 반쪽(B)은 짝지은 차이 판정에만 쓴다.
서버: python -u -m experiments.gap_prior results/rerank3   (결과는 results/gap_prior/report.json)
GAPF, GAPW, BASE, BASE2는 rerank.fit 실행 이름(기본 gapf, gapw1, bpabc, bpabc2)이다. NJ는 LightGBM 스레드 수(기본 24)다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiments.rerank import GROUPS, TEST_GAP, gap_bin
from src.metrics import paired

R = Path("results/gap_prior")
SEEDS = ("", "_s1", "_s2")
K = len(TEST_GAP)
UCOLS = GROUPS["user"]
NJ = int(os.environ.get("NJ", "24"))
# 이력 길이 구간 1-7권, 8-87권, 88권 이상
LEN_EDGES = [0, 8, 88, np.inf]
T_GRID = [0.25, 0.5, 1, 2, 4]


def ufeat(out, k):
    """fold k 사용자 feature, 정답 간격 구간, 정답이 후보 안인지. 후보 행의 u와 label도 rows{k}.npz로 남긴다"""
    f = R / f"ufeat{k}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    c = pd.read_pickle(out / f"cand{k}.pkl")[["u", "label", *UCOLS]]
    np.savez(R / f"rows{k}.npz", u=c.u.to_numpy(), label=c.label.to_numpy())
    users = np.load(out / f"y{k}.npz")["users"]
    g = c.groupby("u")
    uf = g[UCOLS].first().assign(pos=g.label.max())
    uf = uf.reindex(range(len(users)))
    uf["gap"] = gap_bin(k, users) if k else -1
    uf.to_pickle(f)
    return uf


def rows(k):
    z = np.load(R / f"rows{k}.npz")
    return z["u"], z["label"]


def _lgb(objective, n_class=None):
    import lightgbm as lgb

    # 학습 설정은 rerank PARAMS의 base(learning rate 0.05, min_child 100)와 slow(leaves 31)
    kw = dict(objective=objective, n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=100,
              random_state=0, n_jobs=NJ, verbose=-1, deterministic=True, force_row_wise=True)
    return lgb.LGBMClassifier(**kw), lgb.early_stopping(100, verbose=False)


def clf_multi(tr, va, cols):
    m, es = _lgb("multiclass")
    m.fit(tr[cols], tr.gap, eval_set=[(va[cols], va.gap)], callbacks=[es])
    return lambda x: m.predict_proba(x[cols])


def clf_ordinal(tr, va, cols):
    """순서형 분류(Frank and Hall, ECML 2001). "간격 구간 > b" binary를 경계마다 학습해 확률을 조합한다"""
    ms = []
    for b in range(K - 1):
        m, es = _lgb("binary")
        m.fit(tr[cols], tr.gap > b, eval_set=[(va[cols], va.gap > b)], callbacks=[es])
        ms.append(m)

    def predict(x):
        q = np.stack([m.predict_proba(x[cols])[:, 1] for m in ms], 1)
        p = np.concatenate([1 - q[:, :1], q[:, :-1] * (1 - q[:, 1:]), q[:, -1:]], 1)
        return p / p.sum(1, keepdims=True)
    return predict


def temper(p, t):
    a = np.power(np.clip(p, 1e-12, None), 1 / t)
    return a / a.sum(1, keepdims=True)


def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()


def calibrate(p, y):
    """분류기 온도. 0.5-3에서 log loss 최소를 고르고, 끝값이면 0.1-10으로 넓힌다"""
    grid = np.arange(0.5, 3.0001, 0.05)
    t = min(grid, key=lambda x: nll(temper(p, x), y))
    if t in (grid[0], grid[-1]):
        grid = np.exp(np.linspace(np.log(0.1), np.log(10), 93))
        t = min(grid, key=lambda x: nll(temper(p, x), y))
    return float(t)


def em_prior(post, prior_t, iters=1000, tol=1e-8):
    """Saerens 2002 식 9. 라벨 없는 대상 사용자의 분류기 출력으로 대상 구성을 추정한다"""
    q = prior_t.copy()
    for _ in range(iters):
        q_new = adjust(post, prior_t, q).mean(0)
        if np.abs(q_new - q).max() < tol:
            return q_new
        q = q_new
    return q


def adjust(post, prior_t, q):
    """Saerens 2002 식 4. 학습 구성 prior_t로 맞춘 posterior를 대상 구성 q로 다시 가중한다"""
    a = post * (q / prior_t)
    return a / a.sum(1, keepdims=True)


def cm_prior(post_a, y_a, post):
    """confusion matrix 추정(Saerens 2002 식 5). 판정 행렬은 fold2 A에서 센다"""
    d_a = post_a.argmax(1)
    cm = np.stack([np.bincount(d_a[y_a == j], minlength=K) / max((y_a == j).sum(), 1) for j in range(K)], 1)
    q = np.linalg.lstsq(cm, np.bincount(post.argmax(1), minlength=K) / len(post), rcond=None)[0]
    q = np.clip(q, 0, None)
    return q / q.sum()


def lr_test(post, prior_t, q):
    """구성이 바뀌었는지의 likelihood 비 검정(Saerens 2002 3절). 자유도 K - 1"""
    stat = 2 * np.log((post * (q / prior_t)).sum(1)).sum()
    return {"stat": float(stat), "p": float(stats.chi2.sf(stat, K - 1))}


def priors(post, prior_t, uf, post_a, y_a, fixed):
    """대상 사용자의 구간 확률. 보정 없음, EM, confusion matrix, 고정 구성, 이력 길이 구간별 EM"""
    q_em = em_prior(post, prior_t)
    out = {"none": (post, prior_t), "em": (adjust(post, prior_t, q_em), q_em)}
    q_cm = cm_prior(post_a, y_a, post)
    out["cm"] = (adjust(post, prior_t, q_cm), q_cm)
    if fixed is not None:
        out["fixed"] = (adjust(post, prior_t, fixed), fixed)
    w = np.zeros_like(post)
    lb = pd.cut(uf.u_len.to_numpy(), LEN_EDGES, labels=False, right=False)
    for b in range(len(LEN_EDGES) - 1):
        m = lb == b
        w[m] = adjust(post[m], prior_t, em_prior(post[m], prior_t))
    out["lenem"] = (w, w.mean(0))
    return out


def usoftmax(u, s, n):
    m = pd.Series(s).groupby(u).transform("max").to_numpy()
    e = np.exp(s - m)
    return e / np.bincount(u, weights=e, minlength=n)[u]


def soft(u, preds, t, n):
    """구간별 점수를 온도 t의 사용자 안 softmax 확률로 바꾼다"""
    return [usoftmax(u, p / t, n) for p in preds]


def mix(u, sm, w):
    """구간별 사용자 안 확률 sm을 구간 확률 w로 섞는다"""
    return sum(w[u, j] * sm[j] for j in range(K))


def ranks(u, label, score, n):
    """사용자별 정답 순위(후보 밖은 inf). 동점은 rerank.ndcg_from_scores처럼 행 순서로 끊는다"""
    r = pd.Series(score).groupby(u).rank(ascending=False, method="first").to_numpy()
    out = np.full(n, np.inf)
    m = label == 1
    out[u[m]] = r[m]
    return out


def metrics(r):
    return {"ndcg": np.where(r <= 20, 1 / np.log2(np.minimum(r, 20) + 1), 0.0), "recall": (r <= 20).astype(float),
            "hit1": (r == 1).astype(float)}


def seedrank(u, scores):
    """seed 예측의 사용자 안 순위 평균(rerank.seedavg와 같은 방식)"""
    return -sum(pd.Series(s).groupby(u).rank(ascending=False, method="average").to_numpy() for s in scores) / len(scores)


def cmp(a, b, users=None):
    """같은 seed끼리 짝지은 지표별 차이. users를 주면 그 사용자만 본다"""
    res = {}
    for key in ("ndcg", "recall", "hit1"):
        d = [paired([x[key][users] if users is not None else x[key]], [y[key][users] if users is not None else y[key]])
             for x, y in zip(a, b)]
        res[key] = {"seed": [float(x["mean"]) for x in d], "se": [float(x["se"]) for x in d],
                    "mean": float(np.mean([x["mean"] for x in d])), "pos": int(sum(x["mean"] > 0 for x in d))}
    return res


def split2(out, n2):
    """fold2에서 seed 셋의 early stopping 표본 어디에도 없는 사용자를 반씩 A(고르기), B(판정)로 나눈다"""
    es = set(np.concatenate([np.load(out / f"fold2_{os.environ.get('GAPF', 'gapf')}{s}_es.npy") for s in SEEDS]).tolist())
    rest = np.array([x for x in range(n2) if x not in es])
    rng = np.random.default_rng(0)
    rng.shuffle(rest)
    h = len(rest) // 2
    return np.sort(rest[:h]), np.sort(rest[h:])


def filter_shift(ufs):
    """후보 필터 전후 간격 구성(학습 fold 3, 4, 6)"""
    out = {}
    for k, uf in ufs.items():
        a = uf.gap.value_counts(normalize=True).reindex(range(K), fill_value=0).to_numpy()
        p = uf[uf.pos == 1].gap.value_counts(normalize=True).reindex(range(K), fill_value=0).to_numpy()
        out[k] = {"all": a.round(4).tolist(), "in_pool": p.round(4).tolist()}
    return out


def split_errors(r, gap):
    """간격 구간별 후보 밖, 후보 안 21위 이하, 20위 안 몫과 NDCG@20"""
    out = {}
    for j in range(K):
        x = r[gap == j]
        out[j] = {"share": float((gap == j).mean()), "out_pool": float(np.isinf(x).mean()),
                  "rank21_plus": float(((x > 20) & ~np.isinf(x)).mean()), "top20": float((x <= 20).mean()),
                  "ndcg": float(metrics(x)["ndcg"].mean())}
    return out


def reweight(per, gap, q):
    """사용자별 점수를 구간 구성 q로 다시 가중한 평균"""
    share = np.bincount(gap, minlength=K) / len(gap)
    return float((per * (q / share)[gap]).mean())


def bin_test(d, gap):
    """구간별 사용자 차이의 상호작용 검정(일원 분산분석)과 Holm 보정"""
    groups = [d[gap == j] for j in range(K)]
    p = [float(stats.ttest_1samp(x, 0).pvalue) for x in groups]
    order = np.argsort(p)
    holm, run = [0.0] * K, 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (K - i) * p[j]))
        holm[j] = run
    return {"mean": [float(x.mean()) for x in groups], "p": p, "holm": holm,
            "anova_p": float(stats.f_oneway(*groups).pvalue)}


def overlap(ra, rb, long_p):
    """정답 겹침 행렬과 oracle, 긴 간격 확률 4분위별 "A만 20위 안" 비율"""
    a, b = ra <= 20, rb <= 20
    q = pd.qcut(long_p, 4, labels=False, duplicates="drop")
    only_a = [float((a & ~b)[q == j].mean()) for j in range(4)]
    return {"both": float((a & b).mean()), "only_a": float((a & ~b).mean()), "only_b": float((~a & b).mean()),
            "neither": float((~a & ~b).mean()), "oracle": float(np.maximum(metrics(ra)["ndcg"], metrics(rb)["ndcg"]).mean()),
            "only_a_by_quartile": only_a, "top_bottom_ratio": only_a[-1] / max(only_a[0], 1e-12)}


def main(out):
    R.mkdir(parents=True, exist_ok=True)
    gname, wname = os.environ.get("GAPF", "gapf"), os.environ.get("GAPW", "gapw1")
    bname, b2name = os.environ.get("BASE", "bpabc"), os.environ.get("BASE2", "bpabc2")
    ufs = {k: ufeat(out, k) for k in (0, 1, 2, 3, 4, 6)}
    rep = {"filter_shift": filter_shift({k: ufs[k] for k in (3, 4, 6)})}
    tr = pd.concat([ufs[k].dropna(subset=UCOLS) for k in (3, 4, 6)], ignore_index=True)
    prior_t = np.bincount(tr.gap, minlength=K) / len(tr)
    n1, n2 = len(ufs[1]), len(ufs[2])
    a_users, b_users = split2(out, n2)
    uf2 = ufs[2]
    va = uf2.iloc[a_users].dropna(subset=UCOLS)

    # 분류기 형태와 입력은 fold2 A log loss(온도 보정 뒤)로 고른다
    cands = {}
    for form, fn in (("multi", clf_multi), ("ordinal", clf_ordinal)):
        for drop in (False, True):
            cols = [c for c in UCOLS if not (drop and c == "u_to_end")]
            pred = fn(tr, va, cols)
            t = calibrate(pred(va), va.gap.to_numpy())
            key = f"{form}{'_noend' if drop else ''}"
            cands[key] = (pred, t, nll(temper(pred(va), t), va.gap.to_numpy()))
            print(f"분류기 {key}: fold2 A log loss {cands[key][2]:.4f}, 온도 {t:.2f}", flush=True)
    best = min(cands, key=lambda x: cands[x][2])
    pred, t_clf, _ = cands[best]
    rep["classifier"] = {k: {"nll": v[2], "temp": v[1]} for k, v in cands.items()} | {"chosen": best}

    def post_of(uf):
        p = np.full((len(uf), K), np.nan)
        ok = uf[UCOLS].notna().all(1).to_numpy()
        p[ok] = temper(pred(uf[ok]), t_clf)
        p[~ok] = prior_t
        return p

    post = {k: post_of(ufs[k]) for k in (0, 1, 2)}
    pa, ya = post[2][a_users], uf2.gap.to_numpy()[a_users]
    actual1 = np.bincount(ufs[1].gap, minlength=K) / n1
    pri = {1: priors(post[1], prior_t, ufs[1], pa, ya, actual1), 0: priors(post[0], prior_t, ufs[0], pa, ya, TEST_GAP),
           2: priors(post[2], prior_t, uf2, pa, ya, None)}
    rep["prior_t"] = prior_t.round(4).tolist()
    rep["fold1_actual"] = actual1.round(4).tolist()
    rep["fold2_actual"] = (np.bincount(uf2.gap, minlength=K) / n2).round(4).tolist()
    rep["priors"] = {f: {m: v[1].round(4).tolist() for m, v in pri[f].items()} for f in pri}
    rep["lr_test"] = {f: lr_test(post[f], prior_t, pri[f]["em"][1]) for f in (0, 1, 2)}
    print(f"학습 구성 {rep['prior_t']}, fold1 실제 {rep['fold1_actual']}", flush=True)
    for f in (1, 0):
        print(f"fold{f} 추정 구성 " + ", ".join(f"{m} {v}" for m, v in rep["priors"][f].items()), flush=True)
    print(f"likelihood 비 검정 {rep['lr_test']}", flush=True)

    u1, l1 = rows(1)
    u2, l2 = rows(2)
    g1 = [[np.load(out / f"fold1_{gname}{s}_g{j}_pred.npy") for j in range(K)] for s in SEEDS]
    g2 = [[np.load(out / f"fold2_{gname}{s}_g{j}_pred.npy") for j in range(K)] for s in SEEDS]

    # 구간 softmax 온도 T는 fold2 A에서 EM 보정 구간 확률로 섞은 NDCG@20 seed 평균으로 고르고, 끝값이면 두 배씩 넓힌다
    def score_t(t):
        return np.mean([metrics(ranks(u2, l2, mix(u2, soft(u2, g2[i], t, n2), pri[2]["em"][0]), n2))["ndcg"][a_users].mean()
                        for i in range(len(SEEDS))])
    grid = list(T_GRID)
    res_t = {t: score_t(t) for t in grid}
    while max(res_t, key=res_t.get) in (min(res_t), max(res_t)) and len(res_t) < len(T_GRID) + 6:
        t_new = min(res_t) / 2 if max(res_t, key=res_t.get) == min(res_t) else max(res_t) * 2
        res_t[t_new] = score_t(t_new)
    t_mix = max(res_t, key=res_t.get)
    rep["t_grid"] = {str(k): float(v) for k, v in sorted(res_t.items())}
    rep["t_mix"] = t_mix
    print(f"구간 softmax 온도 {rep['t_grid']}, 고른 값 {t_mix}", flush=True)

    # fold1 변형별 지표. 기준은 같은 seed의 bpabc
    base1 = [metrics(ranks(u1, l1, np.load(out / f"fold1_{bname}{s}_pred.npy"), n1)) for s in SEEDS]
    var = {"oracle": [metrics(ranks(u1, l1, np.load(out / f"fold1_{gname}{s}_pred.npy"), n1)) for s in SEEDS]}
    sm1 = [soft(u1, g1[i], t_mix, n1) for i in range(len(SEEDS))]
    scores1 = {}
    for m in pri[1]:
        scores1[m] = [mix(u1, sm1[i], pri[1][m][0]) for i in range(len(SEEDS))]
        var[m] = [metrics(ranks(u1, l1, x, n1)) for x in scores1[m]]
    var["gapw1"] = [metrics(ranks(u1, l1, np.load(out / f"fold1_{wname}{s}_pred.npy"), n1)) for s in SEEDS]
    rep["fold1"] = {m: {"ndcg": [float(x["ndcg"].mean()) for x in v], "recall": [float(x["recall"].mean()) for x in v],
                        "hit1": [float(x["hit1"].mean()) for x in v], "vs_base": cmp(v, base1)} for m, v in var.items()}
    rep["fold1_base"] = {k: [float(x[k].mean()) for x in base1] for k in ("ndcg", "recall", "hit1")}
    base_avg = metrics(ranks(u1, l1, seedrank(u1, [np.load(out / f"fold1_{bname}{s}_pred.npy") for s in SEEDS]), n1))
    em_avg = metrics(ranks(u1, l1, seedrank(u1, scores1["em"]), n1))
    rep["fold1_seedavg"] = {"base": float(base_avg["ndcg"].mean()), "em": float(em_avg["ndcg"].mean()),
                            "diff": {k: float(v) for k, v in paired([em_avg["ndcg"]], [base_avg["ndcg"]]).items() if k in ("mean", "se")}}
    for m, v in rep["fold1"].items():
        d = v["vs_base"]["ndcg"]
        print(f"fold1 {m}: NDCG@20 {np.round(v['ndcg'], 4)}, bpabc 대비 seed {np.round(d['seed'], 4)} 평균 {d['mean']:+.4f}, "
              f"recall@20 {v['vs_base']['recall']['mean']:+.4f}, Hit@1 {v['vs_base']['hit1']['mean']:+.4f}", flush=True)

    # fold2 B 짝지은 차이. 기준은 같은 설정으로 다시 학습한 bpabc
    base2 = [metrics(ranks(u2, l2, np.load(out / f"fold2_{b2name}{s}_pred.npy"), n2)) for s in SEEDS]
    em2 = [metrics(ranks(u2, l2, mix(u2, soft(u2, g2[i], t_mix, n2), pri[2]["em"][0]), n2)) for i in range(len(SEEDS))]
    w2 = [metrics(ranks(u2, l2, np.load(out / f"fold2_{wname}{s}_pred.npy"), n2)) for s in SEEDS]
    rep["fold2_b"] = {"em": cmp(em2, base2, b_users), "gapw1": cmp(w2, base2, b_users)}
    re1 = [metrics(ranks(u1, l1, np.load(out / f"fold1_{b2name}{s}_pred.npy"), n1)) for s in SEEDS]
    rep["base_rerun_fold1"] = [float(x["ndcg"].mean()) for x in re1]
    print(f"fold2 B: em {rep['fold2_b']['em']['ndcg']}, gapw1 {rep['fold2_b']['gapw1']['ndcg']}", flush=True)
    print(f"bpabc 다시 학습 fold1 {np.round(rep['base_rerun_fold1'], 4)}", flush=True)

    # 진단
    gap1 = ufs[1].gap.to_numpy()
    r_base0 = ranks(u1, l1, np.load(out / f"fold1_{bname}_pred.npy"), n1)
    rep["split_errors"] = split_errors(r_base0, gap1)
    q_test = pri[0]["em"][1]
    rep["reweight_test"] = {"base": reweight(base_avg["ndcg"], gap1, q_test), "em": reweight(em_avg["ndcg"], gap1, q_test),
                            "q_test_em": q_test.round(4).tolist()}
    rep["bin_test"] = bin_test(em_avg["ndcg"] - base_avg["ndcg"], gap1)
    long_p = pri[1]["em"][0][:, 2:].sum(1)
    rep["overlap"] = overlap(ranks(u1, l1, scores1["em"][0], n1), r_base0, long_p)
    print(f"오류 분리 {rep['split_errors']}", flush=True)
    print(f"test 구성 가중 {rep['reweight_test']}", flush=True)
    print(f"구간별 차이 {rep['bin_test']}", flush=True)
    print(f"겹침 {rep['overlap']}", flush=True)
    print(f"필터 전후 구성 {rep['filter_shift']}", flush=True)
    json.dump(rep, open(R / "report.json", "w"), ensure_ascii=False, indent=1,
              default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
