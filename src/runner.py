"""fold별 병렬 실행과 기준 대비 요약. 서버에서는 동시 프로세스를 4개 이하로 둔다."""
import os
from multiprocessing import Pool

import pandas as pd

from .metrics import paired


def env_folds():
    """FOLDS 환경변수(예: 4, 123)로 고른 fold. 기본은 1, 2, 3."""
    return tuple(map(int, os.environ.get("FOLDS", "123")))


def run_folds(fn, folds=(1, 2, 3), procs=3):
    """fn(k) -> {"per": {이름: 사용자별 NDCG}, "seg": DataFrame, ...}를 fold마다 실행한다."""
    if procs <= 1:
        return [fn(k) for k in folds]
    with Pool(min(procs, len(folds))) as pool:
        return pool.map(fn, folds)


def summarize(results, base):
    names = list(results[0]["per"])
    print(f"\n짝지은 차이(변형 - {base})")
    for name in names:
        if name == base:
            continue
        d = paired([r["per"][name] for r in results], [r["per"][base] for r in results])
        folds = ", ".join(f"{m:+.4f}({s:.4f})" for m, s in zip(d["fold"], d["fold_se"]))
        print(f"  {name}: fold {folds}, 합산 {d['mean']:+.4f} se {d['se']:.4f}")
    seg = pd.concat([r["seg"] for r in results]).groupby(["변형", "구간", "값"], observed=True).agg(
        비율=("비율", "mean"), 차이=("차이", "mean"), 최소=("차이", "min"), 최대=("차이", "max"), se=("차이 se", "mean"))
    inp = seg[~seg.index.get_level_values("구간").str.startswith("진단")]
    print("\n입력 구간 중 사용자 5% 이상에서 3개 fold 모두 내려간 곳 / 모두 오른 곳")
    for name in names:
        if name == base:
            continue
        s = inp.xs(name, level="변형")
        s = s[s["비율"] >= 0.05]
        down = [f"{a}={b}({r.차이:+.4f})" for (a, b), r in s.iterrows() if r.최대 < 0]
        up = [f"{a}={b}({r.차이:+.4f})" for (a, b), r in s.iterrows() if r.최소 > 0]
        print(f"  {name}: 내려감 {down or '없음'} / 오름 {len(up)}곳")
    print("\n구간별 차이(3개 fold 평균, 최소, 최대)")
    print(seg.round(4).to_string())
    return seg

