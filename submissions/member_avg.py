"""구성원 test 예측(submissions/member_rerank.py)을 사용자 안 순위로 바꿔 같은 가중으로 평균하고 상위 20권으로 CSV를 쓴다
(GBDT seed 평균, experiments/rerank.py seedavg와 같은 순위 평균).

서버 CPU: python -u -m submissions.member_avg nestef nestef_s1 nestef_s2   (결과 pending/nestef_avg.csv)
TAG=nestalp6처럼 주면 결과 이름을 pending/<TAG>_avg.csv로 바꾼다(seed 6개).
TOPK=5 TOP=a,b처럼 주면 TOP 구성원 순위 평균의 상위 5권을 위에 두고 나머지는 인자 구성원 순위 평균으로 채운다.
NN=plr,plr_s1처럼 주면 인자 구성원과 NN 구성원(experiments/plrnn.py sub)을 사용자 안 z-score 평균으로 0.5씩 섞는다.
SERPOST=next,10처럼 주면 순위 평균에 같은 시리즈 1위 올리기 후처리(experiments/series_diag.py series_post, 전체 이력)를 붙인다.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.gap_prior2 import user_rank, user_z
from experiments.rerank import R
from src.data import load_user_ids
from src.submission import write_submission
from submissions.member_rerank import CACHE, top20

SUBMITTED = Path(__file__).parent / "submitted"
PREV = ("splice15_avg.csv", "nestalp6_avg.csv", "nestl100sp6_avg.csv", "nestalp6t1234_avg.csv", "nestl1006t1234_avg.csv", "nestalp_avg.csv",
        "e148_rerank.csv")  # 비교할 앞선 제출


def main(names):
    out = Path(__file__).parent / "pending" / f"{os.environ.get('TAG', names[0])}_avg.csv"
    users = load_user_ids()
    n = len(users)
    assert (np.load(R / "rerank3" / "y0.npz")["users"] == users).all()
    ub = np.load(CACHE / "member_cand0_ub.npz")
    u, book = ub["u"], ub["book"]
    s = np.zeros(len(u), np.float64)
    for m in names:
        p = np.load(CACHE / f"member_{m}_test.npy")
        assert len(p) == len(u), (m, len(p))
        s += user_rank(u, p) / len(names)
    if os.environ.get("NN"):
        def z(ms):
            ps = [np.load(CACHE / f"member_{m}_test.npy") for m in ms]
            assert all(len(p) == len(u) for p in ps)
            return sum(user_z(u, p, n) for p in ps) / len(ps)

        nn = os.environ["NN"].split(",")
        a, b = z(names), z(nn)
        ra, rb = top20(u, book, a, n), top20(u, book, b, n)
        print(f"신경망과 GBDT의 1위 일치 {(ra[:, 0] == rb[:, 0]).mean():.3f}, 상위 20개 겹침 "
              f"{np.mean([len(set(x) & set(y)) / 20 for x, y in zip(ra, rb)]):.3f}", flush=True)
        s = 0.5 * a + 0.5 * b
        names = [f"{'+'.join(names)} 0.5, 신경망 {'+'.join(nn)} 0.5"]
    if os.environ.get("TOPK"):
        # 이어 붙이기: TOP 구성원 순위 평균의 상위 TOPK권을 위에 두고 나머지는 인자 구성원 순위 평균으로 채운다
        kk, top = int(os.environ["TOPK"]), os.environ["TOP"].split(",")
        st = np.zeros(len(u), np.float64)
        for m in top:
            p = np.load(CACHE / f"member_{m}_test.npy")
            assert len(p) == len(u), (m, len(p))
            st += user_rank(u, p) / len(top)
        ra, rt = top20(u, book, s, n), top20(u, book, st, n)
        print(f"순위 구간 겹침(TOP 대 인자 구성원): 1-{kk}위 {np.mean([len(set(x[:kk]) & set(y[:kk])) / kk for x, y in zip(rt, ra)]):.3f}, "
              f"{kk + 1}-20위 {np.mean([len(set(x[kk:]) & set(y[kk:])) / (20 - kk) for x, y in zip(rt, ra)]):.3f}, "
              f"상위 {kk}권 집합이 같은 사용자 {np.mean([set(x[:kk]) == set(y[:kk]) for x, y in zip(rt, ra)]):.3f}", flush=True)
        r = pd.Series(st).groupby(u).rank(ascending=False, method="first").to_numpy()
        s = np.where(r <= kk, 1e6 - r, s)
        names = [f"상위 {kk}위 {'+'.join(top)}, 나머지 {'+'.join(names)}"]
    if os.environ.get("SERPOST"):
        from experiments.series_diag import path_next, seen_series, series_of_books, series_post
        from src.data import load_interactions

        rule, mm = os.environ["SERPOST"].split(",")
        key, vol, _ = series_of_books()
        df = load_interactions()
        vmax, last = seen_series(df, pd.Series(np.arange(n), index=users), key, vol)
        r = pd.Series(s).groupby(u).rank(ascending=False, method="first").to_numpy()
        sel = series_post(u, book, r, vmax, last, path_next(df, key), key, vol, rule, int(mm))
        s[sel] = s.max() + 1
        names = [f"{'+'.join(names)}, 후처리 {rule} M{mm}(바뀐 사용자 {len(sel)}명)"]
    recs = top20(u, book, s, n)
    out.parent.mkdir(exist_ok=True)
    write_submission(users, recs, out)
    print(f"{out} 형식 검사 통과, 사용자 {n}명, 구성원 {'+'.join(names)}", flush=True)
    for prev in PREV:
        old = pd.read_csv(SUBMITTED / prev).iloc[:, 1:].to_numpy()
        print(f"{prev}와 1위 일치 {(old[:, 0] == recs[:, 0]).mean():.3f}, 상위 20개 겹침 "
              f"{np.mean([len(set(a) & set(b)) / 20 for a, b in zip(old, recs)]):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
