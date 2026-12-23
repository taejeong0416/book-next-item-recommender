"""블렌드 구성원의 제출 학습: 구성원 하나를 같은 절차로
학습 fold 1, 2, 4 후보에서 seed 0 best iteration만큼 학습하고 cand0 test 예측을 저장한다.

서버 CPU: python -u -m submissions.member_rerank <구성원>
SEED=1처럼 주면 그 GBDT seed로 학습하고 파일 이름에 _s1을 붙인다(seed 평균, 순위 평균은 submissions/member_avg.py).
sas14는 앞서 저장한 모델 파일(cache/e148_lgb.txt)로 예측만 하고, 그 상위 20개가 그 모델의 제출 CSV와 같은지 본다.
결과: cache/member_<구성원>_lgb.txt(sas14 제외), cache/member_<구성원>_test.npy(cand0 행 순서),
cache/member_cand0_ub.npz(cand0의 u, book).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rerank import GROUPS, PARAMS, R
from src.data import load_user_ids

# 표본 실행은 CACHE와 CAND로 결과 폴더와 후보 표 폴더를 바꾼다
CACHE = Path(os.environ.get("CACHE", Path(__file__).parent / "cache"))
G123 = ["model", "item", "user", "pair", "prev", "trans", "cmp", "eall", "bpa", "bpb", "bpc"]  # 기본 묶음
# 구성원별 묶음(로컬 fit과 같은 순서), seed 0 best iteration, 설정, 스레드 수(로컬 fit과 같게)
MEMBERS = {
    "sas14": (G123 + ["lser", "sas14"], 3096, "slow", 24),
    "ugap": (G123 + ["ugapx"], 4261, "slow", 24),
    "ugls": (G123 + ["ugapx", "lser"], 2481, "slow", 24),
    "sas17a": (G123 + ["lser", "sas17", "sas17a"], 2528, "slow", 24),
    "bin14": (G123 + ["lser", "sas14"], 6560, "binary", 12),
    "ser2": (G123 + ["lser2"], 2581, "slow", 24),
    # nest14 묶음 + efull. 반복 수는 nestef 로컬 fit이 없어 nest14 앞 판의 seed 0, 1, 2 best iteration을 빌린다
    "nestef": (G123 + ["lser", "sas14", "nest", "efull"], (2677, 2703, 2351), "slow", 24),
    # nestef + cfull. 반복 수는 nest만 빠진 판의 seed 0, 1, 2 best iteration을 빌린다
    "nestefc": (G123 + ["lser", "sas14", "nest", "efull", "cfull"], (4188, 3261, 3311), "slow", 24),
    # nestefc + lead, ptail, anext. 반복 수는 nest만 빠진 alp14 seed 0-5 best iteration을 빌린다
    "nestalp": (G123 + ["lser", "sas14", "nest", "efull", "cfull", "lead", "ptail", "anext"], (3856, 1867, 4141, 3011, 3211, 2000), "slow", 24),
    # nestalp + mhit, coc. 반복 수는 seed 0-2가 nest만 빠진 mhc14 best iteration, seed 3-5는 nestalp와 같은 alp14 값이다
    "nestmh": (G123 + ["lser", "sas14", "nest", "efull", "cfull", "lead", "ptail", "anext", "mhit", "coc"],
               (3100, 4134, 1450, 3011, 3211, 2000), "slow", 24),
    # nestalp + cefull. 반복 수는 seed 0-2가 nest만 빠진 cef14 best iteration, seed 3-5는 nestalp와 같은 alp14 값이다
    "nestcef": (G123 + ["lser", "sas14", "nest", "efull", "cfull", "lead", "ptail", "anext", "cefull"],
                (3883, 2580, 3411, 3011, 3211, 2000), "slow", 24),
    # nestalp를 reg_lambda 100(s_l100)으로. 반복 수는 seed 0-2가 nest만 빠진 alp14l100 best iteration, seed 3-5는 그 평균이다
    "nestl100": (G123 + ["lser", "sas14", "nest", "efull", "cfull", "lead", "ptail", "anext"],
                 (2606, 4395, 3812, 3604, 3604, 3604), "s_l100", 24),
    # nestl100 + serpath. 반복 수는 seed 0-2가 nest만 빠진 alp14l100sp best iteration, seed 3-11은 그 평균이다
    "nestl100sp": (G123 + ["lser", "sas14", "nest", "efull", "cfull", "lead", "ptail", "anext", "serpath"],
                   (3368, 2815, 3512) + (3232,) * 9, "s_l100", 24),
}
# 제출 학습 fold. TRAIN=1234처럼 주면 그 fold로 학습하고 파일 이름에 _t1234를 붙인다
TRAIN = tuple(int(c) for c in os.environ.get("TRAIN", "124"))
# 제출에 처음 들어가는 묶음(학습 fold와 test의 평균, 결측 비율을 낸다)
DRIFT_GROUPS = ("ugapx", "sas17", "sas17a", "lser2", "efull", "cfull", "lead", "ptail", "anext", "mhit", "coc", "cefull", "serpath")
# test 평균이 학습 fold 평균 범위(최솟값 x 0.8, 최댓값 x 1.2) 밖이면 학습 전에 멈추는 열
DRIFT_CHECK = ("efall", "eflast", "frp3", "fiknn", "fe036", "ld_score", "pt_score", "pt_cnt", "an_rank",
               "mh_rp3_n", "mh_iknn_n", "mh_tr_n", "co_max", "con_max", "u_auth_uniq", "cefall", "ceflast",
               "sp_ratio", "ent_ratio", "ue_min_rate")
PREV = Path(__file__).parent / "submitted" / "e148_rerank.csv"


def top20(u, book, s, n):
    """사용자마다 점수 상위 20권(submissions/e148_rerank.py와 같은 정렬)"""
    te = pd.DataFrame({"u": u, "book": book, "s": s}).sort_values(["u", "s"], ascending=[True, False])
    top = te.groupby("u").head(20)
    assert (top.groupby("u").size() == 20).all() and top.u.nunique() == n
    return top.book.to_numpy().reshape(n, 20)


def main(name):
    import lightgbm as lgb

    groups, n_iter, param, n_jobs = MEMBERS[name]
    seed = int(os.environ.get("SEED", "0"))
    tag = name + ("" if TRAIN == (1, 2, 4) else "_t" + "".join(map(str, TRAIN))) + (f"_s{seed}" if seed else "")
    n_iter = n_iter[seed] if isinstance(n_iter, tuple) else n_iter
    n_iter = int(os.environ.get("NITER", n_iter))  # 표본 실행에서 경로만 지날 때 줄인다
    out = Path(os.environ.get("CAND", R / "rerank3"))
    feats = [f for g in groups for f in GROUPS[g]]
    te = pd.read_pickle(out / "cand0.pkl")
    missing = [f for f in feats if f not in te]
    assert not missing, missing
    # 후보 표는 쓰지 않는 열까지 500개 넘게 담고 있어 읽은 직후 쓰는 열만 남긴다(값과 행 순서는 그대로)
    te = te[list(dict.fromkeys(["u", "book", *feats]))]
    users = load_user_ids()
    assert (np.load(out / "y0.npz")["users"] == users).all()
    u, book = te.u.to_numpy(), te.book.to_numpy()
    CACHE.mkdir(exist_ok=True)
    if not (CACHE / "member_cand0_ub.npz").exists():
        np.savez(CACHE / "member_cand0_ub.npz", u=u, book=book)
    ub = np.load(CACHE / "member_cand0_ub.npz")
    assert (ub["u"] == u).all() and (ub["book"] == book).all()  # 블렌드가 이 행 순서로 예측을 읽는다
    if name == "sas14":
        booster = lgb.Booster(model_file=str(CACHE / "e148_lgb.txt"))
        s = booster.predict(te[feats])
        recs = top20(u, book, s, len(users))
        old = pd.read_csv(PREV).iloc[:, 1:].to_numpy()
        print(f"sas14: 저장한 모델 예측의 상위 20개가 앞선 제출과 같은 행 {(old == recs).all(1).mean():.4f}", flush=True)
    else:
        drift_cols = [f for g in DRIFT_GROUPS if g in groups for f in GROUPS[g]]
        parts, drift = [], {}
        for k in TRAIN:
            p = pd.read_pickle(out / f"cand{k}.pkl")[list(dict.fromkeys(["u", "label", *feats]))]
            drift[k] = (p[drift_cols].mean(), p[drift_cols].isna().mean())
            p = p[p.groupby("u").label.transform("max") == 1]
            parts.append(p[list(dict.fromkeys(["u", "label", *feats]))].assign(u=p.u + k * 1_000_000))
            del p
        tr = pd.concat(parts, ignore_index=True)
        del parts
        assert (np.diff(tr.u.to_numpy()) >= 0).all()
        for f in drift_cols:
            print(f"{name} {f} 평균(결측 비율): " + ", ".join(f"fold{k} {drift[k][0][f]:.4f}({drift[k][1][f]:.3f})" for k in TRAIN)
                  + f", test {te[f].mean():.4f}({te[f].isna().mean():.3f})", flush=True)
            if f in DRIFT_CHECK:
                m = [drift[k][0][f] for k in TRAIN]
                assert min(m) * 0.8 <= te[f].mean() <= max(m) * 1.2, f"{f} test 평균이 학습 fold 범위 밖"
        model = lgb.LGBMRanker(n_estimators=n_iter, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, force_row_wise=True,
                               **PARAMS[param])
        print(f"{tag}: 학습 시작 {time.strftime('%H:%M')}, {len(tr):,}행, 반복 {n_iter}", flush=True)
        model.fit(tr[feats], tr.label, group=tr.groupby("u").size().to_numpy())
        del tr
        model.booster_.save_model(str(CACHE / f"member_{tag}_lgb.txt"))
        print(f"{tag}: 학습 끝 {time.strftime('%H:%M')}, lightgbm {lgb.__version__}", flush=True)
        s = model.predict(te[feats])
    np.save(CACHE / f"member_{tag}_test.npy", s)
    print(f"{tag}: test 예측 저장 {len(s):,}행", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
