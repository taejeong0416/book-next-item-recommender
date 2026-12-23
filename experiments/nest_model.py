"""시리즈 둥지를 먼저 고르고 둥지 안에서 권을 고르는 계층 예측.

책을 둥지(A2와 같은 시리즈 키, 빈 키와 키 없는 책은 혼자 둥지)로 접고, 사용자마다 처음 나온 둥지만 남긴 시퀀스로
fold5_best 구조 SASRec을 학습 CE 마스킹으로 학습한다. 다음 둥지는 늘 새 둥지라 마스킹이 정답을 덮지 않고, 예측은 이력 둥지를
지운 P(둥지)다. 책 점수는 P(둥지) × P(책 | 둥지)이고 둥지 안은 규칙이다(r1 최소 권, r2 앞 두 권 2:1). 학습 없는 대조는
사용자 마지막 입력 뒤 52주 둥지 인기(experiments/cand_sources.py Window)다.
서버 GPU: CUDA_VISIBLE_DEVICES=N python -u -m experiments.nest_model train <out> <fold> <attr 0|1>
서버 CPU: python -u -m experiments.nest_model books <out> <fold>
서버 CPU: python -u -m experiments.nest_model select <out>
서버 CPU: python -u -m experiments.nest_model pick <out>   (첫 저자 판 고르기)
EPOCHS=n을 주면 학습 epoch 상한을 n으로 둔다(표본 실행). SEED=n이면 seed n으로 학습하고 파일 이름 끝에 _s{n}을 붙이며
(seed 0은 붙이지 않는다), books도 그 seed 출력을 읽는다. NOPOP=1이면 books가 둥지 인기 판을 만들지 않는다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.blend import softmax
from src.cf import N_ITEMS
from src.data import load_interactions
from src.metrics import evaluate
from src.split import leave_last_out

TOPN = 300  # 저장하는 둥지 수
TOP = 100  # 저장하는 책 수(experiments/first_check.py 입력)
WEEKS = 52
MODELS = ("a0_r1", "a0_r2", "a1_r1", "a1_r2")
POPS = ("pop_r1", "pop_r2")


def nest_table():
    """book_id 순서의 둥지 번호와 권 번호. 시리즈 키 번호 뒤에 혼자 둥지를 붙인다"""
    from experiments.sasrec_tune import attr_table
    key, vol = attr_table(keys_only=True)
    ok = [k if k is not None and k.rsplit("|", 1)[0] != "" else None for k in key]
    code = pd.factorize(pd.Series(ok, dtype=object))[0]
    nest = code.copy()
    alone = np.flatnonzero(code < 0)
    nest[alone] = code.max() + 1 + np.arange(len(alone))
    print(f"  둥지 {nest.max() + 1}개(시리즈 {code.max() + 1}, 혼자 {len(alone)})", flush=True)
    return nest.astype(np.int64), np.asarray(vol, dtype=float)


def nest_author(nest):
    """둥지 번호 순서의 대표 첫 저자 번호(둥지 안 최빈값, 0은 없음)"""
    from experiments.sasrec_tune import attr_table
    d = pd.DataFrame({"n": nest, "a": attr_table()[:, 2]})
    top = d[d.a > 0].groupby("n").a.agg(lambda x: x.value_counts().index[0])
    out = np.zeros(int(nest.max()) + 1, np.int64)
    out[top.index.to_numpy()] = top.to_numpy()
    return out


def nest_hist(hist, nest):
    """사용자마다 처음 나온 둥지만 입력 순서대로 남긴 기록"""
    h = pd.DataFrame({"user_id": hist.user_id.to_numpy(), "book_id": nest[hist.book_id.to_numpy()]})
    return h.drop_duplicates(["user_id", "book_id"], keep="first")


def seed_sfx():
    seed = int(os.environ.get("SEED", "0"))
    return seed, f"_s{seed}" if seed else ""


def fold(k):
    """k가 0이면 전체 interactions와 제출 사용자 순서, 정답은 None"""
    if k == 0:
        from src.data import load_user_ids
        return load_interactions(), load_user_ids(), None
    hist, target = leave_last_out(load_interactions(), k)
    return hist, target.index.to_numpy(), target.to_numpy()


def seen_nests(hist, users, nest):
    u, n = hist.user_id.to_numpy(), nest[hist.book_id.to_numpy()]
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    by = dict(zip(u[start], np.split(n, start[1:])))
    return [np.unique(by[x]) for x in users]


def train(out, k, attr):
    from experiments.sasrec_tune import CONFIGS, model_args
    from src.sasrec import fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    seed, sfx = seed_sfx()
    if (out / f"nest{k}_a{attr}{sfx}.npz").exists():
        print(f"  nest{k}_a{attr}{sfx}.npz가 있어 건너뛴다", flush=True)
        return
    hist, users, y = fold(k)
    nest, _ = nest_table()
    nh = nest_hist(hist, nest)
    print(f"  첫 등장 둥지 기록 {len(nh)}(입력 {len(hist)})", flush=True)
    kw = model_args(CONFIGS["fold5_best"])
    if attr:
        kw.update(attr_table=nest_author(nest)[:, None], attr_mode="inout")
    if os.environ.get("EPOCHS"):
        kw["max_epochs"] = int(os.environ["EPOCHS"])
    seed_everything(seed)
    (nests, logit), val = fit_predict(nh, users, k=TOPN, scores=True, n_items=int(nest.max()) + 1,
                                      log=lambda m: print(" ", m, flush=True), **kw)
    np.savez_compressed(out / f"nest{k}_a{attr}{sfx}.npz", users=users, nests=nests, scores=logit)
    if y is None:
        print(f"  best val {val:.4f}", flush=True)
        return
    hit = (nests[:, :50] == nest[y][:, None]).any(1).mean()
    print(f"  best val {val:.4f}, fold{k} 정답 둥지 hit@50 {hit:.4f}", flush=True)


def nest_order(nest, vol, pop):
    """둥지마다 첫째, 둘째 책. 권 번호 오름차순(없으면 뒤), 같으면 fold 입력 기록 수 내림차순이고 없으면 -1"""
    n = int(nest.max()) + 1
    order = np.lexsort((-pop, np.where(np.isnan(vol), np.inf, vol), nest))
    ns = nest[order]
    start = np.r_[0, np.flatnonzero(ns[1:] != ns[:-1]) + 1]
    cnt = np.diff(np.r_[start, len(order)])
    b1, b2 = np.full(n, -1), np.full(n, -1)
    b1[ns[start]] = order[start]
    two = cnt >= 2
    b2[ns[start[two]]] = order[start[two] + 1]
    return b1, b2


def to_books(nests, p, b1, b2, rule):
    """둥지 상위 목록과 P(둥지)를 책 top-TOP과 점수로. 이력 둥지는 이미 빠져 있어 책도 읽지 않은 책이다"""
    ok = nests >= 0
    first = np.where(ok, b1[nests], -1)
    if rule == "r1":
        bk, sc = first, np.where(ok, p, 0)
    else:
        sec = np.where(ok, b2[nests], -1)
        two = sec >= 0
        bk = np.concatenate([first, sec], 1)
        sc = np.concatenate([np.where(ok, np.where(two, p * 2 / 3, p), 0), np.where(two, p / 3, 0)], 1)
    o = np.argsort(-sc, axis=1, kind="stable")[:, :TOP]
    bk, sc = np.take_along_axis(bk, o, 1), np.take_along_axis(sc, o, 1)
    return np.where(sc > 0, bk, -1), sc


def pop_nests(hist, users, nest, seen):
    """사용자 마지막 입력 뒤 52주 둥지 인기(권 기록 합) 상위 TOPN 둥지와 이력 밖 둥지 안 비율"""
    from experiments.cand_sources import Window
    win = Window(hist)
    last = hist.groupby("user_id").ts.max().reindex(users).to_numpy()
    n = int(nest.max()) + 1
    nests, sc = np.full((len(users), TOPN), -1), np.zeros((len(users), TOPN))
    for i in range(len(users)):
        v = np.bincount(nest, win.after(last[i], WEEKS), minlength=n)
        v[seen[i]] = 0
        m = min(TOPN, int((v > 0).sum()))
        if m == 0:
            continue
        idx = np.argpartition(-v, m - 1)[:m]
        idx = idx[np.argsort(-v[idx], kind="stable")]
        nests[i, :m], sc[i, :m] = idx, v[idx] / v.sum()
    return nests, sc


def books(out, k):
    hist, users, y = fold(k)
    nest, vol = nest_table()
    b1, b2 = nest_order(nest, vol, np.bincount(hist.book_id.to_numpy(), minlength=N_ITEMS))
    seen = seen_nests(hist, users, nest)
    _, sfx = seed_sfx()
    if y is not None:
        grp = np.array([not np.isin(a, s).any() for a, s in zip(nest[y], seen)])
        if not sfx:  # seed마다 함께 돌 때 같은 파일을 동시에 쓰지 않게 seed 0만 쓴다
            np.save(out / f"group{k}.npy", grp)
            np.save(out / f"y{k}.npy", y)
        print(f"fold{k}: 정답이 이력 밖 둥지인 사용자 {grp.mean():.4f}", flush=True)
    src = {}
    for a in (0, 1):
        f = out / f"nest{k}_a{a}{sfx}.npz"
        if not f.exists():  # 고른 첫 저자 판만 fold 1-4, 6에서 학습한다
            continue
        z = np.load(f)
        assert (z["users"] == users).all()
        src[f"a{a}"] = (z["nests"], softmax(z["scores"]))
    if os.environ.get("NOPOP") != "1":
        src["pop"] = pop_nests(hist, users, nest, seen)
    for name, (ns, p) in src.items():
        for rule in ("r1", "r2"):
            bk, sc = to_books(ns, p, b1, b2, rule)
            if y is None:  # 제출 fold0은 정답이 없다
                np.savez_compressed(out / f"top{k}_{name}_{rule}{sfx}.npz", users=users, books=bk, scores=sc)
                print(f"  {name}_{rule}{sfx}: 책 점수가 있는 칸 비율 {(bk >= 0).mean():.4f}", flush=True)
                continue
            np.savez_compressed(out / f"top{k}_{name}_{rule}{sfx}.npz", users=users, books=bk, scores=sc, y=y)
            hit = (bk[:, :50] == y[:, None]).any(1)
            print(f"  {name}_{rule}{sfx}: ndcg20 {evaluate(bk[:, :20], y)['ndcg20']:.4f}, recall@50 {hit.mean():.4f}, "
                  f"이력 밖 둥지 정답 {hit[grp].mean():.4f}, 이력 안 {hit[~grp].mean():.4f}", flush=True)


def select(out):
    res = {}
    for k in (5, 7):
        y, grp = np.load(out / f"y{k}.npy"), np.load(out / f"group{k}.npy")
        res[k] = {}
        for name in MODELS + POPS:
            bk = np.load(out / f"top{k}_{name}.npz")["books"]
            hit = (bk[:, :50] == y[:, None]).any(1)
            res[k][name] = dict(recall50=float(hit.mean()), out=float(hit[grp].mean()),
                                ndcg20=float(evaluate(bk[:, :20], y)["ndcg20"]))
    best = max(MODELS, key=lambda n: res[5][n]["recall50"])
    pop = max(POPS, key=lambda n: res[5][n]["recall50"])
    rank7 = sorted(MODELS, key=lambda n: -res[7][n]["recall50"])
    print(f"fold5 고른 판 {best}(recall@50 {res[5][best]['recall50']:.4f}), 둥지 인기 {pop}"
          f"({res[5][pop]['recall50']:.4f}). fold7 순위 {rank7}", flush=True)
    if res[5][best]["recall50"] < res[5][pop]["recall50"] or res[5][best]["out"] < 0.05:
        print("  예상 밖: 둥지 모델이 둥지 인기보다 낮거나 이력 밖 둥지 정답 recall@50이 0.05 미만이다", flush=True)
    other = best.replace("a0", "a2").replace("a1", "a0").replace("a2", "a1")
    json.dump(dict(model=best, other=other, pop=pop, rank7=rank7, res=res), open(out / "select.json", "w"), indent=1)


def pick(out):
    """첫 저자 끈 판과 켠 판(r1)을 fold5 seed 0-2 평균 NDCG@20으로 고르고 fold7 순위를 기록한다.
    fold7 순위가 달라도 fold5로 고른 판을 쓴다"""
    res = {}
    for k in (5, 7):
        y = np.load(out / f"y{k}.npy")
        res[k] = {a: float(np.mean([evaluate(np.load(out / f"top{k}_a{a}_r1{s}.npz")["books"][:, :20], y)["ndcg20"]
                                    for s in ("", "_s1", "_s2")])) for a in (0, 1)}
        print(f"fold{k} seed 0-2 평균 ndcg20: 끈 판 {res[k][0]:.4f}, 켠 판 {res[k][1]:.4f}", flush=True)
    attr = max((0, 1), key=lambda a: res[5][a])
    same = attr == max((0, 1), key=lambda a: res[7][a])
    print(f"고른 판 a{attr}_r1, fold7 순위 {'같음' if same else '다름(fold5로 고른 판을 쓴다)'}", flush=True)
    json.dump(dict(attr=attr, fold7_same=same, res=res), open(out / "pick.json", "w"), indent=1)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "train":
        train(out, int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "books":
        books(out, int(sys.argv[3]))
    elif cmd == "pick":
        pick(out)
    else:
        select(out)
