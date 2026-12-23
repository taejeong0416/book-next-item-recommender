"""SASRec full CE의 최대 길이(100, 200)와 dropout(0.2, 0.5), 학습 샘플 구성(sliding window, prefix) 비교.
나머지는 작은 SASRec 설정이다.

이산 결정이라 3개 fold로 잰다. 기대가 낮은 학습 샘플 변형은 FOLDS=1로 fold1부터 거른다.
SEED=n을 주면 seed n으로 학습해 파일 이름 끝에 _s{n}을 붙인다(seed 0은 붙이지 않는다).
FOLDS에 0을 넣으면 전체 interactions로 학습해 제출 사용자 순서(load_user_ids)의 top0 파일을 만든다.
fold별 top-100 후보와 logit을 저장해 blend 실험에 쓴다.
GPU 서버: [FOLDS=1] CUDA_VISIBLE_DEVICES=N python -u -m experiments.sasrec_tune train results/sasrec_tune [설정 ...]
로컬:     python -m experiments.sasrec_tune report <sasrec_tune 폴더>
서버 CPU: python -m experiments.sasrec_tune cmp results/sasrec_tune <fold> <설정> <기준 설정>
cmp는 두 설정의 seed 0-2 평균 NDCG@20을 비교해 설정이 기준보다 높으면 0, 아니면 1로 끝난다(fold7 순위 확인).
서버 CPU: python -u -m experiments.sasrec_tune blend results/sasrec_tune <설정> results/blend results/ease
blend는 세 모델 blend(2-hop transition 0.25, SASRec 0.25, EASE 0.5)의 SASRec 자리를 그 설정으로 바꿔 기준과 비교한다.
GPU 서버: FOLDS=k SEED=s CUDA_VISIBLE_DEVICES=N python -u -m experiments.sasrec_tune full results/sasrec_tune results/rerank3
서버 CPU: python -u -m experiments.sasrec_tune trend results/sasrec_tune fold5_best p14_a2   (fold 1-7 공통 사용자 점수와 튐)
full은 p14_a2를 다시 학습해 후보 표 cand{k}.pkl의 후보마다 catalog 전체 log-softmax를 a2full{k}{_s}.npz로 쓴다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from src.data import load_books, load_interactions, load_user_ids
from src.metrics import evaluate, ndcg_per_user, paired
from src.split import leave_last_out

DAY = 86400
# 이력 안 간격 구간 경계(experiments/sasrec_gap.py EDGES, experiments/first_check.py SEGS와 같다)
HIST_GAP_EDGES = np.array([0, DAY, 30 * DAY, 365 * DAY])

CONFIGS = {
    "len100_drop02": dict(max_len=100, dropout=0.2),  # 작은 SASRec 기준 설정
    "len200_drop02": dict(max_len=200, dropout=0.2),
    "len100_drop05": dict(max_len=100, dropout=0.5),
    "len200_drop05": dict(max_len=200, dropout=0.5),
    "len200_drop02_window": dict(max_len=200, dropout=0.2, sample="window"),
    "len200_drop02_prefix": dict(max_len=200, dropout=0.2, sample="prefix"),
    # fold5 단계별 튜닝 결과(results/sasrec_fold5/best.json)
    "fold5_best": dict(d=256, blocks=3, heads=4, ffn=1, bs=128, lr=5e-4, dropout=0.2, wd=0.0, ls=0.0, max_len=200,
                       mask_seen=True, sample="window"),
}
# fold5_best에 책 attribute(A1 입력, A2 입력과 출력, A3 DIF-SR)나 이력 안 간격(G1)을 더한 판
for _n, _o in (("p14_a1", dict(attr="in")), ("p14_a2", dict(attr="inout")), ("p14_a3", dict(attr="dif")),
               ("p14_g1", dict(hist_gap=True))):
    CONFIGS[_n] = {**CONFIGS["fold5_best"], **_o}
# A2 위 주 변형(P17_CFG에 A2 위 변경을 JSON으로 준다)과 logit 나누기용 A2 재학습 판
CONFIGS["p17_main"] = {**CONFIGS["p14_a2"], **json.loads(os.environ.get("P17_CFG") or "{}")}
CONFIGS["p17_a2s"] = dict(CONFIGS["p14_a2"])
# A2에 시간 감쇠 전이 기억(g4, 사용자 무리 교차 제외)이나 그래프 평활(g1)을 더한 판. τ(일)는 TG_TAU, 본 판의 방식은 TG_MODE로 준다
CONFIGS["p101_g4"] = {**CONFIGS["p14_a2"], "tg": "g4"}
CONFIGS["p101_g1"] = {**CONFIGS["p14_a2"], "tg": "g1"}
CONFIGS["p101_tg"] = {**CONFIGS["p14_a2"], "tg": os.environ.get("TG_MODE", "g4")}
# A2 학습 target을 행 안 다음 K개 기록 중 무작위 하나로 둔 DenseAA 판. 본 판의 K는 DAA_K로 준다
CONFIGS["p102_d3"] = {**CONFIGS["p14_a2"], "daa_k": 3}
CONFIGS["p102_d10"] = {**CONFIGS["p14_a2"], "daa_k": 10}
CONFIGS["p102_daa"] = {**CONFIGS["p14_a2"], "daa_k": int(os.environ.get("DAA_K", "3"))}
# 전이 기억의 사용자 무리 수(g4)
TG_GROUPS = 5
# 출간 연도 구간 경계. 근거 없이 정한 값
YEAR_EDGES = (2000, 2010, 2015)


ATTR_NAMES = ["ser", "vol", "auth", "pub"]


def attr_table(ser_fill=None, extra=(), keys_only=False):
    """책별 attribute 번호 표(src.features.book_attr_table). LLM 속성이 있으면 regex 키가 빈 책을 LLM 키로 채운다
    (표기 합치기는 하지 않는다). experiments/llm_attr.py `series_keys`는 regex 키 결측이 NaN으로 바뀌어 빈 키를 채우지 못하므로
    여기서는 regex 키를 목록으로 만들어 None인 책만 LLM 키로 채운다.
    ser_fill이 stem이면 남은 빈 키를 제목 줄기 키(src.features.stem_key)로 채우고, extra의 year(출간 연도 구간)와
    genre(LLM 장르 목록의 첫 값)를 열로 더한다"""
    import pandas as pd

    from src.features import book_attr_table, parse_series, stem_key
    bk = load_books()
    f = Path("results/llm_attr/attrs.pkl")
    ps = [parse_series(t) for t in bk.title]
    key = [x[0] if x else None for x in ps]
    vol = [x[1] if x else np.nan for x in ps]
    attrs = pd.read_pickle(f).attr.reindex(range(len(bk))).tolist() if f.exists() else [None] * len(bk)
    if not f.exists():
        print("  LLM 속성이 없어 regex 시리즈 키만 쓴다", flush=True)
    else:
        from experiments.llm_attr import _key, _num
        for b, a in enumerate(attrs):
            if key[b] is None and isinstance(a, dict) and a.get("series"):
                key[b] = _key(a["series"]) + ("|i" if a.get("kind") == "issue" else "|v")
                vol[b] = _num(a.get("vol"))
    if ser_fill == "stem":
        key = [k if k is not None else stem_key(t) for k, t in zip(key, bk.title)]
    print(f"  시리즈 키 있는 책 {sum(k is not None for k in key) / len(key):.3f}(regex {sum(x is not None for x in ps) / len(ps):.3f})", flush=True)
    if keys_only:
        # 둥지 표(experiments/nest_model.py)가 A2와 같은 키를 쓴다
        return key, vol
    cols = []
    for e in extra:
        if e == "year":
            y = pd.to_datetime(bk.publication_date, errors="coerce").dt.year.to_numpy()
            cols.append(np.where(np.isnan(y), None, np.digitize(np.nan_to_num(y), YEAR_EDGES).astype(object)))
        elif e == "genre":
            g = []
            for a in attrs:
                v = a.get("genre") if isinstance(a, dict) else None
                g.append(v[0] if isinstance(v, list) and v else (v if isinstance(v, str) else None))
            cols.append(np.array(g, dtype=object))
        else:
            raise ValueError(e)
        vals = [v for v in cols[-1] if v is not None]
        print(f"  {e} 있는 책 {len(vals) / len(bk):.3f}, 값 {len(set(vals))}종", flush=True)
    return book_attr_table(bk, np.array(key, dtype=object), np.array(vol, dtype=float), extra=cols)


def text_table():
    """qwen06b 책 텍스트 embedding(results/text_emb/qwen06b.npy, book_id 순서)"""
    return np.load("results/text_emb/qwen06b.npy")


def text_init(d):
    """qwen06b를 PCA로 d차원에 줄이고 원소 표준편차를 SASRec embedding 초기화와 같은 0.02로 맞춘다"""
    x = text_table().astype(np.float32)
    x -= x.mean(0)
    u, sv, _ = np.linalg.svd(x, full_matrices=False)
    z = u[:, :d] * sv[:d]
    return z / z.std() * 0.02


def model_args(cfg):
    """설정의 attribute, 간격 스위치를 fit_predict 인자로 바꾼다"""
    kw = dict(cfg)
    mode = kw.pop("attr", None)
    drop, extra, fill = kw.pop("attr_drop", None), kw.pop("attr_extra", []), kw.pop("ser_fill", None)
    if mode:
        tab = attr_table(fill, extra)
        names = ATTR_NAMES + list(extra)
        # attr_drop은 attribute 이름 하나나 목록(통과한 빼기 변형을 합칠 때)
        for n in ([drop] if isinstance(drop, str) else drop or []):
            tab = np.delete(tab, names.index(n), axis=1)
            names.remove(n)
        kw.update(attr_table=tab, attr_mode=mode)
        if kw.get("aap"):
            kw["aap_cols"] = [names.index(n) for n in ("ser", "auth") if n in names]
    if kw.pop("hist_gap", False):
        kw["hist_gap_edges"] = HIST_GAP_EDGES
    if kw.pop("text_init", False):
        kw["text_init"] = text_init(kw.get("d", 64))
    if kw.pop("text_adapter", False):
        kw["text_table"] = text_table()
    return kw


BASE = "len100_drop02"


def train(out, names):
    from src.sasrec import N_ITEMS, fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    df = load_interactions()
    for k in map(int, os.environ.get("FOLDS", "123")):
        if k == 0:
            hist, users, y = df, load_user_ids(), None
        else:
            hist, target = leave_last_out(df, k)
            users, y = target.index.to_numpy(), target.to_numpy()
            np.save(out / f"y{k}.npy", y)
            np.save(out / f"users{k}.npy", users)
        seed = int(os.environ.get("SEED", "0"))
        tag = f"_s{seed}" if seed else ""
        # SPLIT=1이면 ID 몫 logit(id_scores)도 저장하고, TTA(JSON)를 주면 같은 모델로 TTA 판 출력도 top{k}_p17_tta로 저장한다
        split = os.environ.get("SPLIT") == "1"
        tta = json.loads(os.environ["TTA"]) if os.environ.get("TTA") else None
        for name in names:
            if (out / f"top{k}_{name}{tag}.npz").exists():
                continue
            seed_everything(seed)
            print(f"[fold{k} {name}{tag}]", flush=True)
            kw = model_args(CONFIGS[name])
            mode = kw.pop("tg", None)
            if mode:
                from src.features import decayed_transitions
                tau = float(os.environ.get("TG_TAU", "inf"))
                ng = TG_GROUPS if mode == "g4" else 1
                # g1 그래프는 사용자 무리를 빼지 않으므로 early stopping 정답(사용자 마지막 기록)으로 가는 쌍이 들지 않게 그 기록을 뺀다
                gh = hist if mode == "g4" else hist[hist.groupby("user_id").cumcount(ascending=False) >= 1]
                idx, tv = decayed_transitions(gh, tau, N_ITEMS, n_groups=ng)
                kw.update(tg_mode=mode, tg_idx=idx, tg_val=tv, tg_grp=np.asarray(users) % ng)
                print(f"  tg {mode} tau {tau} 무리 {ng}, 이웃 있는 책 {(idx[0, :, 0] >= 0).mean():.3f}", flush=True)
            res, val = fit_predict(hist, users, k=100, scores=True, split=split, tta=[("tta", tta)] if tta else None,
                                   log=lambda m: print(" ", m, flush=True), **kw)
            if tta:
                tb, tl = res["tta"]
                np.savez_compressed(out / f"top{k}_p17_tta{tag}.npz", books=tb, scores=tl, users=users)
                res = res["none"]
            if len(res) == 3:
                books, logit, idl = res
                np.savez_compressed(out / f"top{k}_{name}{tag}.npz", books=books, scores=logit, id_scores=idl, users=users)
            else:
                books, logit = res
                np.savez_compressed(out / f"top{k}_{name}{tag}.npz", books=books, scores=logit, users=users)
            if y is None:
                print(f"  best val {val:.4f}", flush=True)
                continue
            e = evaluate(books[:, :20], y)
            print(f"  best val {val:.4f}, fold ndcg20 {e['ndcg20']:.4f}, hit1 {e['hit1']:.4f}", flush=True)


def report(out):
    per = {}
    for k in (1, 2, 3):
        y = np.load(out / f"y{k}.npy")
        for n in CONFIGS:
            f = out / f"top{k}_{n}.npz"
            if not f.exists():
                continue
            recs = np.load(f)["books"][:, :20]
            e = evaluate(recs, y)
            per.setdefault(n, []).append(ndcg_per_user(recs, y))
            print(f"fold{k} {n}: ndcg20 {e['ndcg20']:.4f} se {e['se']:.4f}, hit1 {e['hit1']:.4f}, hit20 {e['hit20']:.4f}")
    for n in per:
        if n == BASE or len(per[n]) < 3:
            continue
        d = paired(per[n], per[BASE])
        print(f"{n} - {BASE}: fold " + ", ".join(f"{m:+.4f}({s:.4f})" for m, s in zip(d["fold"], d["fold_se"]))
              + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}")


def blend(out, name, blend_dir, ease_dir):
    from src.blend import blend_many, softmax, sum_norm

    per = {n: [] for n in ("len200_drop02", name)}
    for k in (1, 2, 3):
        t = np.load(blend_dir / f"e036_top{k}.npz")
        e = np.load(ease_dir / f"ease100_top{k}.npz")
        for n in per:
            s = np.load(out / f"top{k}_{n}.npz")
            books = [t["books"], s["books"], e["books"]]
            probs = [sum_norm(t["scores"]), softmax(s["scores"]), sum_norm(e["scores"])]
            per[n].append(ndcg_per_user(blend_many(books, probs, (0.25, 0.25, 0.5)), t["y"]))
    d = paired(per[name], per["len200_drop02"])
    print(f"기준 blend: 평균 {np.mean([v.mean() for v in per['len200_drop02']]):.4f}, SASRec 자리 {name}: 평균 "
          f"{np.mean([v.mean() for v in per[name]]):.4f}, 차이 fold " + ", ".join(f"{x:+.4f}" for x in d["fold"])
          + f", 합산 {d['mean']:+.4f} se {d['se']:.4f}")


def cmp(out, k, name, base):
    y = np.load(out / f"y{k}.npy")
    m = {n: np.mean([evaluate(np.load(out / f"top{k}_{n}{s}.npz")["books"][:, :20], y)["ndcg20"]
                     for s in ("", "_s1", "_s2")]) for n in (name, base)}
    print(f"fold{k} seed 0-2 평균: {name} {m[name]:.4f}, {base} {m[base]:.4f}, 차이 {m[name] - m[base]:+.4f}", flush=True)
    sys.exit(0 if m[name] > m[base] else 1)


def trend(out, names):
    """설정마다 fold 1-7 상위 출력의 사용자 교집합에서 seed 0-2 평균 NDCG@20을 내고, 가운데 fold마다 양옆 평균보다 높은 몫(튐)과
    fold5(튜닝 fold) 튐이 다른 가운데 fold 튐보다 큰 몫을 찍는다."""
    import pandas as pd

    df = load_interactions()
    # 가운데 fold마다 양옆 fold 평균보다 높은 몫(튐)을 내 fold 사이 굴곡과 견준다. TREND_FOLDS는 표본 실행용이다
    folds = tuple(map(int, os.environ.get("TREND_FOLDS", "1234567")))
    target = {k: leave_last_out(df, k)[1] for k in folds}
    for name in names:
        zs = {k: [np.load(out / f"top{k}_{name}{t}.npz") for t in ("", "_s1", "_s2")] for k in folds}
        # 오래된 출력은 users를 담지 않아 train이 함께 쓴 users{k}.npy 순서를 쓴다
        uk = {k: zs[k][0]["users"] if "users" in zs[k][0] else np.load(out / f"users{k}.npy") for k in folds}
        common = np.array(sorted(set.intersection(*(set(uk[k]) for k in folds))))
        res = {}
        for k in folds:
            y = target[k].reindex(common).to_numpy()
            pos = pd.Index(uk[k]).get_indexer(common)
            assert all(len(z["books"]) == len(uk[k]) for z in zs[k])
            res[k] = np.mean([ndcg_per_user(z["books"][pos], y).mean() for z in zs[k]])
        jump = {k: res[k] - (res[a] + res[b]) / 2 for a, k, b in zip(folds, folds[1:], folds[2:])}
        print(f"{name}: 공통 사용자 {len(common)}, " + ", ".join(f"fold{k} {res[k]:.4f}" for k in folds), flush=True)
        print(f"{name}: 튐 " + ", ".join(f"fold{k} {v:+.4f}" for k, v in jump.items()), flush=True)
        if 5 in jump:
            rest = max(v for k, v in jump.items() if k != 5)
            print(f"{name}: fold5 튐에서 다른 가운데 fold 튐 최댓값을 뺀 값 {jump[5] - rest:+.4f}", flush=True)


def full(out, cand_dir):
    """A2(p14_a2)를 fold 입력으로 다시 학습해 cand{k}.pkl의 (u, book)마다 catalog 전체 log-softmax(본 책 제외)를 낸다. 상위 100 출력도 top{k}_a2f{_s}.npz로 남겨 기존 top{k}_p14_a2와 견준다.
    A2FULL_N(표본 사용자 수)과 A2FULL_EPOCHS(표본 epoch 상한)는 표본 실행용이다."""
    import pandas as pd

    from src.sasrec import fit_predict
    from src.seed import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    df = load_interactions()
    seed = int(os.environ.get("SEED", "0"))
    tag = f"_s{seed}" if seed else ""
    n_cap = int(os.environ["A2FULL_N"]) if os.environ.get("A2FULL_N") else None
    for k in map(int, os.environ.get("FOLDS", "12346")):
        if (out / f"a2full{k}{tag}.npz").exists():
            continue
        hist, target = leave_last_out(df, k)
        users = np.load(cand_dir / f"y{k}.npz")["users"]
        c = pd.read_pickle(cand_dir / f"cand{k}.pkl")[["u", "book"]]
        cu, cb = c.u.to_numpy(), c.book.to_numpy()
        del c
        if n_cap:
            users, keep = users[:n_cap], cu < n_cap
            cu, cb = cu[keep], cb[keep]
        y = target.reindex(users).to_numpy()
        order = np.argsort(cu, kind="stable")
        ptr = np.searchsorted(cu[order], np.arange(len(users) + 1))
        cand = [cb[order[ptr[i]:ptr[i + 1]]] for i in range(len(users))]
        kw = model_args(CONFIGS["p14_a2"])
        if os.environ.get("A2FULL_EPOCHS"):
            kw["max_epochs"] = int(os.environ["A2FULL_EPOCHS"])
        seed_everything(seed)
        print(f"[fold{k} a2full{tag}] 사용자 {len(users)}, 후보 {len(cu)}", flush=True)
        (books, logit), val, lp = fit_predict(hist, users, k=100, scores=True, cand=cand,
                                              log=lambda m: print(" ", m, flush=True), **kw)
        np.savez_compressed(out / f"top{k}_a2f{tag}.npz", books=books, scores=logit, users=users)
        lp_row = np.empty(len(cu), np.float32)
        lp_row[order] = np.concatenate(lp)
        np.savez_compressed(out / f"a2full{k}{tag}.npz", u=cu.astype(np.int32), book=cb.astype(np.int32), lp=lp_row)
        # 후보 안에 상위 100 출력 1위가 있는 사용자에서 후보 log-softmax 1위가 그 책인지(인덱스 확인)
        hit = [i for i in range(len(users)) if books[i, 0] in set(cand[i])]
        same = np.mean([cand[i][np.argmax(lp[i])] == books[i, 0] for i in hit])
        e = evaluate(books[:, :20], y)
        print(f"  best val {val:.4f}, fold ndcg20 {e['ndcg20']:.4f}, 후보 1위 일치 {same:.4f}({len(hit)}명), "
              f"lp 유한 비율 {np.isfinite(lp_row).mean():.4f}", flush=True)
        old = out / f"top{k}_p14_a2{tag}.npz"
        if old.exists() and not n_cap:
            zo = np.load(old)
            assert (zo["users"] == users).all()
            print(f"  기존 p14_a2 fold ndcg20 {evaluate(zo['books'][:, :20], y)['ndcg20']:.4f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cmp":
        cmp(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif sys.argv[1] == "train":
        train(Path(sys.argv[2]), sys.argv[3:] or list(CONFIGS))
    elif sys.argv[1] == "trend":
        trend(Path(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1] == "full":
        full(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "blend":
        blend(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
    else:
        report(Path(sys.argv[2]))
