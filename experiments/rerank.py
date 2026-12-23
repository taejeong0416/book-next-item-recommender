"""GBDT reranker.

fold 3, 4, 6으로 학습하고 fold2로 멈추고 fold1로 보고한다. 이름 속 e036은 2-hop transition이다.
후보 풀은 2-hop transition, SASRec(seed 0-2), EASE 상위 100개와 시리즈, 저자 후보의 합집합이고, feature는 묶음 단위로 더한다.
서버 CPU: python -u -m experiments.rerank build results/rerank     (fold별 후보와 모델 점수 feature를 cand{k}.pkl로 저장)
         python -u -m experiments.rerank ctx results/rerank       (cand{k}.pkl에 item, user, pair feature를 더함)
         python -u -m experiments.rerank seq results/rerank       (cand{k}.pkl에 시퀀스 feature를 더함)
         python -u -m experiments.rerank prev results/rerank      (base 모델 실험에서 넘긴 신호 feature를 더함)
         python -u -m experiments.rerank ustat results/rerank     (사용자 안 후보 통계와 확신도를 더함)
         python -u -m experiments.rerank tpop results/rerank      (사용자 시점 뒤 기간 인기와 image_url feature를 더함)
         python -u -m experiments.rerank trans results/rerank     (전환율과 후보끼리 비교 feature를 더함)
         python -u -m experiments.rerank arole results/rerank     (저자 ID 역할 추정 feature를 더함)
         python -u -m experiments.rerank fit results/rerank <이름> <학습 설정> [묶음 ...]
학습 설정은 PARAMS의 이름이고, yetirank를 주면 LightGBM 대신 CatBoost YetiRank로 학습한다.
SAS=설정이름처럼 주면 build가 SASRec 출력으로 sasrec_tune/top{k}_<설정이름>{,_s1,_s2}.npz를 읽는다(기본 len200_drop02_window).
POOL_EXTRA=rp3,iknn,txt_u20처럼 주면 build가 그 출처의 상위 50개도 후보 풀에 더한다. pop52, pub52를 주면
experiments/cand_sources.py save가 만든 results/cand_sources/{pop52,pub52}_top{k}.npz를 출처로 읽는다(묶음 src).
         python -u -m experiments.rerank pop17 results/rerank     (사용자 마지막 입력 앞 4주, 뒤 13주, 뒤 52주 인기와 순위를 더함)
         FEAT=ease_all python -u -m experiments.rerank feat results/rerank3   (base 모델 점수와 순위를 후보 표에 붙임, 묶음 eall, ials, gap, gru)
GRU=설정이름처럼 주면 feat가 GRU4Rec 출력으로 gru4rec/top{k}_<설정이름>.npz를 읽는다(기본 g512_d5).
         python -u -m experiments.rerank norm results/rerank3   (데이터 끝 기준 feature의 fold 사이 같은 척도 변형, 묶음 item_n, user_n)
         python -u -m experiments.rerank wgrid results/rerank3   (후보 표의 2-hop transition, SASRec, EASE 점수로 blend 가중 격자 NDCG@20)
         python -u -m experiments.rerank ret results/rerank3    (복귀 독서 인기, 묶음 ret)
         python -u -m experiments.rerank gpop results/rerank3   (독자 계열과 상위 출판사 사용자 무리 안 180일 인기, 묶음 gpop)
         python -u -m experiments.rerank clu results/rerank3    (이력 텍스트 embedding 관심 군집과 후보의 cosine, 묶음 clu)
         python -u -m experiments.rerank rv results/rerank3     (리뷰 임베딩과 리뷰 작성 feature, 묶음 rva, rvb, rvc)
         python -u -m experiments.rerank seedavg results/rerank3 <이름> <이름_s1> <이름_s2>   (fit이 남긴 fold1 예측의 사용자 안 순위 평균)
         python -u -m experiments.rerank llm results/rerank3      (LLM 책 속성 묶음 lser, lgen, lfr, lmisc, experiments/llm_attr.py의 attrs.pkl)
         python -u -m experiments.rerank llm_rule results/rerank3 (LLM 없는 규칙 대조군 묶음 lrule)
         python -u -m experiments.rerank img results/rerank3      (표지 cosine 묶음 img, results/covers/siglip.npy)
         python -u -m experiments.rerank upop results/rerank3     (사용자 인기 성향 묶음 upop)
         python -u -m experiments.rerank efull results/rerank3    (후보 전체 EASE 원점수 묶음 efull)
         python -u -m experiments.rerank cefull results/rerank3   (후보 전체 CEASE 원점수 묶음 cefull, 점수는 experiments/cease.py full)
         python -u -m experiments.rerank cfull results/rerank3    (후보 전체 RP3beta, ItemKNN, transition 원점수 묶음 cfull)
         python -u -m experiments.rerank a2full results/rerank3   (후보 전체 A2 확률 묶음 a2full과 sas14 행 대조 a2fs, 점수는 experiments/sasrec_tune.py full)
         python -u -m experiments.rerank mhit results/rerank3    (다중 출발점 합의 묶음 mhit와 공동 독자 수 분포 묶음 coc)
         python -u -m experiments.rerank ctail results/rerank3   (꼬리 책 동시기 이웃 묶음 ctail, 판은 experiments/tail_nbr.py grid)
         python -u -m experiments.rerank ical results/rerank3    (아이템별 점수 보정 묶음 ical, 판은 experiments/item_calib.py select)
         python -u -m experiments.rerank lead results/rerank3     (선도자 점수 묶음 lead)
         python -u -m experiments.rerank ptail results/rerank3    (벌점 시점 인기 묶음 ptail)
GAPW=1을 주면 fit이 학습 fold 사용자를 정답 간격 구간마다 test 추정 구성(TEST_GAP)에 맞춰 가중하고, GAPW=fold1이면 fold1 실제 구성에 맞춰 가중한다.
FOLDW=0.7처럼 주면 fit이 학습 fold k 행을 γ^(k - 가장 최근 학습 fold)로 가중한다(학습 fold 시점 가중).
GAPF=1을 주면 fit이 정답 간격 구간 열 g를 feature로 더해 학습하고(학습 fold와 fold2는 실제 구간), fold1과 fold2 후보 전체를 g 0-3마다 채점해
fold{1,2}_<이름>_g{j}_pred.npy로 남긴다. 이때 fold1 보고 점수는 실제 구간 채점이다.
SAVE2=1을 주면 fit이 fold2 후보 전체 예측을 fold2_<이름>_pred.npy로, early stopping 사용자를 fold2_<이름>_es.npy로 남긴다.
fit은 fold1 예측을 fold1_<이름>_pred.npy로 남긴다.
FOLDS=4처럼 주면 build, ctx, seq, prev, ustat, tpop, trans, arole이 그 fold만 만든다(기본 3, 2, 1). TRAIN=34처럼 주면 fit이 그 fold들을 합쳐 학습한다(기본 346).
REF=train34처럼 주면 fit이 fold1_<REF>.npy와 짝지은 차이도 낸다. ESR=n은 LightGBM early stopping 인내 라운드 수(기본 500)다. SEED=n을 주면 negative 추출, early stopping 사용자, LightGBM seed를 n으로 바꾼다. NEG=x는 blend 51위 이하 negative를 남기는 비율(기본 1)이다. NJ=n은 fit의 LightGBM, CatBoost 스레드 수(기본 24)다. CB_GPU=1이면 CatBoost를 CUDA_VISIBLE_DEVICES의 첫 GPU로 학습한다. CB_ITERS=n은 CatBoost 트리 상한(기본 10000)이다.
FIXIT=n이면 fit이 fold2로 멈추지 않고 LightGBM을 n회 학습한다(TRAIN에 fold2를 넣을 때).
ESN=n은 fit의 fold2 early stopping 표본 사용자 수(기본 15000)다. MLABEL=grade|dup이면 fit이 학습 fold 표에 다음 책 뒤 두 권(평가 fold 1, 2 정답은 MLEXCL 기본 12로 뺀다)을 보조 정답으로 붙이고, LGAIN=0,1,2,15처럼 label_gain을 준다.
"""
import json
import mmap
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.blend import softmax, sum_norm
from src.cf import N_ITEMS, binary, itemknn, rp3beta, user_vec
from src.data import load_books, load_interactions, load_user_ids
from src.features import (author_candidates, author_index, book_format, date_only, event_keys, first_author, gap_history, interest_clusters, lang_of, norm,
                          normalize_publisher, parse_series, prob_table, pub_group, reader_group, reverse_tie_blocks,
                          same_time_prob, seq_pairs, series_candidates, series_index, stem_key, two_hop_scores, two_hop_transition, user_seqs)
from src.metrics import paired
from src.segments import answer_ts
from src.split import leave_last_out

R = Path("results")
SEEDS = ("", "_s1", "_s2")
# 기준 blend 비중
BLEND = {"e036": 0.25, "sas": 0.25, "ease": 0.5}
KIND = {"next": 1, "skip": 2, "gap": 3}
# u_group 코드. fold마다 같은 계열이 같은 코드를 받도록 고정한다
UGROUPS = ["manga", "us", "euro", "other", "unknown", "mixed"]


def long(books, score, name):
    """(사용자 위치, 책) 키와 점수의 긴 표. 빈 칸(-1)은 뺀다."""
    u = np.repeat(np.arange(len(books)), books.shape[1])
    b, s = books.ravel(), score.ravel()
    m = b >= 0
    return pd.DataFrame({"key": u[m] * N_ITEMS + b[m], name: s[m]})


def model_sources(k):
    """모델별 사용자 안 정규화 점수의 긴 표. SASRec은 seed 3개 softmax 평균."""
    t = np.load(R / f"blend/e036_top{k}.npz")
    e = np.load(R / f"ease/ease100_top{k}.npz")
    sas_name = os.environ.get("SAS", "len200_drop02_window")
    sas = [np.load(R / f"sasrec_tune/top{k}_{sas_name}{s}.npz") for s in SEEDS]
    # 점수를 사용자 위치로 이어 붙이므로 출력마다 사용자 순서가 같아야 한다(SASRec 출력에는 users가 없어 행 수만 본다)
    assert all(len(z["books"]) == len(t["users"]) for z in sas) and (e["users"] == t["users"]).all()
    sas = pd.concat([long(z["books"], softmax(z["scores"]) / 3, "sas") for z in sas]).groupby("key", as_index=False).sum()
    src = {"e036": long(t["books"], sum_norm(t["scores"]), "e036"), "sas": sas,
           "ease": long(e["books"], sum_norm(e["scores"]), "ease")}
    for n, f in (("rp3", "cf_blend/rp3"), ("iknn", "cf_blend/knn")):
        z = np.load(R / f"{f}_top{k}.npz")
        assert (z["users"] == t["users"]).all()
        src[n] = long(z["books"], sum_norm(z["scores"]), n)
    for n in ("last", "u20"):
        z = np.load(R / f"text_emb/{n}_top{k}.npz")
        assert (z["users"] == t["users"]).all()
        src["txt_" + n] = long(z["books"], z["scores"], "txt_" + n)
    # 새 후보 출처는 POOL_EXTRA에 있을 때만 읽는다
    for n in ("pop52", "pub52"):
        if n in os.environ.get("POOL_EXTRA", "").split(","):
            z = np.load(R / f"cand_sources/{n}_top{k}.npz")
            assert (z["users"] == t["users"]).all()
            src[n] = long(z["books"], sum_norm(z["scores"]), n)
    return t["users"], t["y"], src


def side_sources(k, users):
    """시리즈 후보(종류, 마지막으로 읽은 위치 j)와 저자 후보의 긴 표(본 책 제외)."""
    df = load_interactions()
    books = load_books().set_index("book_id")
    hist, _ = leave_last_out(df, k)
    vc = hist["book_id"].value_counts()
    parsed, best = series_index(books, vc)
    fa, a_books = author_index(books, vc)
    real = user_seqs(reverse_tie_blocks(hist))
    seen = hist.groupby("user_id")["book_id"].agg(set)
    ser, aut = [], []
    for i, u in enumerate(users):
        s = seen[u]
        for b, kind, j in series_candidates(real[u], parsed, best):
            if b not in s:
                ser.append((i * N_ITEMS + b, KIND[kind], j))
        aut += [i * N_ITEMS + b for b in author_candidates(real[u], fa, a_books) - s]
    ser = pd.DataFrame(ser, columns=["key", "ser_kind", "ser_j"])
    # 한 책이 여러 종류로 나오면 next, skip, gap 순으로 하나만 남긴다
    ser = ser.sort_values(["key", "ser_kind"]).drop_duplicates("key")
    return ser, pd.DataFrame({"key": np.unique(aut), "author": 1})


def build(out, k):
    users, y, src = model_sources(k)
    ser, aut = side_sources(k, users)
    extra = [src[n] for n in os.environ.get("POOL_EXTRA", "").split(",") if n]
    extra = [x.key[x.groupby(x.key // N_ITEMS).cumcount() < 50] for x in extra]
    pool = pd.concat([src["e036"].key, src["sas"].key, src["ease"].key, ser.key, aut.key, *extra]).drop_duplicates()
    c = pd.DataFrame({"key": np.sort(pool.to_numpy())})
    for n, s in src.items():
        c = c.merge(s, on="key", how="left")
    c = c.merge(ser, on="key", how="left").merge(aut, on="key", how="left")
    c["u"] = (c.key // N_ITEMS).astype(np.int32)
    c["book"] = (c.key % N_ITEMS).astype(np.int32)
    c["blend"] = sum(w * c[n].fillna(0) for n, w in BLEND.items())
    c["n_model"] = c[list(BLEND)].notna().sum(1).astype(np.int8)
    g = c.groupby("u")
    for n in [*src, "blend"]:
        c[n + "_rank"] = g[n].rank(ascending=False, method="first")
    c["label"] = (c.book.to_numpy() == y[c.u.to_numpy()]).astype(np.int8)
    c = c.drop(columns="key")
    c.to_pickle(out / f"cand{k}.pkl")
    np.savez(out / f"y{k}.npz", users=users, y=y)
    print(f"fold{k}: 후보 {len(c):,}행, 사용자당 {len(c) / len(users):.1f}개, recall {c.label.sum() / len(users):.4f}", flush=True)


def codes(x):
    """값별 정수 코드. 결측과 None은 -1."""
    return pd.factorize(pd.Series(x), use_na_sentinel=True)[0]


def count_feature(c, h, col, n_codes):
    """후보의 col 값이 사용자 이력에 나온 횟수."""
    hk = h["u"].to_numpy().astype(np.int64) * n_codes + h[col].to_numpy()
    cnt = pd.Series(hk[h[col].to_numpy() >= 0]).value_counts()
    v = c[col].to_numpy()
    out = cnt.reindex(c["u"].to_numpy().astype(np.int64) * n_codes + v).fillna(0).to_numpy()
    return np.where(v >= 0, out, np.nan).astype(np.float32)


def ctx(out, k):
    """item, user, pair feature. "지금"은 그 사용자 입력의 마지막 기록 시각이다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    df = load_interactions()
    hist, _ = leave_last_out(df, k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    day = 86400.0

    # item
    vc = hist["book_id"].value_counts().reindex(range(N_ITEMS), fill_value=0).to_numpy()
    end = hist["ts"].max()
    vc180 = hist.loc[hist.ts > end - 180 * day, "book_id"].value_counts().reindex(range(N_ITEMS), fill_value=0).to_numpy()
    first_ts = hist.groupby("book_id")["ts"].min().reindex(range(N_ITEMS)).to_numpy()
    rev = (hist.review_id != -1).groupby(hist.book_id).mean().reindex(range(N_ITEMS)).to_numpy()
    b = c["book"].to_numpy()
    c["i_pop"] = vc[b].astype(np.float32)
    c["i_pop180"] = vc180[b].astype(np.float32)
    c["i_review"] = rev[b].astype(np.float32)
    c["i_pages"] = bk.num_page.to_numpy()[b].astype(np.float32)
    c["i_pubyear"] = (bk.pub_ts.to_numpy()[b] / (365.25 * day) + 1970).astype(np.float32)
    c["i_desc"] = bk.description.notna().to_numpy()[b].astype(np.int8)
    c["i_format"] = codes(book_format(bk))[b].astype(np.int8)
    c["i_pubgroup"] = codes(bk.publisher.map(pub_group))[b].astype(np.int8)

    # user: 실제 순서(동률 묶음 역순 보정) 이력
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    g = h.groupby("u")
    last = g.tail(1).set_index("u")
    last_ts = last.ts.reindex(range(len(users))).to_numpy()
    prev_ts = h[g.cumcount(ascending=False) == 1].set_index("u").ts.reindex(range(len(users))).to_numpy()
    blk = (h.ts.to_numpy() == last_ts[h.u.to_numpy()])
    rg = reader_group(hist, bk).reindex(users)
    assert set(rg.dropna()) <= set(UGROUPS)
    uf = pd.DataFrame({
        "u_len": g.size().to_numpy(),
        "u_span": (last_ts - g.ts.min().to_numpy()) / day,
        "u_gap": (last_ts - prev_ts) / day,
        "u_block": np.bincount(h.u.to_numpy()[blk], minlength=len(users)),
        "u_dateonly": ((last_ts % day == 7 * 3600) | (last_ts % day == 8 * 3600)).astype(np.int8),
        "u_lastreview": (last.review_id.reindex(range(len(users))).to_numpy() != -1).astype(np.int8),
        "u_to_end": (end - last_ts) / day,
        "u_group": pd.Categorical(rg, categories=UGROUPS).codes,
    }).astype(np.float32)
    u = c["u"].to_numpy()
    for n in uf:
        c[n] = uf[n].to_numpy()[u]

    # pair: 마지막 책, 이력과의 관계
    pubc = codes(bk.publisher.map(normalize_publisher))
    authc = codes(bk.author.map(first_author))
    sk = codes(bk.title.map(lambda t: (parse_series(t) or (None,))[0]))
    h["pub_c"], h["auth_c"], h["ser_c"] = pubc[h.book_id], authc[h.book_id], sk[h.book_id]
    c["pub_c"], c["auth_c"], c["ser_c"] = pubc[b], authc[b], sk[b]
    lb = last.book_id.reindex(range(len(users))).to_numpy()[u]
    for n, arr in (("pub", pubc), ("auth", authc), ("ser", sk)):
        c[f"p_{n}_last"] = np.where(arr[b] >= 0, arr[b] == arr[lb], np.nan).astype(np.float32)
        c[f"p_{n}_cnt"] = count_feature(c, h, f"{n}_c", arr.max() + 1)
        c[f"p_{n}_share"] = c[f"p_{n}_cnt"] / c["u_len"]
    c = c.drop(columns=["pub_c", "auth_c", "ser_c"])
    hy = pd.Series(bk.pub_ts.to_numpy()[h.book_id] / (365.25 * day) + 1970).groupby(h.u.to_numpy()).mean()
    c["p_year_diff"] = c.i_pubyear - hy.reindex(range(len(users))).to_numpy()[u].astype(np.float32)
    c["p_since_pub"] = ((last_ts[u] - bk.pub_ts.to_numpy()[b]) / day).astype(np.float32)
    c["p_since_first"] = ((last_ts[u] - first_ts[b]) / day).astype(np.float32)

    # 텍스트 embedding cosine: 마지막 책, 끝에서 5권 평균
    emb = np.load(R / "text_emb/qwen06b.npy").astype(np.float32)
    seqs = user_seqs(h.assign(user_id=h.u))
    m5 = np.stack([emb[seqs[i][-5:]].mean(0) for i in range(len(users))])
    m5 /= np.linalg.norm(m5, axis=1, keepdims=True)
    cl, c5 = np.empty(len(c), np.float32), np.empty(len(c), np.float32)
    for s in range(0, len(c), 500_000):
        e = emb[b[s:s + 500_000]]
        cl[s:s + 500_000] = (e * emb[lb[s:s + 500_000]]).sum(1)
        c5[s:s + 500_000] = (e * m5[u[s:s + 500_000]]).sum(1)
    c["p_cos_last"], c["p_cos_m5"] = cl, c5
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} ctx 끝, 열 {c.shape[1]}개", flush=True)


def seq(out, k):
    """마지막 1-3권(실제 순서)에서 후보로 넘어간 이력 전체의 횟수와 확률. 거리 2는 사이에 한 권을 둔 쌍이다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    h = reverse_tie_blocks(hist)
    hu, hb = h.user_id.to_numpy(), h.book_id.to_numpy().astype(np.int64)
    pos = pd.Series(np.arange(len(users)), index=users)
    seqs = user_seqs(h)
    lastn = np.full((len(users), 3), -1, dtype=np.int64)
    for uid, sq in seqs.items():
        t = sq[-3:][::-1]
        lastn[pos[uid], :len(t)] = t
    u, b = c.u.to_numpy(), c.book.to_numpy().astype(np.int64)
    for d in (1, 2):
        same = hu[d:] == hu[:-d]
        cnt = pd.Series(hb[:-d][same] * N_ITEMS + hb[d:][same]).value_counts()
        out_n = np.bincount(hb[:-d][same], minlength=N_ITEMS)
        for j in ((1, 2, 3) if d == 1 else (1,)):
            a = lastn[u, j - 1]
            n = np.where(a >= 0, cnt.reindex(a * N_ITEMS + b).fillna(0).to_numpy(), np.nan)
            c[f"s_n{d}_j{j}"] = n.astype(np.float32)
            c[f"s_p{d}_j{j}"] = (n / np.maximum(out_n[np.maximum(a, 0)], 1)).astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} seq 끝", flush=True)


def seqrules(k):
    """SeqRules 거리 3 상위 100개. trans_probe2에 그 fold가 없으면 만든다."""
    f = R / f"trans_probe2/v1_top{k}.npz"
    if not f.exists():
        from experiments.trans_probe import gap_pairs
        hist, target = leave_last_out(load_interactions(), k)
        # fold0(제출)은 정답이 없어 제출 사용자 순서를 쓴다
        users = load_user_ids() if k == 0 else target.index.to_numpy()
        a, b, w = gap_pairs(reverse_tie_blocks(hist), 3)
        tb, ts, _ = two_hop_transition(hist, users, first=prob_table(a, b, hist["book_id"].value_counts(), w=w))
        np.savez_compressed(f, users=users, books=tb, scores=ts, y=target.reindex(users).fillna(-1).to_numpy())
    return np.load(f)


def prev(out, k):
    """base 모델 실험에서 reranker feature로 넘긴 신호."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    day = 86400.0
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    last = h.groupby("u").tail(1).set_index("u").reindex(range(len(users)))
    last_ts, lb = last.ts.to_numpy(), last.book_id.to_numpy()
    c = c.drop(columns=[x for x in GROUPS["prev"] if x in c])

    # C11 SeqRules 거리 3 점수와 순위
    z = seqrules(k)
    assert (z["users"] == users).all()
    sr = long(z["books"], sum_norm(z["scores"]), "seqr")
    c = c.assign(key=c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy())
    c = c.merge(sr, on="key", how="left").drop(columns="key")
    c["seqr_rank"] = c.groupby("u")["seqr"].rank(ascending=False, method="first")
    u, b = c.u.to_numpy(), c.book.to_numpy()

    # F05 언어 일치, F13 판형 일치: 후보 값이 사용자 이력의 최빈값과 같은지
    lang = codes([lang_of(t, p if isinstance(p, str) else "") for t, p in zip(bk.title, bk.publisher)])
    fmt = codes(book_format(bk))
    for n, arr in (("lang", lang), ("fmt", fmt)):
        mode = pd.Series(arr[h.book_id.to_numpy()]).groupby(h.u.to_numpy()).agg(lambda x: x.mode().iloc[0])
        c[f"f_{n}_match"] = (arr[b] == mode.reindex(range(len(users))).to_numpy()[u]).astype(np.int8)

    # F07 직전 책과 같은 시리즈일 때 권 번호 차
    ps = bk.title.map(parse_series)
    sk = codes(ps.map(lambda x: x[0] if x else None))
    vol = ps.map(lambda x: x[1] if x else np.nan).to_numpy(dtype=np.float32)
    same = (sk[b] >= 0) & (sk[b] == sk[lb[u]])
    c["f_vol_diff"] = np.where(same, vol[b] - vol[lb[u]], np.nan).astype(np.float32)

    # F08 둘째 이후 ID까지 본 저자 일치: 직전 책과 공유하는 ID 수, 후보 ID 중 이력 어딘가에 나온 ID 수
    ids = bk.author.astype(str).str.split("|")
    owner = np.repeat(np.arange(len(bk)), ids.str.len().to_numpy())
    aid = codes(ids.explode().to_numpy())
    na = aid.max() + 1
    book_ids = pd.Series(aid).groupby(owner).agg(frozenset).reindex(range(len(bk))).to_numpy()
    pair = pd.Series(list(zip(b, lb[u])))
    shared = {p: len(book_ids[p[0]] & book_ids[p[1]]) for p in pair.unique()}
    c["f_auth_any_last"] = pair.map(shared).to_numpy().astype(np.int8)
    ba = pd.DataFrame({"b": owner, "a": aid})
    hk = pd.DataFrame({"u": h.u.to_numpy(), "b": h.book_id.to_numpy()}).merge(ba, on="b")
    hkeys = np.unique(hk.u.to_numpy().astype(np.int64) * na + hk.a.to_numpy())
    ck = pd.DataFrame({"r": np.arange(len(c)), "b": b}).merge(ba, on="b")
    hit = np.isin(u[ck.r.to_numpy()].astype(np.int64) * na + ck.a.to_numpy(), hkeys)
    c["f_auth_any_hist"] = np.bincount(ck.r.to_numpy()[hit], minlength=len(c)).astype(np.int8)

    # F09 이력에 같은 작품의 다른 판본(정규화 제목 + 첫 저자)
    ed = codes(bk.title.map(lambda t: norm(re.sub(r"\s*\([^()]*\)\s*$", "", t))) + "|" + bk.author.map(first_author))
    h["ed_c"], c["ed_c"] = ed[h.book_id.to_numpy()], ed[b]
    c["f_edition"] = count_feature(c, h, "ed_c", ed.max() + 1)

    # F11 표지 유무
    c["i_cover"] = bk.has_cover.to_numpy()[b].astype(np.int8)

    # C07 프랜차이즈 접두어: 직전 책과 같은지, 이력에 나온 횟수
    pre = codes(event_keys(bk))
    c["f_pre_last"] = np.where(pre[b] >= 0, pre[b] == pre[lb[u]], np.nan).astype(np.float32)
    h["pre_c"], c["pre_c"] = pre[h.book_id.to_numpy()], pre[b]
    c["f_pre_cnt"] = count_feature(c, h, "pre_c", pre.max() + 1)
    c = c.drop(columns=["ed_c", "pre_c"])

    # C08 사용자 시점 30일 인기: 사용자 마지막 기록 전 30일 동안 후보를 읽은 기록 수
    hs = np.sort(hist.book_id.to_numpy().astype(np.int64) * 10**10 + hist.ts.to_numpy().astype(np.int64))
    key = b.astype(np.int64) * 10**10 + last_ts[u].astype(np.int64)
    c["i_pop30u"] = (np.searchsorted(hs, key, "right") - np.searchsorted(hs, key - int(30 * day), "right")).astype(np.float32)

    # F15 직전 기록의 자리표시 날짜, F02 같은 시각 정답 확률
    d = pd.DatetimeIndex(pd.to_datetime(last_ts - last_ts % day, unit="s"))
    only = date_only(last_ts)
    jan1 = only & (d.month == 1) & (d.day == 1)
    uf = pd.DataFrame({"u_jan1": jan1.astype(np.int8),
                       "u_month1": (only & (d.day == 1) & ~jan1).astype(np.int8),
                       "u_same_p": same_time_prob(hist, users)[0].astype(np.float32)})
    for n in uf:
        c[n] = uf[n].to_numpy()[u]
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} prev 끝, 열 {c.shape[1]}개", flush=True)


def arole(out, k):
    """저자 ID 역할 추정. ID마다 둘째 이후 자리 비율과 함께 나온 서로 다른 첫 저자 수를 세고,
    겹친 ID의 IDF 합, IDF x (1 - 둘째 이후 비율) 합, 두 역할 값의 최댓값을 직전 책과 이력 각각에 낸다.
    번역자나 레터러를 가르는 기준은 정하지 않고 GBDT에 연속값으로 준다. 모두 books.csv만으로 센다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["arole"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    lb = h.groupby("u").tail(1).set_index("u").book_id.reindex(range(len(users))).to_numpy()
    u, b = c.u.to_numpy(), c.book.to_numpy()

    ids = bk.author.astype(str).str.split("|")
    ba = pd.DataFrame({"b": np.repeat(np.arange(len(bk)), ids.str.len().to_numpy()),
                       "a": codes(ids.explode().to_numpy()),
                       "j": np.concatenate([np.arange(n) for n in ids.str.len()])})
    first = ba[ba.j == 0].set_index("b").a
    st = ba.groupby("a").agg(n=("b", "size"), later=("j", lambda x: (x > 0).mean()))
    # 둘째 이후 자리로 나온 책들의 서로 다른 첫 저자 수
    co = ba[ba.j > 0].assign(f=lambda x: first.reindex(x.b).to_numpy()).groupby("a").f.nunique()
    idf = np.log(len(bk) / st.n.to_numpy())
    later = st.later.to_numpy()
    cof = np.log1p(co.reindex(st.index, fill_value=0).to_numpy()).astype(np.float64)

    def sums(keys_u, cand):
        """후보 행별로 사용자 쪽 ID 집합에 든 후보 ID의 IDF 합, 창작자 가중 IDF 합, 역할 값 최댓값(겹친 ID가 없으면 NaN)."""
        hit = np.isin(u[cand.r.to_numpy()].astype(np.int64) * len(idf) + cand.a.to_numpy(), keys_u)
        r, a = cand.r.to_numpy()[hit], cand.a.to_numpy()[hit]
        mx = pd.DataFrame({"r": r, "later": later[a], "cof": cof[a]}).groupby("r").max().reindex(range(len(c)))
        return (np.bincount(r, idf[a], minlength=len(c)).astype(np.float32),
                np.bincount(r, idf[a] * (1 - later[a]), minlength=len(c)).astype(np.float32),
                mx.later.to_numpy(np.float32), mx.cof.to_numpy(np.float32))

    ck = pd.DataFrame({"r": np.arange(len(c)), "b": b}).merge(ba[["b", "a"]], on="b")
    lk = pd.DataFrame({"u": np.arange(len(users)), "b": lb}).merge(ba[["b", "a"]], on="b")
    hk = pd.DataFrame({"u": h.u.to_numpy(), "b": h.book_id.to_numpy()}).merge(ba[["b", "a"]], on="b")
    for side, kk in (("last", lk), ("hist", hk)):
        keys = np.unique(kk.u.to_numpy().astype(np.int64) * len(idf) + kk.a.to_numpy())
        c[f"a_idf_{side}"], c[f"a_cre_{side}"], c[f"a_later_{side}"], c[f"a_cof_{side}"] = sums(keys, ck)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} arole 끝, 정답 a_idf_hist>0 {(c.a_idf_hist[lab] > 0).mean():.3f}, "
          f"정답 a_later_hist 평균 {c.a_later_hist[lab].mean():.3f}, 후보 전체 {c.a_later_hist.mean():.3f}", flush=True)


# 사용자 안 상대값을 낼 feature
USTAT = ["blend", "sas", "e036", "ease", "i_pop", "i_pop180", "p_cos_last", "p_cos_m5", "p_since_pub"]


def ustat(out, k):
    """사용자 안 후보 통계(순위, 최댓값과의 비와 차, z-score)와 사용자 단위 확신도(1위-2위 차, SASRec 분포 엔트로피, 후보 수)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["ustat"] if x in c])
    g = c.groupby("u")
    for n in USTAT:
        x = c[n].astype(np.float32)
        mx, mean, sd = g[n].transform("max"), g[n].transform("mean"), g[n].transform("std")
        c[f"r_{n}_rank"] = g[n].rank(ascending=False, method="min").astype(np.float32)
        c[f"r_{n}_gap"] = (mx - x).astype(np.float32)
        c[f"r_{n}_ratio"] = (x / mx.where(mx != 0)).astype(np.float32)
        c[f"r_{n}_z"] = ((x - mean) / sd.where(sd > 0)).astype(np.float32)
    uf = {}
    for n in ("blend", "sas"):
        top2 = c[["u", n]].dropna().sort_values(["u", n], ascending=[True, False]).groupby("u")[n].head(2)
        t = c.loc[top2.index, ["u", n]].assign(r=lambda x: x.groupby("u").cumcount()).pivot(index="u", columns="r", values=n)
        uf[f"q_{n}_top"] = t[0]
        uf[f"q_{n}_margin"] = t[0] - t.get(1)
    p = c.sas.fillna(0).to_numpy()
    p = p / np.maximum(pd.Series(p).groupby(c.u.to_numpy()).transform("sum").to_numpy(), 1e-12)
    uf["q_sas_entropy"] = pd.Series(np.where(p > 0, -p * np.log(np.maximum(p, 1e-12)), 0)).groupby(c.u.to_numpy()).sum()
    uf["q_n_cand"] = g.size()
    uf = pd.DataFrame(uf).astype(np.float32)
    for n in uf:
        c[n] = uf[n].reindex(c.u.to_numpy()).to_numpy()
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} ustat 끝, 열 {c.shape[1]}개", flush=True)


def pop17(out, k):
    """사용자 마지막 입력 앞 4주, 뒤 13주, 뒤 52주 동안 다른 사용자가 후보를 읽은 기록 수와 사용자 안 순위."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["pop17"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    last_ts = hist.groupby("user_id").ts.max().reindex(users).to_numpy()
    u, b = c.u.to_numpy(), c.book.to_numpy()
    hs = np.sort(hist.book_id.to_numpy().astype(np.int64) * 10**10 + hist.ts.to_numpy().astype(np.int64))
    key = b.astype(np.int64) * 10**10 + last_ts[u].astype(np.int64)
    week = 7 * 86400
    for name, lo, hi in (("p17_b4", key - 4 * week, key), ("p17_f13", key, key + 13 * week), ("p17_f52", key, key + 52 * week)):
        c[name] = (np.searchsorted(hs, hi, "right") - np.searchsorted(hs, lo, "right")).astype(np.float32)
        c[name + "_rank"] = c.groupby("u")[name].rank(ascending=False, method="min").astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} pop17 끝, 앞 4주 평균 {c.p17_b4.mean():.2f}(정답 {c.p17_b4[lab].mean():.2f}), "
          f"뒤 52주 {c.p17_f52.mean():.2f}(정답 {c.p17_f52[lab].mean():.2f})", flush=True)


# 사용자 인기 성향 묶음의 꼬리 순위 경계, 최근 창 권 수, Head/Mid/Tail 누적 등장 비율 경계, 분위수,
# 재측정 로그의 성향 하위와 상위 무리 경계
UP_TAIL, UP_WIN, UP_HMT, UP_Q, UP_GRP = 5000, 20, (0.2, 0.8), (0.1, 0.5, 0.9), (0.2, 0.8)


def hist_pct(hu, hx, u, x, n_users):
    """사용자 이력 값(hu, hx) 분포에서 후보 값 x 이하인 비율. 값은 0 이상(log1p)이어야 한다.
    결측 이력 값은 빼고, 이력 값이 없거나 x가 결측이면 결측"""
    ok = ~np.isnan(hx)
    hu, hx = hu[ok], hx[ok]
    span = hx.max() + 1
    keys = np.sort(hu * span + hx)
    start = np.searchsorted(keys, np.arange(n_users) * span)
    n = np.bincount(hu, minlength=n_users)
    # 이력 최댓값보다 큰 후보는 사용자 칸 끝 바로 앞으로 자른다(이력 전부가 그 아래다)
    xc = np.clip(np.nan_to_num(x, nan=0.0), 0, span - 1e-6)
    cnt = np.searchsorted(keys, u * span + xc, "right") - start[u]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isnan(x) | (n[u] == 0), np.nan, cnt / n[u]).astype(np.float32)


def efull(out, k):
    """후보 전체 EASE 원점수 묶음. experiments/ease_var.py full이 같은 행 순서로 낸
    out/efull{k}.npz의 원점수와 사용자 안 후보 순위(1이 가장 높음)를 붙인다. 기존 ease, ease_all 열은 그대로 둔다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["efull"] if x in c])
    z = np.load(out / f"efull{k}.npz")
    assert (z["u"] == c.u.to_numpy()).all() and (z["book"] == c.book.to_numpy()).all()
    for n in ("efall", "eflast"):
        c[n] = z[n]
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first").astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")

    # 결측과 상위 100 순서 일치 점검, 기존 eall 결측 후보의 변별력
    print(f"fold{k} efull 끝, 열 {c.shape[1]}개, 결측 efall {c.efall.isna().mean():.4f}, eflast {c.eflast.isna().mean():.4f}", flush=True)
    for old, new in (("ease_all", "efall"), ("ease", "eflast")):
        m = c[old].notna()
        d = c.loc[m, ["u", old, new]]
        r_old = d.groupby("u")[old].rank(ascending=False, method="first")
        r_new = d.groupby("u")[new].rank(ascending=False, method="first")
        same = (r_old == r_new).groupby(d.u).all()
        print(f"  {old} 값이 있는 행 {m.mean():.4f}, 그 행에서 {old}와 {new} 순서가 같은 사용자 비율 {same.mean():.4f}, "
              f"순위가 같은 행 비율 {(r_old == r_new).mean():.4f}", flush=True)
    miss = c.ease_all.isna()
    lab = c.label == 1
    print(f"  ease_all 결측 후보의 efall_rank 중앙값: 정답 {c.efall_rank[miss & lab].median():.1f}, "
          f"오답 {c.efall_rank[miss & ~lab].median():.1f}, 정답이 이 무리에 있는 사용자 비율 "
          f"{(miss & lab).sum() / c.u.nunique():.4f}", flush=True)


def cefull(out, k):
    """후보 전체 CEASE 원점수 묶음. experiments/cease.py full이 같은 행 순서로 낸
    out/cefull{k}.npz의 원점수와 사용자 안 후보 순위(1이 가장 높음)를 붙인다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["cefull"] if x in c])
    z = np.load(out / f"cefull{k}.npz")
    assert (z["u"] == c.u.to_numpy()).all() and (z["book"] == c.book.to_numpy()).all()
    for n in ("cefall", "ceflast"):
        c[n] = z[n]
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first").astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} cefull 끝, 열 {c.shape[1]}개, 결측 cefall {c.cefall.isna().mean():.4f}, ceflast {c.ceflast.isna().mean():.4f}, "
          f"정답 행 순위 중앙값 cefall {c.cefall_rank[lab].median():.1f}, efall {c.efall_rank[lab].median():.1f}, "
          f"ceflast {c.ceflast_rank[lab].median():.1f}, eflast {c.eflast_rank[lab].median():.1f}", flush=True)


def a2full(out, k):
    """후보 전체 A2 확률 묶음. experiments/sasrec_tune.py full이 같은 행 순서로 낸 seed 0-2 log-softmax를
    확률로 바꿔 평균한 fa2와 사용자 안 순위, 같은 값을 sas14가 결측이 아닌 행에만 둔 fa2s와 그 행 안 순위를 붙인다.
    A2FULL_DIR(results/ 아래, 기본 sasrec_tune)는 표본 실행용이다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["a2full"] + GROUPS["a2fs"] if x in c])
    p = np.zeros(len(c))
    for sfx in SEEDS:
        z = np.load(R / os.environ.get("A2FULL_DIR", "sasrec_tune") / f"a2full{k}{sfx}.npz")
        assert (z["u"] == c.u.to_numpy()).all() and (z["book"] == c.book.to_numpy()).all()
        p += np.exp(z["lp"].astype(np.float64)) / len(SEEDS)
    c["fa2"] = p.astype(np.float32)
    c["fa2_rank"] = c.groupby("u")["fa2"].rank(ascending=False, method="first").astype(np.float32)
    m = c.sas14.notna()
    c["fa2s"] = c.fa2.where(m)
    c["fa2s_rank"] = c.groupby("u")["fa2s"].rank(ascending=False, method="first").astype(np.float32)
    # fold 다섯을 동시에 붙이며 임시 파일을 쓰면 디스크가 모자라 efull처럼 제자리에 쓴다
    c.to_pickle(out / f"cand{k}.pkl")

    # 결측(예상 밖 갈래), sas14 값이 있는 행의 순위 일치, sas14 결측 후보의 변별력
    lab = c.label == 1
    d = c.loc[m, ["u", "sas14", "fa2"]]
    same = d.groupby("u")["sas14"].rank(ascending=False, method="first") == d.groupby("u")["fa2"].rank(ascending=False, method="first")
    print(f"fold{k} a2full 끝, 열 {c.shape[1]}개, 결측 fa2 {c.fa2.isna().mean():.4f}, sas14 값이 있는 행 {m.mean():.4f}, "
          f"그 행에서 sas14와 fa2 순위가 같은 행 비율 {same.mean():.4f}", flush=True)
    print(f"  sas14 결측 후보의 fa2_rank 중앙값: 정답 {c.fa2_rank[~m & lab].median():.1f}, 오답 {c.fa2_rank[~m & ~lab].median():.1f}, "
          f"정답이 이 무리에 있는 사용자 비율 {(~m & lab).sum() / c.u.nunique():.4f}", flush=True)


def cfull(out, k):
    """후보 전체 RP3beta, ItemKNN, transition 원점수 묶음. 지금 rp3, iknn, e036 열과 같은 설정의
    점수를 상위 100에서 자르지 않고 후보 표 모든 행에 붙이고(닿지 않는 후보는 0), 사용자 안 후보 순위(1이 가장 높음)를 더한다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["cfull"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    order = np.argsort(u, kind="stable")
    bounds = np.searchsorted(u[order], np.arange(len(users) + 1))
    Xu = user_vec(hist, users)
    bs = int(os.environ.get("BS", "2048"))
    for n, fn in (("frp3", rp3beta), ("fiknn", itemknn)):
        W, v = fn(hist), np.zeros(len(c), np.float32)
        for s in range(0, len(users), bs):
            e = min(s + bs, len(users))
            rows = order[bounds[s]:bounds[e]]
            v[rows] = (Xu[s:e] @ W).toarray()[u[rows] - s, b[rows]]
        c[n] = v
        print(f"fold{k} {n} 끝", flush=True)
    tots, _ = two_hop_scores(hist, users)
    v = np.zeros(len(c), np.float32)
    for i, tot in enumerate(tots):
        rows = order[bounds[i]:bounds[i + 1]]
        v[rows] = [tot.get(x, 0.0) for x in b[rows]]
    c["fe036"] = v
    for n in ("frp3", "fiknn", "fe036"):
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first").astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")

    # 결측과 상위 100 순위 일치 점검, 기존 열 결측 후보의 변별력과 0 비율
    print(f"fold{k} cfull 끝, 열 {c.shape[1]}개, 결측 " + ", ".join(f"{n} {c[n].isna().mean():.4f}" for n in ("frp3", "fiknn", "fe036")), flush=True)
    lab = c.label == 1
    for old, new in (("rp3", "frp3"), ("iknn", "fiknn"), ("e036", "fe036")):
        m = c[old].notna()
        d = c.loc[m, ["u", old, new]]
        same = d.groupby("u")[old].rank(ascending=False, method="first") == d.groupby("u")[new].rank(ascending=False, method="first")
        r = c[new + "_rank"]
        print(f"  {old} 값이 있는 행 {m.mean():.4f}, 그 행에서 {old}와 {new} 순위가 같은 행 비율 {same.mean():.4f}", flush=True)
        print(f"  {old} 결측 후보의 {new}_rank 중앙값: 정답 {r[~m & lab].median():.1f}, 오답 {r[~m & ~lab].median():.1f}, "
              f"정답이 이 무리에 있는 사용자 비율 {(~m & lab).sum() / c.u.nunique():.4f}, 이 무리에서 {new}가 0인 비율: "
              f"정답 {(c[new][~m & lab] == 0).mean():.4f}, 전체 {(c[new][~m] == 0).mean():.4f}", flush=True)


def cfullt(out, k):
    """cfull의 RP3beta, ItemKNN을 fold5 격자로 고른 값(experiments/cf_blend.py grid의 best.json)으로 다시 낸 frp3t, fiknnt와
    γ 1 2-hop transition fe036g1, EASE λ 500 전체 이력 efall2(experiments/ease_var.py full LAM=500)를 원점수와 사용자 안 순위로
    붙인다. CF_BEST로 best.json을 바꾸고, CFT_DRY=1이면 후보 표를 쓰지 않고 분포만 낸다."""
    best = json.load(open(os.environ.get("CF_BEST", "results/cf_grid/best.json")))
    c = pd.read_pickle(out / f"cand{k}.pkl")
    new = [x for x in GROUPS["cfullt"] + GROUPS["cfx"] if x not in GROUPS["cfull"]]
    c = c.drop(columns=[x for x in new if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    order = np.argsort(u, kind="stable")
    bounds = np.searchsorted(u[order], np.arange(len(users) + 1))
    Xu = user_vec(hist, users)
    bs = int(os.environ.get("BS", "2048"))
    for n, fn, p in (("frp3t", rp3beta, best["rp3"]), ("fiknnt", itemknn, best["iknn"])):
        W, v = fn(hist, **p), np.zeros(len(c), np.float32)
        for s in range(0, len(users), bs):
            e = min(s + bs, len(users))
            rows = order[bounds[s]:bounds[e]]
            v[rows] = (Xu[s:e] @ W).toarray()[u[rows] - s, b[rows]]
        c[n] = v
        print(f"fold{k} {n} {p} 끝", flush=True)
    tots, _ = two_hop_scores(hist, users, gamma=1.0)
    v = np.zeros(len(c), np.float32)
    for i, tot in enumerate(tots):
        rows = order[bounds[i]:bounds[i + 1]]
        v[rows] = [tot.get(x, 0.0) for x in b[rows]]
    c["fe036g1"] = v
    z = np.load(out / os.environ.get("EF2", f"efull{k}_l500.npz"))
    assert (z["u"] == u).all() and (z["book"] == b).all()
    c["efall2"] = z["efall"]
    for n in ("frp3t", "fiknnt", "fe036g1", "efall2"):
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first").astype(np.float32)
    lab = c.label == 1
    print(f"fold{k} cfullt 끝, 열 {c.shape[1]}개", flush=True)
    for old, n in (("frp3", "frp3t"), ("fiknn", "fiknnt"), ("fe036", "fe036g1"), ("efall", "efall2")):
        same = (c[old + "_rank"] == c[n + "_rank"]).mean()
        print(f"  {n}: 결측 {c[n].isna().mean():.4f}, 0 비율 {(c[n] == 0).mean():.4f}, {old}와 순위가 같은 행 {same:.4f}, "
              f"정답 행 순위 중앙값 {c[n + '_rank'][lab].median():.1f}(이전 {c[old + '_rank'][lab].median():.1f})", flush=True)
    if os.environ.get("CFT_DRY") != "1":
        # 공유 디스크 여유가 후보 표 한 장보다 작아 표를 다시 쓰지 않고 새 열만 따로 쓴다. fit의 read_cand가 표에 없는 열을 여기서 붙인다
        c[["u", "book"] + new].to_pickle(out / f"cand{k}_side_cfullt.pkl")


CSLS_W = (Path("results/pair_emb/csls_raw_W10.npz"), Path("results/pair_emb/csls_raw_Wbig.npz"))


def csls(out, k):
    """범용 텍스트 CSLS 이웃 점수 묶음. experiments/hub_emb.py save가 저장한 이웃 행렬
    (K 10, 큰 K)로 끝 20권 1/j 합과 사용자 안 후보 순위(1이 가장 높음), 마지막 책 점수(K 10)를 후보 표 모든 행에 붙인다(닿지 않는 후보는 0)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["csls"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    order = np.argsort(u, kind="stable")
    bounds = np.searchsorted(u[order], np.arange(len(users) + 1))
    Xu = user_vec(hist, users)
    real = user_seqs(reverse_tie_blocks(hist))
    lb = np.array([real[x][-1] for x in users])
    W10, Wb = (sp.load_npz(x).tocsr() for x in CSLS_W)
    bs = int(os.environ.get("BS", "2048"))
    for n, W in (("fcs10", W10), ("fcsb", Wb)):
        v = np.zeros(len(c), np.float32)
        for s in range(0, len(users), bs):
            e = min(s + bs, len(users))
            rows = order[bounds[s]:bounds[e]]
            v[rows] = (Xu[s:e] @ W).toarray()[u[rows] - s, b[rows]]
        c[n] = v
    c["fcs10_last"] = np.asarray(W10[lb[u], b]).ravel().astype(np.float32)
    for n in ("fcs10", "fcsb"):
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first").astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} csls 끝, 열 {c.shape[1]}개, 결측 " + ", ".join(f"{n} {c[n].isna().mean():.4f}" for n in GROUPS["csls"]), flush=True)
    for n in ("fcs10", "fcsb", "fcs10_last"):
        print(f"  {n}: 0이 아닌 행 {(c[n] > 0).mean():.4f}, 정답 행 중 {(c[n][lab] > 0).mean():.4f}", flush=True)


# 다중 출발점 합의 묶음. 출발 책은 끝 MH_LAST권, 닿는 수의 최근 창은 MH_RECENT권, transition 다음 책 표 상위 수
MH_LAST, MH_RECENT, MH_TR_TOP = 20, 5, 100


def _keyed(M):
    """csr 행렬의 (행 x N_ITEMS + 열) 정렬 키와 값"""
    M = M.tocsr()
    M.sum_duplicates()
    M.sort_indices()
    keys = np.repeat(np.arange(M.shape[0], dtype=np.int64), np.diff(M.indptr)) * N_ITEMS + M.indices
    return keys, M.data.astype(np.float32)


def _gather(table, q, b):
    """(q, b) 칸 값. q가 -1이거나 없는 칸은 0"""
    keys, vals = table
    key = np.where(q >= 0, q, 0).astype(np.int64) * N_ITEMS + b
    i = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
    return np.where((q >= 0) & (keys[i] == key), vals[i], 0).astype(np.float32)


def next_table(hist):
    """1-hop transition 다음 책 표: 연속 기록 쌍 a 다음 b의 조건부 비율 상위 MH_TR_TOP개"""
    a, b = seq_pairs(reverse_tie_blocks(hist))
    d = pd.DataFrame({"a": a, "b": b}).value_counts().rename("n").reset_index()
    d["p"] = d.n / d.groupby("a").n.transform("sum")
    d = d.sort_values(["a", "p"], ascending=[True, False])
    d = d[d.groupby("a").cumcount() < MH_TR_TOP]
    return sp.csr_matrix((d.p.to_numpy(np.float32), (d.a.to_numpy(), d.b.to_numpy())), shape=(N_ITEMS, N_ITEMS))


def mhit(out, k):
    """다중 출발점 합의 묶음 mhit과 공동 독자 수 분포 묶음 coc. 끝 MH_LAST권 출발 책
    q_j(j=1이 가장 최근)마다 이웃 표(RP3beta, ItemKNN, transition 다음 책 표)의 후보 값 W(q_j, c)를 모아 닿는 출발 책 수, 1/j, √d_q,
    같은 가중의 multi-hit booster (Σ √(w W))², 가장 큰 출발 몫을 내고, 공동 독자 수 c(q_j, c)와 q_j 독자 수 정규화 판의 max, min,
    mean, median, 이력 고유 첫 저자 비율을 붙인다(Pixie, WWW 2018)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["mhit"] + GROUPS["coc"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    real = user_seqs(reverse_tie_blocks(hist))
    Q = np.full((len(users), MH_LAST), -1, np.int64)
    for i, x in enumerate(users):
        s = real[x][-MH_LAST:][::-1]
        Q[i, :len(s)] = s
    X = binary(hist)
    deg = np.asarray(X.sum(0)).ravel().astype(np.float32)
    qr = Q[u]
    has = qr >= 0
    dq = np.where(has, deg[np.maximum(qr, 0)], 0)
    wj = (1 / np.arange(1, MH_LAST + 1)).astype(np.float32)
    lab = c.label == 1
    for name, W in (("rp3", rp3beta(hist)), ("iknn", itemknn(hist)), ("tr", next_table(hist))):
        t = _keyed(W)
        V = np.stack([_gather(t, qr[:, j], b) for j in range(MH_LAST)], 1)
        a = V * wj
        tot = a.sum(1)
        c[f"mh_{name}_n"] = (V > 0).sum(1).astype(np.int8)
        c[f"mh_{name}_n5"] = (V[:, :MH_RECENT] > 0).sum(1).astype(np.int8)
        c[f"mh_{name}_boost"] = np.square(np.sqrt(a).sum(1)).astype(np.float32)
        c[f"mh_{name}_boostp"] = np.square(np.sqrt(V * np.sqrt(dq)).sum(1)).astype(np.float32)
        c[f"mh_{name}_boostu"] = np.square(np.sqrt(V).sum(1)).astype(np.float32)
        c[f"mh_{name}_top"] = np.divide(a.max(1), tot, out=np.zeros_like(tot), where=tot > 0).astype(np.float32)
        print(f"fold{k} mhit {name} 끝: 닿는 출발 책이 있는 행 {(c[f'mh_{name}_n'] > 0).mean():.4f}, 정답 행 중 "
              f"{(c[f'mh_{name}_n'][lab] > 0).mean():.4f}, 출발 책 수 평균 정답 {c[f'mh_{name}_n'][lab].mean():.2f}, "
              f"전체 {c[f'mh_{name}_n'].mean():.2f}", flush=True)
        # 1/j 가중 합이 cfull의 같은 표 점수와 같은지
        if name in ("rp3", "iknn"):
            ref = c[f"f{name}"].to_numpy()
            pos = ref > 0
            ok = np.abs(tot[pos] - ref[pos]) <= 1e-3 * ref[pos]
            print(f"  합 대조: f{name} > 0 행 {pos.mean():.4f} 중 상대 오차 0.001 안 {ok.mean():.4f}, "
                  f"f{name} = 0 행 중 합도 0 {(tot[~pos] == 0).mean():.4f}", flush=True)
        del V, a
    C = (X.T @ X).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    t = _keyed(C)
    del C
    V = np.stack([_gather(t, qr[:, j], b) for j in range(MH_LAST)], 1)
    del t
    for p, M in (("co", V), ("con", V / np.maximum(dq, 1))):
        M = np.where(has, M, np.nan)
        c[f"{p}_max"], c[f"{p}_min"] = np.nanmax(M, 1).astype(np.float32), np.nanmin(M, 1).astype(np.float32)
        c[f"{p}_mean"], c[f"{p}_med"] = np.nanmean(M, 1).astype(np.float32), np.nanmedian(M, 1).astype(np.float32)
    auth = load_books().author.map(first_author).to_numpy()
    h = pd.DataFrame({"u": hist.user_id.to_numpy(), "a": auth[hist.book_id.to_numpy()]})
    g = h.groupby("u").a
    uniq = (g.nunique() / g.size()).reindex(users).to_numpy(np.float32)
    c["u_auth_uniq"] = uniq[u]
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} mhit 끝, 열 {c.shape[1]}개, 결측 " + ", ".join(f"{n} {c[n].isna().mean():.4f}" for n in GROUPS["coc"]), flush=True)
    for n in ("co_max", "con_max", "co_mean"):
        print(f"  {n}: 0보다 큰 행 {(c[n] > 0).mean():.4f}, 정답 행 중 {(c[n][lab] > 0).mean():.4f}, 중앙값 정답 {c[n][lab].median():.3f}, "
              f"오답 {c[n][~lab].median():.3f}", flush=True)


def ctail(out, k):
    """꼬리 책 동시기 이웃 묶음. experiments/tail_nbr.py grid가 고른 판(select.json)으로
    fold 입력 이력의 이웃 그래프를 만들어 후보 행마다 ct_score, ct_max, ct_n, ct_post, ct_new와 ct_score의 사용자 안 순위
    (점수 0이면 결측)를 붙인다."""
    import json
    from experiments.tail_nbr import R as TR, cand_cols
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["ctail"] if x in c])
    cfg = json.load(open(TR / "select.json", encoding="utf-8"))["chosen"]
    print(f"fold{k} ctail 판 {cfg}", flush=True)
    cols = cand_cols(k, np.load(out / f"y{k}.npz")["users"], cfg, c.u.to_numpy().astype(np.int64), c.book.to_numpy().astype(np.int64))
    for n, v in cols.items():
        c[n] = v
    c["ct_rank"] = c.ct_score.where(c.ct_score > 0).groupby(c.u).rank(ascending=False, method="first").astype(np.float32)
    lp_report(c, out, k, "ctail")


def ical(out, k):
    """아이템별 점수 보정 묶음. experiments/item_calib.py select가 고른 무리와 축소 강도로
    학습 fold 3, 4, 6 중 k가 아닌 fold의 참조 행에서 후보 전환율, fold당 정답 수, sas14, blend, efall 정답 순위 분포 안 백분위와
    log 순위 차를 붙인다."""
    from experiments.item_calib import cand_cols
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["ical"] if x in c])
    for n, v in cand_cols(k, np.load(out / f"y{k}.npz")["users"], c).items():
        c[n] = v
    lab = c.label == 1
    print(f"fold{k} ical 끝, 열 {c.shape[1]}개", flush=True)
    for n in GROUPS["ical"]:
        x = c[n]
        print(f"  {n}: 결측 {x.isna().mean():.4f}, 정답 행 평균 {x[lab].mean():.4g}, 전체 평균 {x.mean():.4g}, "
              f"정답 행 중앙값 {x[lab].median():.4g}, 전체 중앙값 {x.median():.4g}", flush=True)
    if os.environ.get("LP_DRY") != "1":
        c.to_pickle(out / f"cand{k}.pkl")


def dense_rank(v):
    """값의 밀집 순위(1부터, 같은 값은 같은 순위). 결측은 0이고, 둘째 값은 순위 경계를 찾는 정렬된 고유값이다."""
    ok = ~np.isnan(v)
    uq = np.unique(v[ok])
    r = np.zeros(len(v), np.int64)
    r[ok] = np.searchsorted(uq, v[ok]) + 1
    return r, uq


def author_order_rank(cand, read, catalog, ref, m, n_auth, latest=False):
    """저자 안 출간 순서 순위. 배열은 모두 (사용자, 저자, 순위) 정수이고 순위 0은 순서를 모르는 책이다.
    cand는 후보 행, read는 이력 책(사용자마다 한 번), catalog는 catalog 책(저자, 순위), ref는 후보 행의 기준 순위, n_auth는 저자 코드 수다.
    latest가 아니면 기준보다 뒤인 안 읽은 책 중 후보의 출간순 순위(1이 기준 바로 다음)와 그런 책 수를, latest면 안 읽은 책 중
    최신순 순위를 낸다. 후보가 기준보다 뒤가 아니거나 순위를 모르면 결측이다."""
    cu, ca, cr = cand
    am = m * n_auth
    cat = np.sort(catalog[0] * m + catalog[1])
    rd = np.sort(read[0].astype(np.int64) * am + read[1] * m + read[2])

    def between(a, lo, hi, u=None):
        """(lo, hi) 사이 순위의 catalog 책 수에서 그 사용자가 읽은 책 수를 뺀다."""
        n = np.searchsorted(cat, a * m + hi, "left") - np.searchsorted(cat, a * m + lo, "right")
        base = cu.astype(np.int64) * am + a * m
        return n - (np.searchsorted(rd, base + hi, "left") - np.searchsorted(rd, base + lo, "right"))

    if latest:
        rank = 1 + between(ca, cr, m)
        return np.where(cr > 0, rank, np.nan), None
    rank = 1 + between(ca, ref, cr)
    after = between(ca, ref, m)
    ok = (cr > ref) & (cr > 0) & (ref >= 0)
    return np.where(ok, rank, np.nan), np.where(ref >= 0, after, np.nan)


ANEXT_FRESH = 365  # 신간 성향의 출간 뒤 일수 경계


def anext(out, k):
    """이력 저자의 다음 출간작 묶음. 후보 첫 저자 안에서 사용자가 그 저자를 마지막으로 읽은 책보다
    출간일이 뒤인 안 읽은 책의 출간순 순위와 그 수(시리즈 밖, 시점 기준, 최신순, 판본 묶음, 출간일 대체, Goodreads ID, 아무 author ID 판),
    저자 안 이어 읽기 비율(책 쪽, 사용자 쪽), 이력의 같은 저자 책과 출판사가 같은지, 신간 성향과 그 곱을 붙인다.
    ANEXT_DRY=1이면 후보 표를 쓰지 않고 결측 비율만 낸다(표본 실행)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["anext"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    day = 86400.0
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    ht = h[h.u.notna()].astype({"u": np.int64})
    hu, hb, hts = ht.u.to_numpy(), ht.book_id.to_numpy(), ht.ts.to_numpy()
    u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy()

    fa = codes(bk.author.map(first_author))
    ps = bk.title.map(parse_series)
    sk = codes(ps.map(lambda x: x[0] if x else None))
    ed = codes(bk.title.map(lambda t: norm(re.sub(r"\s*\([^()]*\)\s*$", "", t))) + "|" + bk.author.map(first_author))
    pubc = codes(bk.publisher)
    pub = bk.pub_ts.to_numpy()
    mm = bk.image_url.str.extract(r"/books/(\d+)[a-z]/(\d+)\.")
    upl = pd.to_numeric(mm[0]).to_numpy(dtype=np.float64)
    gid = pd.to_numeric(mm[1]).to_numpy(dtype=np.float64)

    # 사용자, 첫 저자마다 마지막으로 읽은 책(이력 순서)과 마지막으로 읽은 시각
    last = pd.DataFrame({"u": hu, "a": fa[hb], "b": hb, "t": hts})
    last = last[last.a >= 0].groupby(["u", "a"]).agg(b=("b", "last"), t=("t", "max"))
    na = fa.max() + 2
    lk = last.index.get_level_values(0).to_numpy() * na + last.index.get_level_values(1).to_numpy()
    ck = u * na + fa[b]
    li = np.searchsorted(lk, ck)
    li = np.minimum(li, len(lk) - 1)
    has = (fa[b] >= 0) & (lk[li] == ck)
    lb, lt = last.b.to_numpy()[li], last.t.to_numpy()[li]

    def order_cols(v, books_ok, work=None, with_n=False, name="an_rank", excl=None):
        """순서 값 v로 매긴 기준 뒤 출간순 순위. books_ok는 순위 대상 catalog 책, work는 판본 묶음 코드,
        excl은 사용자마다 순위에서 뺄 책(사용자 위치, 책)이다. 뺄 책은 읽은 책처럼 세지 않고 그 책이 후보면 결측이다."""
        if work is not None:  # 작품 첫 출간일을 작품의 모든 판본에 준다
            wv = pd.Series(v).groupby(work).transform("min").to_numpy()
            v = np.where(work >= 0, wv, v)
        r, _ = dense_rank(v)
        m = int(r.max()) + 2
        keep = books_ok & (r > 0) & (fa >= 0)
        if work is not None:  # catalog와 이력에서 작품마다 한 번만 센다
            first = ~pd.Series(work).duplicated().to_numpy() | (work < 0)
            keep &= first
            rep_b = pd.Series(np.arange(len(work))).groupby(work).transform("first").to_numpy()
            rep_b = np.where(work >= 0, rep_b, np.arange(len(work)))
            rb = rep_b[hb]
        else:
            rb = hb
        cat = (fa[keep].astype(np.int64), r[keep])
        rmask = keep[rb]
        rd = pd.DataFrame({"u": hu[rmask], "a": fa[rb][rmask], "r": r[rb][rmask], "b": rb[rmask]})
        if excl is not None:
            xm = keep[excl[1]]
            rd = pd.concat([rd, pd.DataFrame({"u": excl[0][xm], "a": fa[excl[1][xm]], "r": r[excl[1][xm]], "b": excl[1][xm]})])
        rd = rd.drop_duplicates(["u", "b"])
        read = (rd.u.to_numpy(), rd.a.to_numpy().astype(np.int64), rd.r.to_numpy())
        ref = np.where(has, r[lb], -1)
        if work is not None:
            ref = np.where(has, r[rep_b[lb]], -1)
        # 마지막으로 읽은 책의 순서를 모르면 그 저자 읽은 책 중 가장 뒤 순위를 기준으로 둔다
        mx = rd.groupby(["u", "a"]).r.max()
        mk = mx.index.get_level_values(0).to_numpy() * na + mx.index.get_level_values(1).to_numpy()
        mi = np.minimum(np.searchsorted(mk, ck), max(len(mk) - 1, 0))
        alt = np.where((len(mk) > 0) & (mk[mi] == ck), mx.to_numpy()[mi], -1) if len(mk) else np.full(len(ck), -1)
        ref = np.where(has & (ref <= 0), alt, ref)
        cr = np.where(books_ok[b], r[b], 0)
        if excl is not None:
            cr = np.where(np.isin(u * nb + b, excl[0].astype(np.int64) * nb + excl[1]), 0, cr)
        rank, after = author_order_rank((u, fa[b].astype(np.int64), cr), read, cat, ref, m, na)
        c[name] = rank.astype(np.float32)
        if with_n:
            c["an_n"] = after.astype(np.float32)
        return r, m, read, cat

    nb = len(bk)
    allb = np.ones(len(bk), bool)
    r_pub, m_pub, read_pub, cat_pub = order_cols(pub, allb, with_n=True)  # D1
    # D5 시리즈 밖: 사용자가 읽은 시리즈에 든 책을 그 사용자의 순위에서 뺀다. 시리즈 키는 trans, cmp 묶음과 같은 제목 regex 키이고
    # LLM 키는 lser 묶음이 따로 준다
    us_ = pd.DataFrame({"u": hu, "s": sk[hb]})
    us_ = us_[us_.s >= 0].drop_duplicates()
    sb = pd.DataFrame({"s": sk, "b": np.arange(len(bk))})
    sb = sb[sb.s >= 0]
    ex = us_.merge(sb, on="s")
    order_cols(pub, allb, name="an_rank_ns", excl=(ex.u.to_numpy(), ex.b.to_numpy()))
    # D2 시점 기준: 출간일이 그 저자를 마지막으로 읽은 시각보다 뒤인 책
    _, uq = dense_rank(pub)
    ref_t = np.where(has, np.searchsorted(uq, lt, "right"), -1)
    cr = r_pub[b]
    rank_t, _ = author_order_rank((u, fa[b].astype(np.int64), cr), read_pub, cat_pub, ref_t, m_pub, na)
    c["an_new_rank"] = rank_t.astype(np.float32)
    # D13 최신순: 안 읽은 저자 책 전체 중 최신 출간부터
    rank_l, _ = author_order_rank((u, fa[b].astype(np.int64), cr), read_pub, cat_pub, None, m_pub, na, latest=True)
    c["an_latest"] = np.where(has, rank_l, np.nan).astype(np.float32)
    order_cols(pub, allb, work=ed, name="an_rank_ed")  # D6 판본 묶기
    order_cols(np.where(np.isnan(pub), upl, pub), allb, name="an_rank_fill")  # D7 업로드 시각 대체
    order_cols(gid, allb, name="an_gid_rank")  # D16 출간일 대신 Goodreads ID로 매긴 순서

    # D8 아무 author ID: 후보의 author ID마다 같은 계산을 하고 가장 작은 순위를 둔다
    ids = bk.author.astype(str).str.split("|")
    ba = pd.DataFrame({"b": np.repeat(np.arange(len(bk)), ids.str.len()), "aid": np.concatenate(ids.to_numpy())})
    ba["a"] = codes(ba.aid)
    ba = ba.drop_duplicates(["b", "a"])
    rp = r_pub
    hx = pd.DataFrame({"u": hu, "b": hb, "t": hts, "o": np.arange(len(hu))}).merge(ba[["b", "a"]], on="b").sort_values("o")
    lastx = hx.groupby(["u", "a"]).agg(b=("b", "last"))
    nax = ba.a.max() + 2
    lkx = lastx.index.get_level_values(0).to_numpy() * nax + lastx.index.get_level_values(1).to_numpy()
    cx = pd.DataFrame({"row": np.arange(len(c)), "b": b, "u": u}).merge(ba[["b", "a"]], on="b")
    ckx = cx.u.to_numpy() * nax + cx.a.to_numpy()
    lix = np.minimum(np.searchsorted(lkx, ckx), len(lkx) - 1)
    hasx = lkx[lix] == ckx
    cx, ckx, lix = cx[hasx], ckx[hasx], lix[hasx]
    keepx = rp[ba.b.to_numpy()] > 0
    catx = (ba.a.to_numpy()[keepx].astype(np.int64), rp[ba.b.to_numpy()][keepx])
    hxr = hx[rp[hx.b.to_numpy()] > 0].drop_duplicates(["u", "b", "a"])
    readx = (hxr.u.to_numpy(), hxr.a.to_numpy().astype(np.int64), rp[hxr.b.to_numpy()])
    refx = rp[lastx.b.to_numpy()[lix]]
    rankx, _ = author_order_rank((cx.u.to_numpy(), cx.a.to_numpy().astype(np.int64), rp[cx.b.to_numpy()]), readx, catx,
                                 np.where(refx > 0, refx, -1), m_pub, nax)
    best = pd.Series(rankx).groupby(cx.row.to_numpy()).min()
    c["an_any_rank"] = np.nan
    c.loc[best.index.to_numpy(), "an_any_rank"] = best.to_numpy()
    c["an_any_rank"] = c.an_any_rank.astype(np.float32)

    # D17 이력의 같은 첫 저자 책과 출판사가 같은지
    hk = np.unique(hu.astype(np.int64) * (na * (pubc.max() + 2)) + fa[hb].astype(np.int64) * (pubc.max() + 2) + pubc[hb] + 1)
    key = u * (na * (pubc.max() + 2)) + fa[b].astype(np.int64) * (pubc.max() + 2) + pubc[b] + 1
    c["an_pub_same"] = np.where(has & (pubc[b] >= 0), np.isin(key, hk), np.nan).astype(np.float32)

    # D14 저자 이어 읽기: 저자 안 출간순 바로 앞 책 독자 중 이 책도 읽은 비율(책 쪽, 모든 사용자 이력)
    okb = (r_pub > 0) & (fa >= 0)
    ob = np.flatnonzero(okb)
    ob = ob[np.lexsort((ob, r_pub[ob], fa[ob]))]
    pred = np.full(nb, -1)
    same = fa[ob[1:]] == fa[ob[:-1]]
    pred[ob[1:][same]] = ob[:-1][same]
    succ = np.full(nb, -1)
    succ[ob[:-1][same]] = ob[1:][same]
    allu, allb_h = h.user_id.to_numpy().astype(np.int64), h.book_id.to_numpy()
    uk = np.unique(allu * nb + allb_h)
    sx = succ[allb_h]
    hit = (sx >= 0) & np.isin(allu * nb + np.maximum(sx, 0), uk)
    both = np.bincount(sx[hit], minlength=nb)
    vc = np.bincount(allb_h, minlength=nb)
    pv = np.where(pred >= 0, vc[np.maximum(pred, 0)], 0)
    cont = np.where(pv > 0, both / np.maximum(pv, 1), np.nan)
    c["an_cont"] = cont[b].astype(np.float32)
    # 사용자 쪽: 이력에서 같은 첫 저자 책이 이어질 때 다음 책이 저자 안 출간순 다음 책인 비율
    same_u = (hu[1:] == hu[:-1]) & (fa[hb[1:]] == fa[hb[:-1]]) & (fa[hb[1:]] >= 0) & (succ[hb[:-1]] >= 0)
    step = (hb[1:] == succ[hb[:-1]])
    us = pd.DataFrame({"u": hu[1:][same_u], "s": step[same_u]}).groupby("u").s.mean()
    c["an_ustep"] = us.reindex(range(len(users))).to_numpy()[u].astype(np.float32)

    # D18 신간 성향: 이력 중 출간 ANEXT_FRESH일 이내에 읽은 비율과, 후보의 사용자 시점 출간 뒤 경과(log 일)와의 곱
    age_h = (hts - pub[hb]) / day
    fr = pd.DataFrame({"u": hu, "f": age_h <= ANEXT_FRESH})[~np.isnan(age_h)].groupby("u").f.mean()
    fresh = fr.reindex(range(len(users))).to_numpy()
    last_ts = pd.Series(hts).groupby(hu).max().reindex(range(len(users))).to_numpy()
    c["an_fresh_u"] = fresh[u].astype(np.float32)
    c["an_fresh_x"] = (fresh[u] * np.log1p(np.clip((last_ts[u] - pub[b]) / day, 0, None))).astype(np.float32)

    lab = c.label == 1
    print(f"fold{k} anext 끝, 열 {c.shape[1]}개", flush=True)
    for n in GROUPS["anext"]:
        print(f"  {n}: 값 있는 행 {c[n].notna().mean():.4f}, 정답 행 중 {c[n][lab].notna().mean():.4f}, "
              f"정답 행 평균 {c[n][lab].mean():.3f}, 전체 평균 {c[n].mean():.3f}", flush=True)
    if os.environ.get("ANEXT_DRY") != "1":
        c.to_pickle(out / f"cand{k}.pkl")


# 탐색 전이를 더하는 이력 끝 권수(1/j 가중, transition 모델과 같다)
XT_LAST = 20


def serpath(out, k):
    """같은 시리즈 독서 경로, 새 시리즈 입문 빈도, 탐색 전이, 새 시리즈 진입 성향 묶음.
    모두 fold k 입력 이력(leave_last_out)만 센다. 시리즈 키는 regex 키에 LLM 키를 채운 attr_table 키다.
    sp: 사용자가 읽은 그 시리즈 최대 권 m에서 다른 독자가 다음에 고른 같은 시리즈 책의 비율(시리즈, m 조건), 그 표본 수, 사용자 안 순위
    ent: 이력 밖 시리즈 후보에서 그 시리즈를 처음 읽은 독자 가운데 이 책으로 시작한 비율, 그 시리즈 입문 독자 수, 사용자 안 순위
    xt: 새 첫 저자이면서 이력 밖 시리즈(키 없으면 새 첫 저자만)인 책으로 넘어간 전이만 센 점수. 마지막 책 출발, 끝 20권 1/j 가중 합, 도착 비율
    ue: 새 시리즈를 그 catalog 최소 권으로 시작한 비율, 진입한 시리즈 수, 마지막 진입 뒤 기록 수와 일수, 읽다 만 시리즈 수
    SERPATH_DRY=1이면 후보 표를 쓰지 않고 분포만 낸다(표본 실행)."""
    from experiments.sasrec_tune import attr_table

    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["serpath"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    n = len(users)
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books().sort_values("book_id").reset_index(drop=True)
    key, vol = attr_table(keys_only=True)
    sk = codes([x if x is not None and x.rsplit("|", 1)[0] != "" else None for x in key])
    vol = np.asarray(vol, dtype=np.float64)
    fa = codes(bk.author.map(first_author))
    g = pd.Series(vol).groupby(sk)
    minv, ser_max = g.transform("min").to_numpy(), g.max()
    day = 86400.0

    # 이력(같은 시각 묶음은 실제 순서로), 다시 읽기는 첫 기록만
    h = reverse_tie_blocks(hist)
    h = pd.DataFrame({"user": h.user_id.to_numpy(), "b": h.book_id.to_numpy(), "t": h.ts.to_numpy()})
    h = h.drop_duplicates(["user", "b"]).reset_index(drop=True)
    h["s"], h["v"], h["a"] = sk[h.b], vol[h.b], fa[h.b]
    pos = pd.Series(np.arange(n), index=users)
    h["u"] = pos.reindex(h.user).to_numpy()

    # 같은 시리즈 경로: (시리즈, 그때까지 읽은 최대 권 m) 다음에 고른 책
    d = h[h.s >= 0].copy()
    d["m"] = d.groupby(["user", "s"]).v.cummax()
    d["m_prev"] = d.groupby(["user", "s"]).m.shift(1)
    first = d.groupby(["user", "s"]).cumcount() == 0
    nxt = d[~first & d.m_prev.notna()]
    pc = nxt.groupby(["s", "m_prev", "b"]).size().rename("pc").reset_index()
    pt = nxt.groupby(["s", "m_prev"]).size().rename("pt").reset_index()
    # 입문: 시리즈를 처음 읽은 책
    ent = d[first]
    ec = ent.groupby(["s", "b"]).size().rename("ec").reset_index()
    et = ent.groupby("s").size()

    # 사용자(fold 사용자 위치)마다 시리즈별 읽은 최대 권
    du = d[d.u.notna()].astype({"u": np.int64})
    um = du.groupby(["u", "s"]).v.max().rename("mu").reset_index()
    seen = du[["u", "s"]].drop_duplicates()

    u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy()
    cs = sk[b]
    q = pd.DataFrame({"u": u, "s": cs, "b": b})
    q = q.merge(seen.assign(seen=True), on=["u", "s"], how="left").merge(um, on=["u", "s"], how="left")
    q["seen"] = q.seen.fillna(False).astype(bool) & (q.s >= 0).to_numpy()
    q = q.merge(pt.rename(columns={"m_prev": "mu"}), on=["s", "mu"], how="left")
    q = q.merge(pc.rename(columns={"m_prev": "mu"}), on=["s", "mu", "b"], how="left")
    ok_sp = q.seen.to_numpy() & q.pt.notna().to_numpy()
    sp_ratio = np.where(ok_sp, q.pc.fillna(0).to_numpy() / q.pt.to_numpy(), np.nan)
    sp_n = np.where(q.seen.to_numpy(), q.pt.fillna(0).to_numpy(), np.nan)
    q = q.merge(ec, on=["s", "b"], how="left")
    etot = et.reindex(q.s).to_numpy()
    ok_e = (q.s.to_numpy() >= 0) & ~q.seen.to_numpy() & ~np.isnan(etot)
    ent_ratio = np.where(ok_e, q.ec.fillna(0).to_numpy() / np.where(ok_e, etot, 1), np.nan)
    ent_n = np.where((q.s.to_numpy() >= 0) & ~q.seen.to_numpy(), np.nan_to_num(etot), np.nan)
    assert len(q) == len(c)

    def urank(x):
        return pd.Series(x).groupby(u).rank(ascending=False, method="min").to_numpy()

    # 탐색 전이: 새 첫 저자이고 이력 밖 시리즈(키 없으면 새 첫 저자만)인 도착
    new_a = (h.a >= 0) & ~h.duplicated(["user", "a"])
    new_s = (h.s < 0) | ~h.duplicated(["user", "s"])
    prev_b = h.groupby("user").b.shift(1)
    ex = new_a & new_s & prev_b.notna()
    X = sp.csr_matrix((np.ones(int(ex.sum())), (prev_b[ex].astype(np.int64).to_numpy(), h.b[ex].to_numpy())), shape=(N_ITEMS, N_ITEMS))
    out_deg = np.asarray(X.sum(1)).ravel()
    Xn = sp.diags(1 / np.maximum(out_deg, 1)) @ X
    xin = np.asarray(X.sum(0)).ravel() / max(X.sum(), 1)
    hf = h[h.u.notna()].astype({"u": np.int64})
    j = hf.groupby("u").cumcount(ascending=False) + 1
    w = hf[j <= XT_LAST]
    W = sp.csr_matrix((1 / j[j <= XT_LAST].to_numpy(), (w.u.to_numpy(), w.b.to_numpy())), shape=(n, N_ITEMS))
    L = sp.csr_matrix((np.ones((j == 1).sum()), (hf.u[j == 1].to_numpy(), hf.b[j == 1].to_numpy())), shape=(n, N_ITEMS))
    xt_l20 = np.asarray((W @ Xn).tocsr()[u, b]).ravel()
    xt_last = np.asarray((L @ Xn).tocsr()[u, b]).ravel()

    # 새 시리즈 진입 성향(사용자 열)
    hs = hf[hf.s >= 0]
    entry = hs[~hs.duplicated(["u", "s"])]
    is_min = entry.v.to_numpy() == minv[entry.b.to_numpy()]
    ue_min_rate = pd.Series(is_min.astype(float)).groupby(entry.u.to_numpy()).mean().reindex(range(n)).to_numpy()
    ue_n = entry.groupby("u").size().reindex(range(n)).fillna(0).to_numpy()
    hf["i"] = hf.groupby("u").cumcount()
    last_i = hf.groupby("u").i.max().reindex(range(n)).to_numpy()
    last_t = hf.groupby("u").t.max().reindex(range(n)).to_numpy()
    ent_i = hf.loc[entry.index, ["u", "i", "t"]].groupby("u").agg(i=("i", "max"), t=("t", "max")).reindex(range(n))
    ue_gap_n = last_i - ent_i.i.to_numpy()
    ue_gap_d = (last_t - ent_i.t.to_numpy()) / day
    smax = hs.groupby(["u", "s"]).v.max().reset_index()
    smax["open"] = smax.v.to_numpy() < ser_max.reindex(smax.s).to_numpy()
    ue_open = smax.groupby("u").open.sum().reindex(range(n)).fillna(0).to_numpy()

    cols = {"sp_ratio": sp_ratio, "sp_n": sp_n, "sp_rank": urank(sp_ratio), "ent_ratio": ent_ratio, "ent_n": ent_n,
            "ent_rank": urank(ent_ratio), "xt_last": xt_last, "xt_l20": xt_l20, "xt_in": xin[b], "ue_min_rate": ue_min_rate[u],
            "ue_n": ue_n[u], "ue_gap_n": ue_gap_n[u], "ue_gap_d": ue_gap_d[u], "ue_open": ue_open[u]}
    for nm, x in cols.items():
        c[nm] = np.asarray(x, dtype=np.float32)
    lab = c.label == 1
    print(f"fold{k} serpath 끝, 열 {c.shape[1]}개, 탐색 전이 {int(ex.sum()):,}건", flush=True)
    for nm in GROUPS["serpath"]:
        x = c[nm]
        print(f"  {nm}: 값 있는 행 {x.notna().mean():.4f}, 0보다 큰 행 {(x > 0).mean():.4f}, 정답 행 중 {(x[lab] > 0).mean():.4f}, "
              f"정답 행 평균 {x[lab].mean():.4g}, 전체 평균 {x.mean():.4g}", flush=True)
    if os.environ.get("SERPATH_DRY") != "1":
        c.to_pickle(out / f"cand{k}.pkl")


# serpath2에서 최근 독자로 보는 일수(52주)
SP2_DAYS = 364


def serpath2(out, k):
    """독서 경로 묶음 serpath의 변형 열. 모두 fold k 입력 이력(leave_last_out)만 센다.
    sib: 이력 밖 시리즈 후보에, 다른 독자가 어떤 시리즈를 읽은 바로 다음 기록에서 새 시리즈로 들어갈 때 이 책을 고른 비율.
         출발은 책이 아니라 시리즈라 같은 시리즈 다른 권의 전이를 함께 센다. 마지막 책 시리즈, 끝 20권 1/j 가중 합, 그 사용자 안 순위
    sp52, ent52: 최근 52주 기록으로만 센 같은 시리즈 다음 권 비율과 새 시리즈 입문 비율(serpath의 sp, ent와 같은 정의)
    spg: 같은 독자 계열(reader_group) 독자로만 센 같은 시리즈 다음 권 비율
    새 열은 후보 표 대신 cand{k}_side_serpath2.pkl에 쓴다(fit의 read_cand가 붙인다). SERPATH_DRY=1이면 쓰지 않고 분포만 낸다."""
    from experiments.sasrec_tune import attr_table

    c = pd.read_pickle(out / f"cand{k}.pkl")[["u", "book", "label"]]
    users = np.load(out / f"y{k}.npz")["users"]
    n = len(users)
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books().sort_values("book_id").reset_index(drop=True)
    key, vol = attr_table(keys_only=True)
    sk = codes([x if x is not None and x.rsplit("|", 1)[0] != "" else None for x in key])
    vol = np.asarray(vol, dtype=np.float64)
    rg = reader_group(hist, bk)
    day = 86400.0

    # 이력(같은 시각 묶음은 실제 순서로), 다시 읽기는 첫 기록만
    h = reverse_tie_blocks(hist)
    h = pd.DataFrame({"user": h.user_id.to_numpy(), "b": h.book_id.to_numpy(), "t": h.ts.to_numpy()})
    h = h.drop_duplicates(["user", "b"]).reset_index(drop=True)
    h["s"], h["v"] = sk[h.b], vol[h.b]
    h["g"] = pd.Categorical(rg.reindex(h.user), categories=UGROUPS).codes
    h["u"] = pd.Series(np.arange(n), index=users).reindex(h.user).to_numpy()
    h["s_prev"] = h.groupby("user").s.shift(1)
    d = h[h.s >= 0].copy()
    d["m"] = d.groupby(["user", "s"]).v.cummax()
    d["m_prev"] = d.groupby(["user", "s"]).m.shift(1)
    first = d.groupby(["user", "s"]).cumcount() == 0
    nxt, ent = d[~first & d.m_prev.notna()], d[first]
    t0 = hist.ts.max() - SP2_DAYS * day

    # 후보마다 시리즈, 사용자가 읽은 그 시리즈 최대 권, 계열
    u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy()
    du = d[d.u.notna()].astype({"u": np.int64})
    um = du.groupby(["u", "s"]).v.max().rename("m_prev").reset_index()
    seen = du[["u", "s"]].drop_duplicates().assign(seen=True)
    q = pd.DataFrame({"u": u, "s": sk[b], "b": b})
    q = q.merge(seen, on=["u", "s"], how="left").merge(um, on=["u", "s"], how="left")
    q["g"] = pd.Categorical(rg.reindex(users), categories=UGROUPS).codes[u]
    in_s = q.s.to_numpy() >= 0
    old = q.seen.fillna(False).astype(bool).to_numpy() & in_s
    new = in_s & ~old

    def ratio(x, on, ok):
        """on 조건에서 다음 책이 b인 비율과 표본 수. ok가 아닌 후보는 결측"""
        pt = x.groupby(on).size().rename("pt").reset_index()
        pc = x.groupby(on + ["b"]).size().rename("pc").reset_index()
        r = q[on + ["b"]].merge(pt, on=on, how="left").merge(pc, on=on + ["b"], how="left")
        assert len(r) == len(q)
        return np.where(ok, (r.pc.fillna(0) / r.pt).to_numpy(), np.nan), np.where(ok, r.pt.fillna(0).to_numpy(), np.nan)

    def urank(x):
        return pd.Series(x).groupby(u).rank(ascending=False, method="min").to_numpy()

    sp52, sp52_n = ratio(nxt[nxt.t >= t0], ["s", "m_prev"], old)
    ent52, ent52_n = ratio(ent[ent.t >= t0], ["s"], new)
    spg, spg_n = ratio(nxt, ["s", "m_prev", "g"], old)

    # 형제 권 입문 전이: 앞 책의 시리즈에서 새 시리즈의 첫 책으로 넘어간 쌍
    e = ent[ent.s_prev.ge(0) & (ent.s_prev != ent.s)]
    ns = int(sk.max()) + 1
    S = sp.csr_matrix((np.ones(len(e)), (e.s_prev.astype(np.int64).to_numpy(), e.b.to_numpy())), shape=(ns, N_ITEMS))
    S = sp.diags(1 / np.maximum(np.asarray(S.sum(1)).ravel(), 1)) @ S
    hf = h[h.u.notna()].astype({"u": np.int64})
    j = hf.groupby("u").cumcount(ascending=False) + 1
    hf, j = hf[hf.s >= 0], j[hf.s >= 0]
    sib = {}
    for nm, keep in (("sib_last", j == 1), ("sib_l20", j <= XT_LAST)):
        W = sp.csr_matrix((1 / j[keep].to_numpy(), (hf.u[keep].to_numpy(), hf.s[keep].to_numpy())), shape=(n, ns))
        sib[nm] = np.where(new, np.asarray((W @ S).tocsr()[u, b]).ravel(), np.nan)

    cols = {**sib, "sib_rank": urank(sib["sib_l20"]), "sp52_ratio": sp52, "sp52_n": sp52_n, "sp52_rank": urank(sp52),
            "ent52_ratio": ent52, "ent52_n": ent52_n, "ent52_rank": urank(ent52), "spg_ratio": spg, "spg_n": spg_n, "spg_rank": urank(spg)}
    for nm, x in cols.items():
        c[nm] = np.asarray(x, dtype=np.float32)
    lab = c.label == 1
    print(f"fold{k} serpath2 끝, 형제 권 입문 전이 {len(e):,}건", flush=True)
    for nm in GROUPS["serpath2"]:
        x = c[nm]
        print(f"  {nm}: 값 있는 행 {x.notna().mean():.4f}, 0보다 큰 행 {(x > 0).mean():.4f}, 정답 행 중 {(x[lab] > 0).mean():.4f}, "
              f"정답 행 평균 {x[lab].mean():.4g}, 전체 평균 {x.mean():.4g}", flush=True)
    if os.environ.get("SERPATH_DRY") != "1":
        c[["u", "book"] + GROUPS["serpath2"]].to_pickle(out / f"cand{k}_side_serpath2.pkl")


# 1차 검사에서 고른 선도-추종 그래프 판(experiments/lead_graph.py name)
LEAD_PICK = "lead_m20_raw_h1_k200_log1095"
# 1차 검사에서 고른 벌점 시점 인기 판 pen_after_b0.5_w26_act의 뒤 창(주)과 벌점 지수
PT_W, PT_BETA = 26, 0.5


def lp_report(c, out, k, group):
    """lead, ptail 열의 분포를 내고 후보 표를 쓴다"""
    lab = c.label == 1
    print(f"fold{k} {group} 끝, 열 {c.shape[1]}개", flush=True)
    for n in GROUPS[group]:
        x = c[n]
        print(f"  {n}: 0보다 큰 행 {(x > 0).mean():.4f}, 정답 행 중 {(x[lab] > 0).mean():.4f}, "
              f"정답 행 평균 {x[lab].mean():.4g}, 전체 평균 {x.mean():.4g}", flush=True)
    if os.environ.get("LP_DRY") != "1":
        c.to_pickle(out / f"cand{k}.pkl")


def lead(out, k):
    """선도자 점수 묶음. fold 입력 이력으로 만든 선도-추종 그래프에서
    후보 행마다 선도자의 F x log 지연 가중 합, 최댓값, 가중이 양수인 선도자 수와 합의 사용자 안 순위(점수 0이면 결측)를 붙인다.
    LP_DRY=1이면 후보 표를 쓰지 않고 분포만 낸다."""
    from experiments.cand_sources import Fold
    from experiments.lead_graph import BATCH, DAY, Graphs, parse, weights
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["lead"] if x in c])
    gr = Graphs(Fold(k, np.load(out / f"y{k}.npz")["users"]), k)
    f, H = gr.f, gr.H
    m, cal, hop, kk, w, kind = parse(LEAD_PICK)
    G = sp.csc_matrix(gr.graph(m, cal, hop, kk, kind))
    wf = weights()[w]
    me, last = np.asarray(f.users, np.int64), f.last_ts / DAY
    u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy().astype(np.int64)
    order = np.argsort(u, kind="stable")
    bounds = np.searchsorted(u[order], np.arange(f.n + 1))
    cols = {n: np.zeros(len(c), np.float32) for n in ("ld_score", "ld_max", "ld_n")}
    for s0 in range(0, f.n, BATCH):
        e = min(s0 + BATCH, f.n)
        g = G[:, me[s0:e]]
        own = np.repeat(np.arange(e - s0), np.diff(g.indptr))
        lu = g.indices
        n = H.ptr[lu + 1] - H.ptr[lu]
        pos = np.repeat(H.ptr[lu], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        o = np.repeat(own, n)
        x = np.repeat(g.data, n) * wf(np.abs(H.t[pos] - last[s0:e][o]).astype(np.float32))
        ok = x > 0
        if not ok.any():
            continue
        key, x = o[ok] * N_ITEMS + H.book[pos][ok], x[ok]
        srt = np.argsort(key, kind="stable")
        key, x = key[srt], x[srt]
        uk, start = np.unique(key, return_index=True)
        rows = order[bounds[s0]:bounds[e]]
        ck = (u[rows] - s0) * N_ITEMS + b[rows]
        j = np.minimum(np.searchsorted(uk, ck), len(uk) - 1)
        hit = uk[j] == ck
        r, j = rows[hit], j[hit]
        cols["ld_score"][r] = np.add.reduceat(x, start)[j]
        cols["ld_max"][r] = np.maximum.reduceat(x, start)[j]
        cols["ld_n"][r] = np.diff(np.r_[start, len(x)])[j]
    for n, v in cols.items():
        c[n] = v
    c["ld_rank"] = c.ld_score.where(c.ld_score > 0).groupby(c.u).rank(ascending=False, method="first").astype(np.float32)
    lp_report(c, out, k, "lead")


def ptail(out, k):
    """벌점 시점 인기 묶음. fold 입력 이력으로 만든 벌점 판(experiments/pop_tail.py)에서
    사용자 마지막 입력 뒤 PT_W주 활동량 가중 기록 수 pt_cnt, MIN_CNT 미만을 0으로 두고 fold 입력 전체 기록 수의 PT_BETA승으로 나눈
    pt_score와 그 사용자 안 순위(점수 0이면 결측)를 후보 행에 붙인다. LP_DRY=1이면 후보 표를 쓰지 않고 분포만 낸다."""
    from experiments.pop_tail import MIN_CNT, Src, window
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["ptail"] if x in c])
    s = Src(k, np.load(out / f"y{k}.npz")["users"])
    tab, den = s.table("act"), np.maximum(s.tot, 1) ** PT_BETA
    b = c.book.to_numpy()
    d = s.ud[c.u.to_numpy()]
    cnt, sc = np.zeros(len(c), np.float32), np.zeros(len(c), np.float32)
    order = np.argsort(d, kind="stable")
    days, start = np.unique(d[order], return_index=True)
    for day, lo, hi in zip(days, start, np.r_[start[1:], len(order)]):
        rows = order[lo:hi]
        v = window(tab, day, "after", PT_W)
        cnt[rows] = v[b[rows]]
        sc[rows] = np.where(v >= MIN_CNT, v / den, 0)[b[rows]]
    c["pt_score"], c["pt_cnt"] = sc, cnt
    c["pt_rank"] = c.pt_score.where(c.pt_score > 0).groupby(c.u).rank(ascending=False, method="first").astype(np.float32)
    lp_report(c, out, k, "ptail")


def upop(out, k):
    """사용자 인기 성향 묶음. 이력 책 log(1 + 등장 수)의 분포와 후보의 차와 백분위,
    등장 수 누적 비율로 나눈 Head/Mid/Tail 비율, 출간 뒤 경과와 쪽수의 사용자 상대값. 등장 수는 i_pop과 같은 fold 입력 전체 수다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["upop"] if x in c])
    users, y = (lambda z: (z["users"], z["y"]))(np.load(out / f"y{k}.npz"))
    n_users = len(users)
    df = load_interactions()
    hist, _ = leave_last_out(df, k)
    ats = answer_ts(df, k).reindex(users).to_numpy()
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    day = 86400.0
    vc = hist["book_id"].value_counts().reindex(range(N_ITEMS), fill_value=0).to_numpy()
    lp = np.log1p(vc).astype(np.float64)
    order = np.argsort(-vc, kind="stable")
    rank = np.empty(N_ITEMS, np.int64)
    rank[order] = np.arange(1, N_ITEMS + 1)
    cum = np.cumsum(vc[order]) / vc.sum()
    cls = np.empty(N_ITEMS, np.int64)
    cls[order] = np.where(cum <= UP_HMT[0], 0, np.where(cum <= UP_HMT[1], 1, 2))
    pub = bk.pub_ts.to_numpy()
    lpg = np.log1p(bk.num_page.to_numpy().astype(np.float64))

    pos = pd.Series(np.arange(n_users), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    h = h[h.u.notna()].astype({"u": np.int64})
    hu, hb = h.u.to_numpy(), h.book_id.to_numpy()
    hx = lp[hb]
    hage = np.log1p(np.clip((h.ts.to_numpy() - pub[hb]) / day, 0, None))
    hpg = lpg[hb]
    last_ts = h.groupby("u").ts.max().reindex(range(n_users)).to_numpy()

    s = pd.DataFrame({"u": hu, "x": hx, "tail": (rank[hb] > UP_TAIL).astype(float), "head": (cls[hb] == 0).astype(float),
                      "tailc": (cls[hb] == 2).astype(float), "age": hage, "pg": hpg})
    g = s.groupby("u")
    uf = pd.DataFrame({
        "up_mean": g.x.mean(), "up_sd": g.x.std(),
        **{f"up_q{int(q * 100)}": g.x.quantile(q) for q in UP_Q},
        "up_tail": g["tail"].mean(), "up_head": g["head"].mean(), "up_tailc": g["tailc"].mean(),
        "up_m20": s.groupby("u").tail(UP_WIN).groupby("u").x.mean(),
        "ua_mean": g.age.mean(), "upg_mean": g.pg.mean(),
    }).reindex(range(n_users))
    share = np.stack([uf.up_head.to_numpy(), 1 - uf.up_head.to_numpy() - uf.up_tailc.to_numpy(), uf.up_tailc.to_numpy()], 1)

    u, b = c.u.to_numpy().astype(np.int64), c.book.to_numpy()
    for n in uf:
        c[n] = uf[n].to_numpy()[u].astype(np.float32)
    cx = lp[b]
    sd = uf.up_sd.to_numpy()[u]
    c["pp_diff"] = (cx - uf.up_mean.to_numpy()[u]).astype(np.float32)
    c["pp_z"] = np.where(sd > 0, c.pp_diff / np.where(sd > 0, sd, 1), np.nan).astype(np.float32)
    c["pp_diff20"] = (cx - uf.up_m20.to_numpy()[u]).astype(np.float32)
    c["pp_pct"] = hist_pct(hu, hx, u, cx, n_users)
    c["pp_cls"] = share[u, cls[b]].astype(np.float32)
    cage = np.log1p(np.clip((last_ts[u] - pub[b]) / day, 0, None))
    c["pa_diff"] = (cage - uf.ua_mean.to_numpy()[u]).astype(np.float32)
    c["pa_pct"] = hist_pct(hu, hage, u, cage, n_users)
    c["pg_diff"] = (lpg[b] - uf.upg_mean.to_numpy()[u]).astype(np.float32)
    c["pg_pct"] = hist_pct(hu, hpg, u, lpg[b], n_users)
    c.to_pickle(out / f"cand{k}.pkl")

    # 결측 점검과 사용자 성향 상관의 재측정
    pop_cols = [x for x in GROUPS["upop"] if x.startswith(("up_", "pp_")) and x != "pp_z"]
    print(f"fold{k} upop 끝, 열 {c.shape[1]}개, 인기 열 결측 최대 {c[pop_cols].isna().mean().max():.4f}, "
          f"pp_z 결측 {c.pp_z.isna().mean():.4f}", flush=True)
    for n, cand_val, umean in (("pa", cage, uf.ua_mean), ("pg", lpg[b], uf.upg_mean)):
        expect = np.isnan(cand_val) | np.isnan(umean.to_numpy()[u])
        print(f"  {n}_diff 결측 {c[n + '_diff'].isna().mean():.4f}, {n}_pct 결측 {c[n + '_pct'].isna().mean():.4f}, "
              f"기대 결측 {expect.mean():.4f}", flush=True)
    yx, yage, ypg = lp[y], np.log1p(np.clip((ats - pub[y]) / day, 0, None)), lpg[y]
    for n, a, bb in (("log 인기", uf.up_mean, yx), ("출간 뒤 경과", uf.ua_mean, yage), ("쪽수", uf.upg_mean, ypg)):
        ok = a.notna().to_numpy() & ~np.isnan(bb)
        print(f"  이력 평균과 정답 {n}의 Spearman {pd.Series(a.to_numpy()[ok]).corr(pd.Series(bb[ok]), method='spearman'):.3f}"
              f"(사용자 {ok.sum()})", flush=True)
    q = uf.up_mean.rank(pct=True).to_numpy()
    for lab, m in (("성향 하위 20%", q <= UP_GRP[0]), ("성향 상위 20%", q > UP_GRP[1])):
        print(f"  {lab} 사용자의 정답이 인기 {UP_TAIL + 1}위 밖인 비율 {(rank[y][m] > UP_TAIL).mean():.3f}", flush=True)


def tpop(out, k):
    """사용자 마지막 기록 뒤 13주, 52주 동안 다른 사용자가 후보를 읽은 기록 수와
    image_url 속 표지 업로드 시각과 Goodreads ID(F16)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["tpop"] + ["i_pop_f52_rank"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    day = 86400.0
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    last_ts = h.groupby("u").ts.max().reindex(range(len(users))).to_numpy()
    u, b = c.u.to_numpy(), c.book.to_numpy()

    hs = np.sort(hist.book_id.to_numpy().astype(np.int64) * 10**10 + hist.ts.to_numpy().astype(np.int64))
    key = b.astype(np.int64) * 10**10 + last_ts[u].astype(np.int64)
    lo = np.searchsorted(hs, key, "right")
    for w in (13, 52):
        c[f"i_pop_f{w}"] = (np.searchsorted(hs, key + int(w * 7 * day), "right") - lo).astype(np.float32)
    c["i_pop_f52_rank"] = c.groupby("u")["i_pop_f52"].rank(ascending=False, method="min").astype(np.float32)

    m = bk.image_url.str.extract(r"/books/(\d+)[a-z]/(\d+)\.")
    up = pd.to_numeric(m[0]).to_numpy(dtype=np.float64)
    gid = pd.to_numeric(m[1]).to_numpy(dtype=np.float64)
    pub = np.where(np.isnan(bk.pub_ts.to_numpy()), up, bk.pub_ts.to_numpy())
    c["i_upload_year"] = (up[b] / (365.25 * day) + 1970).astype(np.float32)
    c["p_since_pub_fill"] = ((last_ts[u] - pub[b]) / day).astype(np.float32)
    seqs = user_seqs(h.assign(user_id=h.u))
    last5 = np.full((len(users), 5), -1, dtype=np.int64)
    for i in range(len(users)):
        t = seqs[i][-5:][::-1]
        last5[i, :len(t)] = t
    g = gid[b]
    diffs = np.stack([np.where(last5[u, j] >= 0, np.abs(g - gid[np.maximum(last5[u, j], 0)]), np.nan) for j in range(5)], 1)
    c["p_gid_last"] = np.log1p(diffs[:, 0]).astype(np.float32)
    with np.errstate(all="ignore"):
        c["p_gid_min5"] = np.log1p(np.nanmin(diffs, 1)).astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} tpop 끝, 뒤 52주 인기 평균 {c.i_pop_f52.mean():.2f}(정답 {c.i_pop_f52[lab].mean():.2f}), "
          f"뒤 13주 {c.i_pop_f13.mean():.2f}(정답 {c.i_pop_f13[lab].mean():.2f})", flush=True)


def trans(out, k):
    """입력 이력만으로 센 전환율과 후보끼리 비교 feature(후보끼리 비교 묶음)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["trans"] + GROUPS["cmp"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    u, b = c.u.to_numpy(), c.book.to_numpy()
    ps = bk.title.map(parse_series)
    sk = codes(ps.map(lambda x: x[0] if x else None))
    vol = ps.map(lambda x: x[1] if x else np.nan).to_numpy(dtype=np.float64)
    fa = codes(bk.author.map(first_author))

    # 시리즈 이어 읽기 비율: 같은 시리즈 v-1권을 읽은 사용자 중 v권도 읽은 비율
    hv = pd.DataFrame({"u": h.u.to_numpy(), "s": sk[h.book_id.to_numpy()], "v": vol[h.book_id.to_numpy()]})
    hv = hv[(hv.s >= 0) & (hv.v == np.floor(hv.v))].drop_duplicates()
    nv = hv.groupby(["s", "v"]).size()
    both = hv.assign(v=hv.v - 1).merge(hv, on=["u", "s", "v"]).groupby(["s", "v"]).size()
    rate = (both / nv.reindex(both.index)).rename("r").reset_index().assign(v=lambda x: x.v + 1)
    rk = pd.Series(rate.r.to_numpy(), index=pd.MultiIndex.from_frame(rate[["s", "v"]]))
    idx = pd.MultiIndex.from_arrays([sk[b], vol[b]])
    c["t_ser_cont"] = rk.reindex(idx).to_numpy().astype(np.float32)
    # 저자 몰아 읽기: 그 첫 저자를 읽은 사용자당 평균 권수
    ha = pd.DataFrame({"u": h.u.to_numpy(), "a": fa[h.book_id.to_numpy()]})
    per_a = ha.groupby(["a", "u"]).size().groupby("a").mean()
    c["t_auth_depth"] = per_a.reindex(fa[b]).to_numpy().astype(np.float32)
    # 후보가 독자의 입력 마지막 책인 비율(그 뒤로 이어 읽지 않은 비율)
    lastb = h.groupby("u").book_id.last()
    rd = np.bincount(h.book_id.to_numpy(), minlength=N_ITEMS)
    c["t_last_rate"] = (np.bincount(lastb.to_numpy(), minlength=N_ITEMS)[b] / np.maximum(rd[b], 1)).astype(np.float32)
    # 사용자 성향: 이력 속 연속 기록 중 같은 시리즈 다음 권으로 넘어간 비율
    hs, hvv, hu = sk[h.book_id.to_numpy()], vol[h.book_id.to_numpy()], h.u.to_numpy()
    nxt = (hu[1:] == hu[:-1])
    step = (hs[1:] == hs[:-1]) & (hs[1:] >= 0) & (hvv[1:] == hvv[:-1] + 1)
    prop = pd.Series(step[nxt]).groupby(hu[1:][nxt]).mean().reindex(range(len(users)))
    c["u_ser_step"] = prop.to_numpy()[u].astype(np.float32)

    # 후보끼리 비교: 같은 시리즈 후보 중 권 순서, 같은 시리즈 후보 수, blend 1위 후보와의 관계
    cs = pd.DataFrame({"u": u, "s": sk[b], "v": vol[b]})
    m = cs.s >= 0
    grp = cs[m].groupby(["u", "s"])
    c["c_ser_order"] = np.nan
    c.loc[m.to_numpy(), "c_ser_order"] = grp.v.rank(method="min").to_numpy()
    c["c_ser_n"] = np.nan
    c.loc[m.to_numpy(), "c_ser_n"] = grp.v.transform("size").to_numpy()
    c["c_ser_order"] = c.c_ser_order.astype(np.float32)
    c["c_ser_n"] = c.c_ser_n.astype(np.float32)
    top = c.loc[c.blend_rank == 1, ["u", "book"]].set_index("u").book.reindex(range(len(users))).to_numpy()
    tb = top[u]
    ok = tb >= 0
    tbi = np.where(ok, tb, 0).astype(np.int64)
    c["c_top_ser"] = np.where(ok & (sk[b] >= 0), sk[b] == sk[tbi], np.nan).astype(np.float32)
    c["c_top_auth"] = np.where(ok, fa[b] == fa[tbi], np.nan).astype(np.float32)
    emb = np.load(R / "text_emb/qwen06b.npy").astype(np.float32)
    cos = np.empty(len(c), np.float32)
    for st in range(0, len(c), 500_000):
        cos[st:st + 500_000] = (emb[b[st:st + 500_000]] * emb[tbi[st:st + 500_000]]).sum(1)
    c["c_top_cos"] = np.where(ok & (b != tbi), cos, np.nan).astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} trans 끝, 열 {c.shape[1]}개", flush=True)


def ret(out, k):
    """복귀 독서 인기. 직전 기록 시각과 30일, 1년 이상 떨어진 기록(같은 시각 묶음 전체)으로 센 횟수와
    전체 기록 대비 비율."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["ret"] if x in c])
    hist, _ = leave_last_out(load_interactions(), k)
    blk = hist[["user_id", "ts"]].drop_duplicates().sort_values(["user_id", "ts"])
    blk["prev"] = blk.groupby("user_id").ts.shift()
    h = hist[["user_id", "ts", "book_id"]].merge(blk, on=["user_id", "ts"])
    gap = (h.ts - h.prev).to_numpy() / 86400.0
    b = c.book.to_numpy()
    vc = np.bincount(h.book_id.to_numpy(), minlength=N_ITEMS)
    for d, n in ((30, "i_ret30"), (365, "i_ret365")):
        c[n] = np.bincount(h.book_id.to_numpy()[gap >= d], minlength=N_ITEMS)[b].astype(np.float32)
    c["i_ret30_share"] = (c.i_ret30 / np.maximum(vc[b], 1)).astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} ret 끝, 30일 복귀 횟수 평균 {c.i_ret30.mean():.2f}(정답 {c.i_ret30[lab].mean():.2f}), "
          f"비율 {c.i_ret30_share.mean():.3f}(정답 {c.i_ret30_share[lab].mean():.3f})", flush=True)


def gpop(out, k):
    """사용자 무리 조건부 인기. 무리는 독자 계열(reader_group)과 이력 최다 출판사(normalize_publisher)이고,
    입력 끝 180일 동안 같은 무리 사용자가 후보를 읽은 기록 수와 무리 안 순위다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["gpop"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pubc = codes(bk.publisher.map(normalize_publisher))
    hp = pd.DataFrame({"user_id": hist.user_id.to_numpy(), "p": pubc[hist.book_id.to_numpy()]})
    top_pub = hp[hp.p >= 0].groupby(["user_id", "p"]).size().reset_index().sort_values(0).groupby("user_id").p.last()
    rg = reader_group(hist, bk)
    cohorts = {"gp_grp": pd.Series(codes(rg), index=rg.index), "gp_pub": top_pub}
    recent = hist[hist.ts > hist.ts.max() - 180 * 86400.0]
    u, b = c.u.to_numpy(), c.book.to_numpy().astype(np.int64)
    for n, coh in cohorts.items():
        r = pd.DataFrame({"g": coh.reindex(recent.user_id).to_numpy(), "b": recent.book_id.to_numpy()}).dropna()
        cnt = r.groupby(["g", "b"]).size().rename("n").reset_index()
        cnt["rank"] = cnt.groupby("g").n.rank(ascending=False, method="min")
        key = cnt.g.to_numpy().astype(np.int64) * N_ITEMS + cnt.b.to_numpy()
        cg = coh.reindex(users).to_numpy()[u]
        ck = np.where(np.isnan(cg), -1, np.nan_to_num(cg, nan=0).astype(np.int64) * N_ITEMS + b)
        c[n] = np.where(ck >= 0, pd.Series(cnt.n.to_numpy(), index=key).reindex(ck).fillna(0).to_numpy(), np.nan).astype(np.float32)
        c[n + "_rank"] = pd.Series(cnt["rank"].to_numpy(), index=key).reindex(ck).to_numpy().astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} gpop 끝, 계열 안 180일 인기 평균 {c.gp_grp.mean():.2f}(정답 {c.gp_grp[lab].mean():.2f}), "
          f"출판사 무리 {c.gp_pub.mean():.2f}(정답 {c.gp_pub[lab].mean():.2f})", flush=True)


def clu(out, k):
    """관심 군집 feature. 사용자 이력 끝 100권의 텍스트 embedding을 k-means(K 3)로 나누고
    후보와 직전 책 군집 중심의 cosine, 나머지 군집 중심과의 최대 cosine, 가장 가까운 중심이 직전 군집인지, 중심끼리 평균 cosine
    (관심이 퍼진 정도)을 낸다. 이력이 6권 미만이면 빈 칸이다(notebooks/multi_interest_check.py와 같은 설정)."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["clu"] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    emb = np.load(R / "text_emb/qwen06b.npy").astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    seqs = user_seqs(hist)
    cen = np.full((len(users), 3, emb.shape[1]), np.nan, np.float32)
    last = np.zeros(len(users), np.int64)
    for i, uid in enumerate(users):
        s = seqs[uid]
        if len(s) >= 6:
            a, cen[i] = interest_clusters(emb[s[-100:]], 3)
            last[i] = a[-1]
    div = np.einsum("ukd,ujd->ukj", cen, cen)[:, [0, 0, 1], [1, 2, 2]].mean(1)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    cos = np.empty((len(c), 3), np.float32)
    for st in range(0, len(c), 100_000):
        sl = slice(st, st + 100_000)
        cos[sl] = np.einsum("nkd,nd->nk", cen[u[sl]], emb[b[sl]])
    lm = np.eye(3, dtype=bool)[last[u]]
    c["p_clu_last"] = cos[lm]
    c["p_clu_other"] = np.where(lm, -np.inf, cos).max(1)
    c["p_clu_win_last"] = np.where(np.isnan(cos[:, 0]), np.nan, np.argmax(np.nan_to_num(cos, nan=-1), 1) == last[u]).astype(np.float32)
    c["u_clu_div"] = div[u].astype(np.float32)
    c.loc[np.isnan(cos[:, 0]), "p_clu_other"] = np.nan
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} clu 끝, 나머지 군집 최대 cosine 평균 {np.nanmean(c.p_clu_other):.3f}(정답 {np.nanmean(c.p_clu_other[lab]):.3f}), "
          f"직전 군집 {np.nanmean(c.p_clu_last):.3f}(정답 {np.nanmean(c.p_clu_last[lab]):.3f})", flush=True)


def rv(out, k):
    """리뷰 묶음. 입력 이력의 informative 리뷰 임베딩(이 저장소에 만드는 코드가 없다)으로
    rva: 사용자 리뷰 평균, 최근 리뷰 벡터와 후보 description의 cosine, 사용자 리뷰 수
    rvb: 후보에 다른 사용자가 단 리뷰 평균 벡터와 사용자 리뷰 평균, 최근 리뷰, 직전 책 리뷰 평균, 끝 5권 리뷰 평균의 cosine, 후보 리뷰 수
    rvc: 사용자가 리뷰를 단 책(평점만 적은 것 포함) 중 후보와 같은 시리즈, 같은 첫 저자 권수, 사용자 리뷰 평균 길이."""
    from src.data import load_reviews

    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for g in ("rva", "rvb", "rvc") for x in GROUPS[g] if x in c])
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = hist[hist.review_id != -1][["user_id", "book_id", "review_id"]].copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    e = np.load(R / "review_emb/rv_qwen06b.npy").astype(np.float32)
    row = pd.Series(np.arange(len(e)), index=np.load(R / "review_emb/rv_ids.npy"))
    h["r"] = row.reindex(h.review_id).to_numpy()
    hi = h.dropna(subset=["r"]).astype({"r": np.int64})
    d = e.shape[1]

    def mean_vec(keys, rows, n):
        import scipy.sparse as sp

        m = sp.csr_matrix((np.ones(len(keys), np.float32), (keys, rows)), shape=(n, len(e))) @ e
        nrm = np.linalg.norm(m, axis=1, keepdims=True)
        return np.where(nrm > 0, m / np.maximum(nrm, 1e-12), np.nan).astype(np.float32), np.bincount(keys, minlength=n)

    um, un = mean_vec(hi.u.to_numpy(), hi.r.to_numpy(), len(users))
    ul = np.full((len(users), d), np.nan, np.float32)
    lr = hi.groupby("u").r.last()
    ul[lr.index.to_numpy()] = e[lr.to_numpy()]
    im, inn = mean_vec(hi.book_id.to_numpy(), hi.r.to_numpy(), N_ITEMS)
    seqs = user_seqs(hist)
    last5 = np.full((len(users), d), np.nan, np.float32)
    lastb = np.zeros(len(users), np.int64)
    for i, uid in enumerate(users):
        sq = seqs[uid]
        lastb[i] = sq[-1]
        v = im[sq[-5:]]
        v = v[~np.isnan(v[:, 0])]
        if len(v):
            m = v.mean(0)
            last5[i] = m / np.linalg.norm(m)
    desc = np.load(R / "text_emb/qwen06b.npy").astype(np.float32)
    u, b = c.u.to_numpy(), c.book.to_numpy()

    def cos(a, bb):
        """후보 행마다 a(sl), bb(sl) 벡터의 내적. 벡터가 없으면 빈 칸."""
        o = np.empty(len(c), np.float32)
        for st in range(0, len(c), 200_000):
            sl = slice(st, st + 200_000)
            o[sl] = (a(sl) * bb(sl)).sum(1)
        return o

    c["a_rv_mean"] = cos(lambda sl: um[u[sl]], lambda sl: desc[b[sl]])
    c["a_rv_last"] = cos(lambda sl: ul[u[sl]], lambda sl: desc[b[sl]])
    c["u_rv_n"] = un[u].astype(np.float32)
    c["b_rv_umean"] = cos(lambda sl: um[u[sl]], lambda sl: im[b[sl]])
    c["b_rv_ulast"] = cos(lambda sl: ul[u[sl]], lambda sl: im[b[sl]])
    c["b_rv_lastbook"] = cos(lambda sl: im[lastb[u[sl]]], lambda sl: im[b[sl]])
    c["b_rv_m5"] = cos(lambda sl: last5[u[sl]], lambda sl: im[b[sl]])
    c["i_rv_n"] = inn[b].astype(np.float32)

    # rvc: 리뷰를 단 책(평점만 적은 것 포함)과 후보의 시리즈, 첫 저자 일치 권수
    sk = codes(bk.title.map(lambda t: (parse_series(t) or (None,))[0]))
    fa = codes(bk.author.map(first_author))
    h["ser_c"], h["auth_c"] = sk[h.book_id.to_numpy()], fa[h.book_id.to_numpy()]
    c["ser_c"], c["auth_c"] = sk[b], fa[b]
    c["c_rv_ser"] = count_feature(c, h, "ser_c", sk.max() + 1)
    c["c_rv_auth"] = count_feature(c, h, "auth_c", fa.max() + 1)
    c = c.drop(columns=["ser_c", "auth_c"])
    rvt = load_reviews().set_index("review_id").review_text.fillna("").str.len()
    ln = pd.Series(rvt.reindex(h.review_id).to_numpy()).groupby(h.u.to_numpy()).mean()
    c["u_rv_len"] = ln.reindex(range(len(users))).to_numpy()[u].astype(np.float32)
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    msg = ", ".join(f"{n} {np.nanmean(c[n]):.3f}(정답 {np.nanmean(c[n][lab]):.3f}, 빈 칸 {c[n].isna().mean():.2f})"
                    for n in ("a_rv_mean", "b_rv_umean", "b_rv_lastbook", "b_rv_m5", "c_rv_ser"))
    print(f"fold{k} rv 끝, {msg}", flush=True)


def label_codes(at, field, vocab=None):
    """책별 다중 라벨을 CSR(indptr, data)로. vocab이 없으면 소문자로 맞춘 값 중 LLM_TOP개를 쓴다"""
    vals = [[str(x).strip().lower() for x in ((a or {}).get(field) or []) if isinstance(x, str)] for a in at]
    if vocab is None:
        vocab = pd.Series([x for v in vals for x in v]).value_counts().index[:LLM_TOP]
    idx = {x: i for i, x in enumerate(vocab)}
    lists = [[idx[x] for x in dict.fromkeys(v) if x in idx] for v in vals]
    indptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])])
    return (indptr, np.array([x for v in lists for x in v], dtype=np.int64)), len(vocab)


def gather(labs, ids):
    """ids 순서대로 라벨을 이어 붙인 값과 각 라벨이 속한 ids 위치"""
    indptr, data = labs
    ln = indptr[1:] - indptr[:-1]
    n = ln[ids]
    rows = np.repeat(np.arange(len(ids)), n)
    start = np.repeat(indptr[ids] - np.concatenate([[0], np.cumsum(n)[:-1]]), n)
    return data[start + np.arange(n.sum())], rows


def label_share(c, h, labs, n_lab, n_users, prefix, smooth=None):
    """후보 라벨이 사용자 이력 라벨에서 차지하는 비율의 평균과 최댓값, catalog 비율 대비 lift 최댓값.
    smooth가 있으면 이력 smooth권 미만 사용자의 비율을 catalog 비율 쪽으로 smooth권 무게로 당긴다"""
    p = np.bincount(labs[1], minlength=n_lab) / max(len(labs[1]), 1)
    hl, hr = gather(labs, h.book_id.to_numpy())
    cnt = pd.Series(h.u.to_numpy()[hr].astype(np.int64) * n_lab + hl).value_counts()
    tot = np.bincount(h.u.to_numpy(), minlength=n_users).astype(float)
    u = c.u.to_numpy()
    cl, rows = gather(labs, c.book.to_numpy())
    k = cnt.reindex(u[rows].astype(np.int64) * n_lab + cl).fillna(0).to_numpy()
    t = tot[u[rows]]
    share = k / np.maximum(t, 1)
    if smooth:
        share = np.where(t < smooth, (k + smooth * p[cl]) / (t + smooth), share)
    g = pd.DataFrame({"r": rows, "s": share, "lift": share / np.maximum(p[cl], 1e-9)}).groupby("r")
    out = {f"{prefix}_mean": g.s.mean(), f"{prefix}_max": g.s.max(), f"{prefix}_lift": g.lift.max()}
    return {n: v.reindex(range(len(c))).to_numpy().astype(np.float32) for n, v in out.items()}


def llm(out, k):
    """LLM 책 속성 묶음 lser, lgen, lfr, lmisc(experiments/llm_attr.py가 만든 results/llm_attr/attrs.pkl)."""
    from experiments.llm_attr import GENRES, series_keys
    from src.data import load_reviews

    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    at = pd.read_pickle(R / "llm_attr" / "attrs.pkl").attr.reindex(range(len(bk))).tolist()
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    # 후보 표 사용자만 남긴다(실제 fold에서는 이력 사용자가 모두 후보 표에 있다)
    h = h[h.u.notna()].astype({"u": np.int64})
    last = h.groupby("u").tail(1).set_index("u").reindex(range(len(users)))
    lb, last_ts = last.book_id.to_numpy(), last.ts.to_numpy()
    c = c.drop(columns=[x for g in ("lser", "lgen", "lfr", "lmisc") for x in GROUPS[g] if x in c])
    u, b = c.u.to_numpy(), c.book.to_numpy()
    hb = h.book_id.to_numpy()

    def get(f):
        return [(a or {}).get(f) for a in at]

    def single(vals, name):
        """책별 값 하나로 직전 책 일치와 이력 속 횟수"""
        code = codes(pd.Series(vals).map(lambda x: norm(str(x)) if x else None))
        h["_c"], c["_c"] = code[hb], code[b]
        c[f"{name}_cnt"] = count_feature(c, h, "_c", code.max() + 1)
        c[f"{name}_last"] = np.where(code[b] >= 0, code[b] == code[lb[u]], np.nan).astype(np.float32)
        return code

    # lser: LLM 시리즈 키, 다음 권 거리(묶음판은 끝 번호), 외전, 표기 종류, 수록 범위, regex와의 불일치
    merge = os.environ.get("LLM_MERGE", "1") == "1"
    # 제출 모델의 lser를 그대로 다시 만들도록 대회 중 판의 결함을 재현한다. 고친 키는 llm2가 낸다
    key, vol, end = series_keys(pd.Series(at), bk, merge_keys=merge, nan_bug=True)
    sk = single(key, "l_ser")
    mx = pd.Series(end[hb]).groupby([h.u.to_numpy(), sk[hb]]).max()
    mx = mx[mx.index.get_level_values(1) >= 0]
    seen = mx.reindex(pd.MultiIndex.from_arrays([u, sk[b]])).to_numpy()
    c["l_vol_diff"] = np.where(sk[b] >= 0, vol[b] - seen, np.nan).astype(np.float32)
    c["l_side"] = np.array([bool((a or {}).get("side_story")) for a in at], np.int8)[b]
    c["l_kind"] = codes(get("kind"))[b].astype(np.int8)
    col = get("collects")
    cs = codes([norm(str(x.get("series"))) if isinstance(x, dict) and x.get("series") else None for x in col])
    cto = np.array([_num(x.get("to")) if isinstance(x, dict) else np.nan for x in col])
    cfrom = np.array([_num(x.get("from")) if isinstance(x, dict) else np.nan for x in col])
    rd = pd.Series(cto[hb]).groupby([h.u.to_numpy(), cs[hb]]).max()
    rd = rd[rd.index.get_level_values(1) >= 0]
    rto = rd.reindex(pd.MultiIndex.from_arrays([u, cs[b]])).to_numpy()
    c["l_next_tpb"] = np.where(cs[b] >= 0, cfrom[b] - rto, np.nan).astype(np.float32)
    # 낱권 이슈가 이력 속 단행본의 수록 범위 안인지. 시리즈 이름은 run 연도를 떼고 맞춘다
    base = lambda x: norm(re.sub(r"\s*\(\d{4}-?\d{0,4}\)", "", str(x))) if x else None
    name = {n: i for i, n in enumerate(pd.Series([base(x.get("series")) for x in col if isinstance(x, dict)]).dropna().unique())}
    csr = np.array([name.get(base(x.get("series")), -1) if isinstance(x, dict) else -1 for x in col])
    isr = np.array([name.get(base((a or {}).get("series")), -1) if (a or {}).get("kind") == "issue" else -1 for a in at])
    hk = pd.DataFrame({"u": h.u.to_numpy(), "s": csr[hb], "f": cfrom[hb], "t": cto[hb]}).query("s >= 0")
    m = pd.DataFrame({"r": np.arange(len(c)), "u": u, "s": isr[b], "v": vol[b]}).query("s >= 0").merge(hk, on=["u", "s"])
    c["l_in_tpb"] = np.isin(np.arange(len(c)), m.r[(m.v >= m.f) & (m.v <= m.t)].unique()).astype(np.int8)
    # pandas map은 None을 NaN으로 바꾸므로 리스트로 둔다
    rk = [(parse_series(t) or (None,))[0] for t in bk.title]
    c["l_mismatch"] = np.array([r is not None and kk is not None and r != kk for r, kk in zip(rk, key)], np.int8)[b]

    # lgen: 장르, 계열별 하위 장르, 분위기, 주제의 이력 비율, lift, 직전 책 겹침, 장르 엔트로피
    n_users = len(users)
    rec = h[(last_ts[h.u.to_numpy()] - h.ts.to_numpy()) <= LLM_WIN * 86400.0]
    tail = h.groupby("u").tail(5)
    for field, vocab in (("genre", GENRES), ("subgenre", None), ("mood", None), ("themes", None)):
        labs, n_lab = label_codes(at, field, vocab)
        pre = {"genre": "lg_gen", "subgenre": "lg_sub", "mood": "lg_mood", "themes": "lg_thm"}[field]
        for name, v in label_share(c, h, labs, n_lab, n_users, pre, smooth=LLM_SMOOTH).items():
            c[name] = v
        if field != "genre":
            continue
        for hh, sfx in ((tail, "5"), (rec, "365")):
            c[f"{pre}{sfx}_mean"] = label_share(c, hh, labs, n_lab, n_users, pre)[f"{pre}_mean"]
        hl, hr = gather(labs, hb)
        ct = pd.crosstab(h.u.to_numpy()[hr], hl)
        pr = ct.div(ct.sum(1), axis=0).to_numpy()
        ent = pd.Series(-(pr * np.log(np.where(pr > 0, pr, 1))).sum(1), index=ct.index)
        c["lg_ent"] = ent.reindex(range(n_users)).to_numpy()[u].astype(np.float32)
        # 직전 책과 겹친 장르 수: 장르 수가 GENRES 21개라 비트마스크로 센다
        mask = np.zeros(len(bk), np.int64)
        lab_b, lab_r = gather(labs, np.arange(len(bk)))
        np.bitwise_or.at(mask, lab_r, np.left_shift(1, lab_b))
        both = mask[b] & mask[lb[u]]
        c["lg_gen_lastov"] = np.unpackbits(np.ascontiguousarray(both).view(np.uint8).reshape(-1, 8), axis=1).sum(1).astype(np.int8)

    # lfr: 프랜차이즈, crossover 이벤트, 주인공
    single(get("franchise"), "lf_fr")
    single(get("event"), "lf_ev")
    labs, n_lab = label_codes(at, "characters")
    for name, v in label_share(c, h, labs, n_lab, n_users, "lf_chr").items():
        if name.endswith("_max"):
            c[name] = v

    # lmisc: 판본(작품명), 판형, 출판사 정식 이름, 대상 독자, 수상 표시, 직전 책 리뷰 키워드 감성
    single(get("work"), "lm_work")
    fmt = codes(get("format"))
    c["lm_fmt"] = fmt[b].astype(np.int8)
    # 사용자 이력의 최빈 판형(동점이면 작은 코드, prev의 Series.mode와 같다)
    mode = pd.crosstab(h.u.to_numpy(), fmt[hb]).idxmax(axis=1)
    c["lm_fmt_match"] = (fmt[b] == mode.reindex(range(n_users)).to_numpy()[u]).astype(np.int8)
    single(get("publisher"), "lm_pub")
    aud = codes(get("audience"))
    c["lm_aud"] = aud[b].astype(np.int8)
    h["_c"], c["_c"] = aud[hb], aud[b]
    c["lm_aud_cnt"] = count_feature(c, h, "_c", aud.max() + 1) / np.bincount(h.u.to_numpy(), minlength=n_users)[u]
    c["lm_award"] = np.array([bool((a or {}).get("awards")) for a in at], np.int8)[b]
    rv = load_reviews().set_index("review_id").review_text.fillna("").str.lower()
    txt = rv.reindex(last.review_id.to_numpy()).fillna("").to_numpy()
    neg = np.array([bool(re.search(NEG_WORDS, t)) for t in txt])
    posw = np.array([bool(re.search(POS_WORDS, t)) for t in txt])
    nxt = (c.l_vol_diff.to_numpy() > 0) & (c.l_vol_diff.to_numpy() <= LLM_NEXT)
    c["lm_neg_next"] = (neg[u] & nxt).astype(np.int8)
    c["lm_pos_next"] = (posw[u] & nxt).astype(np.int8)
    c = c.drop(columns="_c")
    c.to_pickle(out / f"cand{k}.pkl")
    lab = c.label == 1
    msg = ", ".join(f"{n} {np.nanmean(c[n]):.3f}(정답 {np.nanmean(c[n][lab]):.3f})" for n in ("l_ser_last", "lg_gen_mean", "lf_fr_last", "lm_work_cnt"))
    print(f"fold{k} llm 끝, {msg}", flush=True)


def llm_rule(out, k):
    """LLM 없는 규칙 대조군 묶음 lrule. 같은 첫 저자 안 공백과 하이픈을 지운 시리즈 키, 같은 출판사 출간 앞뒤
    LLM_TIEIN일 안의 다른 시리즈 책(접두어 없는 tie-in), description 수상 정규식"""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    h = h[h.u.notna()].astype({"u": np.int64})
    lb = h.groupby("u").tail(1).set_index("u").reindex(range(len(users))).book_id.to_numpy()
    c = c.drop(columns=[x for x in GROUPS["lrule"] if x in c])
    u, b = c.u.to_numpy(), c.book.to_numpy()
    rk = [(parse_series(t) or (None,))[0] for t in bk.title]
    rkey = codes([r.replace(" ", "").replace("-", "") + "|" + first_author(a) if r else None for r, a in zip(rk, bk.author)])
    h["_c"], c["_c"] = rkey[h.book_id.to_numpy()], rkey[b]
    c["r_ser_cnt"] = count_feature(c, h, "_c", rkey.max() + 1)
    c["r_ser_last"] = np.where(rkey[b] >= 0, rkey[b] == rkey[lb[u]], np.nan).astype(np.float32)
    pub = codes(bk.publisher.map(normalize_publisher))
    ser = codes(rk)
    pts = bk.pub_ts.to_numpy()
    c["r_tiein"] = ((pub[b] >= 0) & (pub[b] == pub[lb[u]]) & (ser[b] != ser[lb[u]])
                    & (np.abs(pts[b] - pts[lb[u]]) <= LLM_TIEIN * 86400.0)).astype(np.int8)
    aw = bk.description.fillna("").str.contains(AWARD_RE, case=False, regex=True).to_numpy()
    c["r_award"] = aw[b].astype(np.int8)
    c = c.drop(columns="_c")
    c.to_pickle(out / f"cand{k}.pkl")
    print(f"fold{k} llm_rule 끝, r_ser_last {np.nanmean(c.r_ser_last):.3f}, r_tiein {c.r_tiein.mean():.4f}", flush=True)


def llm2(out, k):
    """고친 시리즈 키 묶음. KEY=llm이면 regex 키가 빈 책을 LLM 시리즈 키와 권 번호로 채운 키로 l2_ser_cnt, l2_ser_last,
    l2_vol_diff를, KEY=stem이면 제목 줄기 키(src/features.py stem_key)로 채운 키로 l3_* 열을 낸다. 키가 없는 책은 결측으로 둔다.
    외전, 표기 종류, 수록 범위 열(l_side, l_kind, l_next_tpb, l_in_tpb)은 키와 상관없어 llm이 낸 열을 묶음 lser2, lstem이 그대로 쓴다"""
    from experiments.llm_attr import series_keys
    kind = os.environ.get("KEY", "llm")
    pre = {"llm": "l2", "stem": "l3"}[kind]
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    h = h[h.u.notna()].astype({"u": np.int64})
    lb = h.groupby("u").tail(1).set_index("u").reindex(range(len(users))).book_id.to_numpy()
    if kind == "llm":
        at = pd.read_pickle(R / "llm_attr" / "attrs.pkl").attr.reindex(range(len(bk))).tolist()
        key, vol, end = series_keys(pd.Series(at), bk, merge_keys=False)
    else:
        ps = [parse_series(t) for t in bk.title]
        key = np.array([x[0] if x else stem_key(t) for x, t in zip(ps, bk.title)], dtype=object)
        vol = np.array([x[1] if x else np.nan for x in ps], dtype=float)
        end = vol
    cols = [f"{pre}_ser_cnt", f"{pre}_ser_last", f"{pre}_vol_diff"]
    c = c.drop(columns=[x for x in cols if x in c])
    u, b = c.u.to_numpy(), c.book.to_numpy()
    hb = h.book_id.to_numpy()
    sk = codes(list(key))
    h["_c"], c["_c"] = sk[hb], sk[b]
    c[cols[0]] = count_feature(c, h, "_c", sk.max() + 1)
    c[cols[1]] = np.where((sk[b] >= 0) & (sk[lb[u]] >= 0), sk[b] == sk[lb[u]], np.nan).astype(np.float32)
    mx = pd.Series(end[hb]).groupby([h.u.to_numpy(), sk[hb]]).max()
    mx = mx[mx.index.get_level_values(1) >= 0]
    seen = mx.reindex(pd.MultiIndex.from_arrays([u, sk[b]])).to_numpy()
    c[cols[2]] = np.where(sk[b] >= 0, vol[b] - seen, np.nan).astype(np.float32)
    c = c.drop(columns="_c")
    # 다른 학습이 같은 후보 표를 읽는 중일 수 있어 새 파일로 쓴 뒤 바꿔 끼운다
    c.to_pickle(out / f"cand{k}.pkl.tmp")
    os.replace(out / f"cand{k}.pkl.tmp", out / f"cand{k}.pkl")
    lab = c.label == 1
    print(f"fold{k} llm2 KEY={kind} 끝, 책 중 키 있는 비율 {(sk >= 0).mean():.3f}, {cols[1]} {np.nanmean(c[cols[1]]):.3f}"
          f"(정답 {np.nanmean(c[cols[1]][lab]):.3f}), 값이 있는 후보 {c[cols[1]].notna().mean():.3f}", flush=True)


def ugap_frame(k, users):
    """fold k 사용자(users 순서)의 사용자 간격 이력 feature. 자리표시 날짜와 동률을 처리한 판(ug_)과 처리하지 않은 판(ux_)"""
    hist, _ = leave_last_out(load_interactions(), k)
    bk = load_books(clean=True).sort_values("book_id").reset_index(drop=True)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    h = h[h.u.notna()].astype({"u": np.int64})
    a = gap_history(h, len(users), bk, handle=True)
    b = gap_history(h, len(users), bk, handle=False).rename(columns=lambda x: "ux_" + x[3:])
    return pd.concat([a, b], axis=1)


def ugap(out, k):
    """사용자 간격 이력 묶음 ugap, ugapx를 후보 표에 더한다. 학습 중인 다른 fit이 후보 표를 다시 읽을 수 있어 임시 파일에 쓴 뒤 바꾼다"""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    c = c.drop(columns=[x for g in ("ugap", "ugapx") for x in GROUPS[g] if x in c])
    uf = ugap_frame(k, users)
    u = c.u.to_numpy()
    for n in uf:
        c[n] = uf[n].to_numpy()[u]
    tmp = out / f"cand{k}.pkl.tmp"
    c.to_pickle(tmp)
    os.replace(tmp, out / f"cand{k}.pkl")
    print(f"fold{k} ugap 끝, ug_q50 중앙값 {np.nanmedian(uf.ug_q50):.2f}일, ug_r30 평균 {np.nanmean(uf.ug_r30):.3f}", flush=True)


def img(out, k):
    """표지 cosine 묶음 img. SigLIP 표지 embedding(experiments/cover_emb.py)으로 후보와 마지막 책, 끝 5권 중 표지 있는 책 평균,
    끝 20권 중 표지 있는 책 각각의 cosine 최댓값을 낸다. nophoto는 채우지 않아 표지가 없는 쪽이면 빈 칸이다. ugap처럼 임시 파일에 쓴 뒤 바꾼다"""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    users = np.load(out / f"y{k}.npz")["users"]
    c = c.drop(columns=[x for x in GROUPS["img"] if x in c])
    hist, _ = leave_last_out(load_interactions(), k)
    pos = pd.Series(np.arange(len(users)), index=users)
    h = reverse_tie_blocks(hist).copy()
    h["u"] = pos.reindex(h.user_id).to_numpy()
    seqs = user_seqs(h.assign(user_id=h.u))
    emb = np.load(R / "covers/siglip.npy").astype(np.float32)
    has = np.load(R / "covers/siglip_has.npy")
    n = len(users)
    lastb = np.array([seqs[i][-1] for i in range(n)])
    m5 = np.full((n, emb.shape[1]), np.nan, np.float32)
    for i in range(n):
        s = [x for x in seqs[i][-5:] if has[x]]
        if s:
            v = emb[s].mean(0)
            m5[i] = v / np.linalg.norm(v)
    u, b = c.u.to_numpy(), c.book.to_numpy()
    lb = lastb[u]
    cl, c5, cm = (np.full(len(c), np.nan, np.float32) for _ in range(3))
    for s in range(0, len(c), 500_000):
        sl = slice(s, s + 500_000)
        e = emb[b[sl]]
        cl[sl] = (e * emb[lb[sl]]).sum(1)
        c5[sl] = (e * m5[u[sl]]).sum(1)
    # 사용자마다 후보 행과 끝 20권 표지의 내적 최댓값
    order = np.argsort(u, kind="stable")
    start = np.searchsorted(u[order], np.arange(n + 1))
    for i in range(n):
        rows = order[start[i]:start[i + 1]]
        s = [x for x in seqs[i][-20:] if has[x]]
        if len(rows) and s:
            cm[rows] = (emb[b[rows]] @ emb[s].T).max(1)
    cl[~(has[b] & has[lb])] = np.nan
    c5[~has[b]] = np.nan
    cm[~has[b]] = np.nan
    c["p_img_last"], c["p_img_m5"], c["p_img_max20"] = cl, c5, cm
    tmp = out / f"cand{k}.pkl.tmp"
    c.to_pickle(tmp)
    os.replace(tmp, out / f"cand{k}.pkl")
    print(f"fold{k} img 끝, 빈 칸 비율 last {np.isnan(cl).mean():.3f}, m5 {np.isnan(c5).mean():.3f}, max20 {np.isnan(cm).mean():.3f}, "
          f"정답 행 평균 last {np.nanmean(cl[c.label.to_numpy() == 1]):.3f}, 전체 {np.nanmean(cl):.3f}", flush=True)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# LLM 묶음 설정. 라벨 상위 수, 최근 창(일), 이력 smoothing 권수, 다음 권으로 볼 거리, tie-in 창(일)
LLM_TOP, LLM_WIN, LLM_SMOOTH, LLM_NEXT, LLM_TIEIN = 200, 365, 8, 1, 61
NEG_WORDS = r"\bdnf\b|boring|disappoint|\bmeh\b|worst|hated|dropp(ed|ing) (it|this|the series)|not worth|waste of"
POS_WORDS = r"loved|amazing|can'?t wait|next volume|favou?rite|so good|awesome"
AWARD_RE = r"eisner|harvey award|award-winning|award winning|new york times best ?sell|goodreads choice"

MODEL = ["e036", "sas", "ease", "rp3", "iknn", "txt_last", "txt_u20", "blend"]
# src.features.gap_history가 내는 열 이름(앞의 ug_를 뗀 것)
UGAP_COLS = ("q50", "q75", "q90", "r30", "r365", "ret30", "g1", "g2", "g3", "g4", "g5", "lastph", "ser_end", "since_pub")
GROUPS = {
    # 모델 점수와 후보 출처
    "model": [*MODEL, *(n + "_rank" for n in MODEL), "n_model", "ser_kind", "ser_j", "author"],
    "item": ["i_pop", "i_pop180", "i_review", "i_pages", "i_pubyear", "i_desc", "i_format", "i_pubgroup"],
    "user": ["u_len", "u_span", "u_gap", "u_block", "u_dateonly", "u_lastreview", "u_to_end", "u_group"],
    "pair": [f"p_{n}_{x}" for n in ("pub", "auth", "ser") for x in ("last", "cnt", "share")]
            + ["p_year_diff", "p_since_pub", "p_since_first", "p_cos_last", "p_cos_m5"],
    "prev": ["seqr", "seqr_rank", "f_lang_match", "f_fmt_match", "f_vol_diff", "f_auth_any_last", "f_auth_any_hist",
             "f_edition", "i_cover", "f_pre_last", "f_pre_cnt", "i_pop30u", "u_jan1", "u_month1", "u_same_p"],
    "ustat": [f"r_{n}_{x}" for n in USTAT for x in ("rank", "gap", "ratio", "z")]
             + [f"q_{n}_{x}" for n in ("blend", "sas") for x in ("top", "margin")] + ["q_sas_entropy", "q_n_cand"],
    # ustat에서 모델 점수의 사용자 안 상대값을 뺀 것(blend z-score가 gain을 독점해 점수가 낮았다)
    "ustat2": [f"q_{n}_{x}" for n in ("blend", "sas") for x in ("top", "margin")] + ["q_sas_entropy", "q_n_cand"]
              + [f"r_{n}_rank" for n in ("i_pop", "i_pop180", "p_cos_last", "p_cos_m5", "p_since_pub")],
    "tpop": ["i_pop_f13", "i_pop_f52", "i_pop_f52_rank", "i_upload_year", "p_since_pub_fill", "p_gid_last", "p_gid_min5"],
    "trans": ["t_ser_cont", "t_auth_depth", "t_last_rate", "u_ser_step"],
    "arole": [f"a_{x}_{s}" for s in ("last", "hist") for x in ("idf", "cre", "later", "cof")],
    # 새 후보 출처의 점수와 출처 안 순위
    "src": ["pop52", "pop52_rank", "pub52", "pub52_rank"],
    # 1차 검사를 통과한 base 모델 점수
    "eall": ["ease_all", "ease_all_rank"],
    # item, user 묶음에서 데이터 끝 기준 feature를 fold 사이 같은 척도로 바꾼 것(norm)
    "item_n": ["i_pop", "i_pop180_s", "i_review", "i_pages", "i_pubyear", "i_desc", "i_format", "i_pubgroup"],
    "user_n": ["u_len", "u_span", "u_gap", "u_block", "u_dateonly", "u_lastreview", "u_to_end_q", "u_group"],
    "ials": ["ials", "ials_rank"],
    # 간격 조건부 SASRec의 마지막 위치 구간별 점수
    "gap": [f"gap_b{j}{x}" for j in range(1, 6) for x in ("", "_rank")],
    # GRU4Rec 계열 점수
    "gru": ["gru", "gru_rank"],
    # 데이터 맞춤 SASRec 점수
    "sas14": ["sas14", "sas14_rank"],
    # A2 위 주 변형 출력(sas14 자리 교체)과 그 logit의 attribute 몫(전체 logit에서 ID 몫을 뺀 것)
    "sas17": ["sas17", "sas17_rank"],
    "sas17a": ["sas17a", "sas17a_rank"],
    # CF 집계 전처리를 건 전체 이력 EASE 출력(eall 옆에 더하거나 eall 자리에 넣는다)
    "ease26": ["ease26", "ease26_rank"],
    "pop17": [f"p17_{w}{x}" for w in ("b4", "f13", "f52") for x in ("", "_rank")],
    "cmp": ["c_ser_order", "c_ser_n", "c_top_ser", "c_top_auth", "c_top_cos"],
    "seq": [f"s_{x}{d}_j{j}" for d, js in ((1, (1, 2, 3)), (2, (1,))) for j in js for x in ("n", "p")],
    "ret": ["i_ret30", "i_ret30_share", "i_ret365"],
    "gpop": ["gp_grp", "gp_grp_rank", "gp_pub", "gp_pub_rank"],
    "clu": ["p_clu_last", "p_clu_other", "p_clu_win_last", "u_clu_div"],
    # 리뷰 묶음
    "rva": ["a_rv_mean", "a_rv_last", "u_rv_n"],
    "rvb": ["b_rv_umean", "b_rv_ulast", "b_rv_lastbook", "b_rv_m5", "i_rv_n"],
    "rvc": ["c_rv_ser", "c_rv_auth", "u_rv_len"],
    # LLM 책 속성 묶음과 규칙 대조군
    "lser": ["l_ser_cnt", "l_ser_last", "l_vol_diff", "l_side", "l_kind", "l_next_tpb", "l_in_tpb", "l_mismatch"],
    "lgen": [f"lg_{n}_{x}" for n in ("gen", "sub", "mood", "thm") for x in ("mean", "max", "lift")]
            + ["lg_gen5_mean", "lg_gen365_mean", "lg_ent", "lg_gen_lastov"],
    "lfr": ["lf_fr_cnt", "lf_fr_last", "lf_ev_cnt", "lf_ev_last", "lf_chr_max"],
    "lmisc": ["lm_work_cnt", "lm_work_last", "lm_fmt", "lm_fmt_match", "lm_pub_cnt", "lm_pub_last", "lm_aud", "lm_aud_cnt",
              "lm_award", "lm_neg_next", "lm_pos_next"],
    "lrule": ["r_ser_cnt", "r_ser_last", "r_tiein", "r_award"],
    # 고친 시리즈 키 묶음. 키와 상관없는 lser 열 넷은 그대로 쓴다
    "lser2": ["l2_ser_cnt", "l2_ser_last", "l2_vol_diff", "l_side", "l_kind", "l_next_tpb", "l_in_tpb"],
    "lstem": ["l3_ser_cnt", "l3_ser_last", "l3_vol_diff", "l_side", "l_kind", "l_next_tpb", "l_in_tpb"],
    "ugap": [f"ug_{x}" for x in UGAP_COLS],
    "ugapx": [f"ux_{x}" for x in UGAP_COLS],
    # 표지 cosine 묶음
    "img": ["p_img_last", "p_img_m5", "p_img_max20"],
    "nest": ["nest", "nest_rank"],
    "tg": ["tg", "tg_rank"],
    "daa": ["daa", "daa_rank"],
    # 사용자 인기 성향 묶음
    "upop": ["up_mean", "up_sd", "up_q10", "up_q50", "up_q90", "up_tail", "up_head", "up_tailc", "up_m20", "ua_mean", "upg_mean",
             "pp_diff", "pp_z", "pp_diff20", "pp_pct", "pp_cls", "pa_diff", "pa_pct", "pg_diff", "pg_pct"],
    # 후보 전체 EASE 원점수 묶음
    "efull": ["efall", "efall_rank", "eflast", "eflast_rank"],
    # 후보 전체 CEASE 원점수 묶음
    "cefull": ["cefall", "cefall_rank", "ceflast", "ceflast_rank"],
    "cfull": ["frp3", "frp3_rank", "fiknn", "fiknn_rank", "fe036", "fe036_rank"],
    # cfull의 RP3beta, ItemKNN을 격자로 고른 값으로 바꾼 판과 transition, EASE 변형 열
    "cfullt": ["frp3t", "frp3t_rank", "fiknnt", "fiknnt_rank", "fe036", "fe036_rank"],
    "cfx": ["fe036g1", "fe036g1_rank", "efall2", "efall2_rank"],
    # 후보 전체 A2 확률 묶음과 sas14 값이 있는 행에만 준 대조 묶음
    "a2full": ["fa2", "fa2_rank"],
    "a2fs": ["fa2s", "fa2s_rank"],
    "csls": ["fcs10", "fcs10_rank", "fcsb", "fcsb_rank", "fcs10_last"],
    # 이력 저자의 다음 출간작 묶음
    "anext": ["an_rank", "an_n", "an_rank_ns", "an_new_rank", "an_latest", "an_rank_ed", "an_rank_fill", "an_gid_rank", "an_any_rank",
              "an_pub_same", "an_cont", "an_ustep", "an_fresh_u", "an_fresh_x"],
    # fine-tune 텍스트 cross-encoder 묶음
    "xenc": ["xenc", "xenc_rank", "xenc_gap", "xenc_nodesc", "xenc_sasdiff"],
    # 같은 시리즈 독서 경로, 새 시리즈 입문 빈도, 탐색 전이, 새 시리즈 진입 성향 묶음
    "serpath": ["sp_ratio", "sp_n", "sp_rank", "ent_ratio", "ent_n", "ent_rank", "xt_last", "xt_l20", "xt_in", "ue_min_rate", "ue_n",
                "ue_gap_n", "ue_gap_d", "ue_open"],
    # serpath의 변형 열
    "serpath2": ["sib_last", "sib_l20", "sib_rank", "sp52_ratio", "sp52_n", "sp52_rank", "ent52_ratio", "ent52_n", "ent52_rank",
                 "spg_ratio", "spg_n", "spg_rank"],
    # 선도자 점수와 벌점 시점 인기 묶음
    "lead": ["ld_score", "ld_rank", "ld_max", "ld_n"],
    "ptail": ["pt_score", "pt_rank", "pt_cnt"],
    # 다중 출발점 합의와 공동 독자 수 분포 묶음
    "mhit": [f"mh_{t}_{x}" for t in ("rp3", "iknn", "tr") for x in ("n", "n5", "boost", "boostp", "boostu", "top")],
    "coc": [f"{p}_{x}" for p in ("co", "con") for x in ("max", "min", "mean", "med")] + ["u_auth_uniq"],
    "ctail": ["ct_score", "ct_rank", "ct_max", "ct_n", "ct_post", "ct_new"],
    "ical": ["cb_cr", "cb_npos", "cb_sas_pct", "cb_sas_lr", "cb_bl_pct", "cb_bl_lr", "cb_ef_pct", "cb_ef_lr"],
}

# 묶음 단위 관심 지속(experiments/bpers.py). 창은 이력 끝 권 수와 사용자 마지막 기록 기준 일 수,
# 지속 GBDT 정답 창은 권 수다
BP_WIN_POS, BP_WIN_DAY, BP_WINDOWS = (10, 50), (30, 180, 365), (1, 3)
BP_STATS = ["n", "gp", "gb", "gd", *(f"n{w}" for w in BP_WIN_POS), *(f"w{w}" for w in BP_WIN_DAY), "dj", "dd", "dp", "run"]
BP_UNITS_A, BP_UNITS_B, BP_UNITS_C = ("ser", "auth", "pub"), ("ser", "auth", "pub", "clu"), ("ser0", "auth2", "clu", "evt", "chr")
GROUPS.update({
    "bpa": [f"ba_{u}_{s}" for u in BP_UNITS_A for s in BP_STATS]
           + ["ba_ser_unread", "ba_ser_pubgap", "ba_ser_pubnew", "ba_u_gmin", "ba_u_gmed", "ba_u_gsame"],
    "bpb": [f"bb_{u}_p{w}" for u in BP_UNITS_B for w in BP_WINDOWS] + ["bb_ser_p1_unread"],
    "bpc": [f"bc_{u}_{s}" for u in BP_UNITS_C for s in BP_STATS],
    "bpd": ["bd_ser_ret", "bd_auth_ret", "bd_u_ser_ret", "bd_u_auth_ret"],
})


# 학습 설정. base는 처음 정한 값이고, slow는 base가 83회에서 멈춰 규제를 늘린 것이다
PARAMS = {
    "base": dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, min_child_samples=100),
    "slow": dict(objective="lambdarank", learning_rate=0.02, num_leaves=31, min_child_samples=500, reg_lambda=10),
    "wide": dict(objective="lambdarank", learning_rate=0.03, num_leaves=127, min_child_samples=200, reg_lambda=10),
    "binary": dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=500, reg_lambda=10),
    # objective 비교. LightGBM lambdarank_truncation_level 기본값은 30이다
    "xendcg": dict(objective="rank_xendcg", learning_rate=0.02, num_leaves=31, min_child_samples=500, reg_lambda=10),
    "trunc20": dict(objective="lambdarank", learning_rate=0.02, num_leaves=31, min_child_samples=500, reg_lambda=10,
                    lambdarank_truncation_level=20),
    "trunc60": dict(objective="lambdarank", learning_rate=0.02, num_leaves=31, min_child_samples=500, reg_lambda=10,
                    lambdarank_truncation_level=60),
}
# slow에서 한 축씩 바꾼 판
PARAMS.update({k: dict(PARAMS["slow"], **v) for k, v in {
    "s_bq": dict(bagging_by_query=True), "s_mc2k": dict(min_child_samples=2000), "s_mc8k": dict(min_child_samples=8000),
    "s_l1": dict(reg_lambda=1), "s_l30": dict(reg_lambda=30), "s_l100": dict(reg_lambda=100), "s_ffn5": dict(feature_fraction_bynode=0.5),
    "s_nonorm": dict(lambdarank_norm=False), "s_tr100": dict(lambdarank_truncation_level=100),
    "s_tr370": dict(lambdarank_truncation_level=370), "s_l300": dict(reg_lambda=300)}.items()})


def rescale(out, k):
    """데이터 끝 기준 feature를 fold 사이에서 같은 척도로 바꾼다(results/feat_drift.log에서 fold마다 한쪽으로 움직였다).
    i_pop180은 fold 입력 끝 180일 기록 중 비율, u_to_end는 fold 안 사용자 백분위다. DRY=1이면 분포만 내고 저장하지 않는다."""
    c = pd.read_pickle(out / f"cand{k}.pkl")
    hist, _ = leave_last_out(load_interactions(), k)
    n180 = (hist.ts > hist.ts.max() - 180 * 86400.0).sum()
    c["i_pop180_s"] = (c.i_pop180 / n180).astype(np.float32)
    ue = c.groupby("u").u_to_end.first()
    c["u_to_end_q"] = ue.rank(pct=True).reindex(c.u).to_numpy().astype(np.float32)
    for n in ("i_pop180_s", "u_to_end_q"):
        x = c[n].to_numpy(np.float64)
        print(f"fold{k} {n}: 평균 {x.mean():.3g}, 분위수 " + " ".join(f"{np.quantile(x, q):.3g}" for q in (0.1, 0.5, 0.9)), flush=True)
    if os.environ.get("DRY") != "1":
        c.to_pickle(out / f"cand{k}.pkl")


# feat가 후보 표에 붙이는 base 모델 출력(results/ 아래 경로)
FEAT_FILES = {"ease_all": "ease_var/ease_all_top{k}.npz", "ials": "ials/ials_top{k}.npz",
              "ease26": os.environ.get("EASE26", "cf_prep") + "/ease26_top{k}.npz",
              **{f"gap_b{j}": f"sasrec_gap/top{{k}}_gap_b{j}.npz" for j in range(1, 6)},
              "gru": "gru4rec/top{k}_" + os.environ.get("GRU", "g512_d5") + ".npz",
              "sas14": "sasrec_tune/top{k}_" + os.environ.get("SAS14", "p14_a3") + "{s}.npz",
              **{n: "sasrec_tune/top{k}_" + os.environ.get("SAS17", "p17_main") + "{s}.npz" for n in ("sas17", "sas17a")},
              # 첫 등장 둥지 SASRec의 r1 책 점수(experiments/nest_model.py, 확률이라 softmax하지 않는다)
              "nest": os.environ.get("NEST_DIR", "nest") + "/top{k}_" + os.environ.get("NEST", "a1_r1") + "{s}.npz",
              # A2에 시간 감쇠 전이 기억이나 그래프 평활을 더한 SASRec(experiments/sasrec_tune.py p101_tg)
              "tg": "sasrec_tune/top{k}_" + os.environ.get("TG", "p101_tg") + "{s}.npz",
              # 학습 target을 다음 K개 기록 중 하나로 둔 DenseAA SASRec(experiments/sasrec_tune.py p102_daa)
              "daa": "sasrec_tune/top{k}_" + os.environ.get("DAA", "p102_daa") + "{s}.npz"}
# logit을 내는 SASRec 계열은 sas 묶음처럼 softmax로 나눈다
FEAT_SOFTMAX = {*(f"gap_b{j}" for j in range(1, 6)), "gru", "sas14", "sas17", "sas17a", "tg", "daa"}
# seed 0-2 출력의 softmax를 1/3씩 더하는 모델
FEAT_SEEDS = {"sas14", "sas17", "sas17a", "nest", "tg", "daa"}
# 출력의 scores에서 id_scores를 뺀 attribute 몫을 쓰는 묶음(logit 나누기)
FEAT_ATTR_PART = {"sas17a"}


def feat(out, k):
    """FEAT에 적은 모델의 사용자 안 정규화 점수와 순위를 cand{k}.pkl에 붙인다(후보 풀은 그대로)."""
    users = np.load(out / f"y{k}.npz")["users"]
    c = pd.read_pickle(out / f"cand{k}.pkl")
    for n in os.environ["FEAT"].split(","):
        parts = []
        for sfx in (SEEDS if n in FEAT_SEEDS else [None]):
            z = np.load(R / (FEAT_FILES[n].format(k=k, s=sfx) if sfx is not None else FEAT_FILES[n].format(k=k)))
            assert (z["users"] == users).all()
            raw = z["scores"] - z["id_scores"] if n in FEAT_ATTR_PART else z["scores"]
            sc = softmax(raw) if n in FEAT_SOFTMAX else sum_norm(np.where(z["books"] >= 0, raw, 0))
            parts.append(long(z["books"], sc / (len(SEEDS) if sfx is not None else 1), n))
        s = pd.concat(parts).groupby("key", as_index=False).sum() if len(parts) > 1 else parts[0]
        c = c.drop(columns=[x for x in (n, n + "_rank") if x in c])
        c = c.assign(key=c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy()).merge(s, on="key", how="left")
        c[n + "_rank"] = c.groupby("u")[n].rank(ascending=False, method="first")
        c = c.drop(columns="key")
        print(f"fold{k} {n}: 후보 중 점수가 있는 비율 {c[n].notna().mean():.3f}", flush=True)
    # 다른 학습이 같은 후보 표를 읽는 중일 수 있어 새 파일로 쓴 뒤 바꿔 끼운다
    c.to_pickle(out / f"cand{k}.pkl.tmp")
    os.replace(out / f"cand{k}.pkl.tmp", out / f"cand{k}.pkl")


def xenc(out, k):
    """fine-tune 텍스트 cross-encoder 묶음. cross-encoder(이 저장소에 만드는 코드가 없다)가 채점한 blend 상위 50권만 값이 있고
    나머지 후보는 결측이다. xenc는 yes와 no logit 차이, xenc_rank는 채점한 책 안 순위, xenc_gap은 사용자 최고점과의 차이,
    xenc_nodesc는 description이 없는 책, xenc_sasdiff는 채점한 책 안 sas14 순위에서 xenc 순위를 뺀 값이다.
    XENC_DIR로 채점 폴더를 바꾸고(표본은 results/xenc_sample), XENC_DRY=1이면 후보 표를 쓰지 않고 분포만 낸다."""
    X = Path(os.environ.get("XENC_DIR", "results/xenc"))
    z = np.load(X / f"jobs{k}.npz")
    assert (z["users"] == np.load(out / f"y{k}.npz")["users"]).all()
    s = pd.Series(np.load(X / f"score{k}.npy"), index=z["u"].astype(np.int64) * N_ITEMS + z["book"])
    c = pd.read_pickle(out / f"cand{k}.pkl")
    c = c.drop(columns=[x for x in GROUPS["xenc"] if x in c])
    x = s.reindex(c.u.to_numpy().astype(np.int64) * N_ITEMS + c.book.to_numpy()).to_numpy()
    c["xenc"] = x.astype(np.float32)
    g = c.groupby("u").xenc
    c["xenc_rank"] = g.rank(ascending=False, method="first").astype(np.float32)
    c["xenc_gap"] = (c.xenc - g.transform("max")).astype(np.float32)
    bk = load_books(clean=True).sort_values("book_id")
    nod = bk.description.fillna("").str.strip().eq("").to_numpy()  # cross-encoder 입력에 description이 없는 책
    c["xenc_nodesc"] = np.where(np.isnan(x), np.nan, nod[c.book.to_numpy()]).astype(np.float32)
    sas_in = c.sas14.where(c.xenc.notna()).groupby(c.u).rank(ascending=False, method="first")
    c["xenc_sasdiff"] = (sas_in - c.xenc_rank).astype(np.float32)
    lab = c.label == 1
    print(f"fold{k} xenc 끝, 채점 행 {len(s):,} 중 후보 표에 붙은 행 {int(c.xenc.notna().sum()):,}", flush=True)
    for nm in GROUPS["xenc"]:
        v = c[nm]
        print(f"  {nm}: 값 있는 행 {v.notna().mean():.4f}, 정답 행 중 값 있는 비율 {v[lab].notna().mean():.4f}, "
              f"정답 행 평균 {v[lab].mean():.4g}, 전체 평균 {v.mean():.4g}", flush=True)
    if os.environ.get("XENC_DRY") != "1":
        # 다른 학습이 같은 후보 표를 읽는 중일 수 있어 새 파일로 쓴 뒤 바꿔 끼운다
        c.to_pickle(out / f"cand{k}.pkl.tmp")
        os.replace(out / f"cand{k}.pkl.tmp", out / f"cand{k}.pkl")


def ndcg_from_scores(c, score, n_users):
    """사용자별 score 상위 20개 안 정답의 NDCG@20. 후보 밖 정답 사용자는 0점."""
    r = c.assign(s=score).groupby("u")["s"].rank(ascending=False, method="first").to_numpy()
    per = np.zeros(n_users)
    m = (c.label.to_numpy() == 1) & (r <= 20)
    per[c.u.to_numpy()[m]] = 1 / np.log2(r[m] + 1)
    return per


# blend 가중 격자(첫 줄은 지금 가중). 간격 0.1은 experiments/blend.py WS와 같다
W_GRID = [tuple(BLEND.values())] + [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1)) for a in range(1, 9) for b in range(1, 9) if a + b <= 9]


def wgrid(out, k):
    """후보 표의 2-hop transition, SASRec, EASE 점수로 blend 가중 격자마다 fold k NDCG@20"""
    c = pd.read_pickle(out / f"cand{k}.pkl")[["u", "label", *BLEND]]
    n = len(np.load(out / f"y{k}.npz")["users"])
    x = {m: c[m].fillna(0).to_numpy() for m in BLEND}
    for w in W_GRID:
        per = ndcg_from_scores(c, sum(wi * x[m] for wi, m in zip(w, BLEND)), n)
        print(f"fold{k} e036 {w[0]} sas {w[1]} ease {w[2]}: {per.mean():.4f}", flush=True)


# 정답과 직전 기록 간격 구간(일)과 test 추정 구성.
# 1일 이하 0.198과 30일 이상 0.44는 그 추정이고, 30일 이상은 fold1 비율로 나눴다
GAP_EDGES = [-np.inf, 1, 30, 365, np.inf]
TEST_GAP = np.array([0.198, 0.362, 0.380, 0.060])


def gap_bin(k, users):
    """fold k 사용자(users 순서)의 정답 간격 구간 번호 0-3."""
    df = load_interactions()
    hist, _ = leave_last_out(df, k)
    gap = (answer_ts(df, k).reindex(users).to_numpy() - hist.groupby("user_id").ts.max().reindex(users).to_numpy()) / 86400.0
    return pd.cut(gap, GAP_EDGES, labels=False).astype(np.int8)


# 이력 88-426건 구간(시리즈 권 가산이 이득을 낸 구간)
LONG_LEN = (88, 426)


def bp_mask(c, mode):
    """MASK 조건 밖 사용자의 bp 묶음 열을 결측으로 둔다. manga는 망가 독자, long은 이력 88-426건만 남긴다."""
    if not mode:
        return c
    keep = {"manga": c.u_group.to_numpy() == UGROUPS.index("manga"),
            "long": c.u_len.between(*LONG_LEN).to_numpy()}[mode]
    cols = [x for g in ("bpa", "bpb", "bpc", "bpd") for x in GROUPS[g] if x in c]
    c.loc[~keep, cols] = np.nan
    print(f"MASK {mode}: bp 열 {len(cols)}개를 행 {(~keep).mean():.3f}에서 결측으로 둠", flush=True)
    return c


def mlabel(out, k, p, mode):
    """학습 fold k 후보 표 p(다음 책이 후보에 있는 사용자)에 다음 책 뒤에 읽은 두 권(fold k-1, k-2 정답)을 보조 정답으로 붙인다. MLEXCL(기본 12)에 든 fold의 정답은 쓰지 않는다.
    grade는 label을 다음 책 3, 두 번째 책 2, 세 번째 책 1로 바꾼다. dup은 보조 정답이 있는 사용자의 query를 하나 복제해
    가장 가까운 보조 정답만 label 1로 두고(다음 책과 다른 보조 정답 행은 복제에서 뺀다) 복제 행 가중을 DUPW(기본 0.5)로 둔다"""
    excl = {int(x) for x in os.environ.get("MLEXCL", "12")}
    uid = np.load(out / f"y{k}.npz")["users"][p.u.to_numpy()]
    book = p.book.to_numpy()
    grade = np.where(p.label.to_numpy() == 1, 3, 0)
    answer = lambda j: pd.Series(np.load(out / f"y{j}.npz")["y"], index=np.load(out / f"y{j}.npz")["users"]).reindex(uid).to_numpy()
    for j, g in ((k - 1, 2), (k - 2, 1)):
        if j < 1 or j in excl:
            continue
        hit = (book == answer(j)) & (grade == 0)
        grade[hit] = g
        share = pd.Series(hit).groupby(p.u.to_numpy()).any().mean()
        print(f"fold{k} 표: fold{j} 정답 label {g} 행 {hit.sum():,}, 보조 정답이 후보에 있는 학습 사용자 {share:.3f}", flush=True)
    # 평가 fold 정답인 후보 행이 보조 label을 받지 않았는지
    for j in excl & {k - 1, k - 2}:
        assert not ((book == answer(j)) & np.isin(grade, (1, 2))).any()
    if mode == "grade":
        return p.assign(label=grade)
    assert mode == "dup", mode
    aux = np.where(grade == 3, 0, grade)
    best = pd.Series(aux).groupby(p.u.to_numpy()).transform("max").to_numpy()
    take = (best > 0) & ((grade == 0) | (grade == best))
    d = p[take].assign(label=(grade[take] == best[take]).astype(p.label.dtype), u=p.u.to_numpy()[take] + 500_000,
                       w=np.float32(os.environ.get("DUPW", "0.5")))
    print(f"fold{k} 표: 복제 query {d.u.nunique():,}개, 복제 행 {len(d):,}", flush=True)
    return pd.concat([p.assign(w=np.float32(1)), d], ignore_index=True)


# fit이 feature 밖에서 읽는 열(query, 정답, blend 순위와 점수, MASK 조건)
FIT_KEYS = ["u", "book", "label", "blend", "blend_rank", "u_group", "u_len"]


class MapUnpickler(pickle._Unpickler):
    """큰 배열을 메모리에 올리지 않고 파일에 잇는다. 쓴 열만 디스크에서 읽힌다"""
    dispatch = dict(pickle._Unpickler.dispatch)

    def __init__(self, f):
        super().__init__(f)
        self.f, self.m = f, memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))

    def load_array(self):
        n = int.from_bytes(self.read(8), "little")
        if self._unframer.current_frame is None:
            p = self.f.tell()
            self.f.seek(p + n)
            self.append(self.m[p:p + n])
        else:
            b = bytearray(n)
            self.readinto(b)
            self.append(b)

    dispatch[pickle.BYTEARRAY8[0]] = load_array


def read_cand(out, k, need):
    """후보 표 cand{k}.pkl에서 need 열만 남긴다. 표에 없는 열은 따로 쓴 열 파일(cand{k}_side_*.pkl)에서 같은 행 순서로 붙인다"""
    with open(out / f"cand{k}.pkl", "rb") as f:
        c = MapUnpickler(f).load()
    for f in sorted(out.glob(f"cand{k}_side_*.pkl")) if any(x not in c for x in need) else []:
        sd = pd.read_pickle(f)
        assert (sd.u.to_numpy() == c.u.to_numpy()).all() and (sd.book.to_numpy() == c.book.to_numpy()).all(), f
        for x in sd.columns.drop(["u", "book"]):
            if x in need and x not in c:
                c[x] = sd[x].to_numpy()
    return pd.DataFrame({x: c[x] for x in need if x in c}, copy=False)


def fit(out, name, params, groups, seed=0):
    import lightgbm as lgb

    feats = [f for g in groups for f in GROUPS[g]]

    def read(k):
        # 후보 표는 fit이 쓰지 않는 열까지 500개 넘게 담고 있어 읽은 직후 쓰는 열만 남긴다(값과 행 순서는 그대로)
        return read_cand(out, k, list(dict.fromkeys(FIT_KEYS + feats + (["i_pop"] if os.environ.get("CORE5") == "1" else []))))
    rng = np.random.default_rng(seed)
    gapw, gapf, save2 = os.environ.get("GAPW"), os.environ.get("GAPF") == "1", os.environ.get("SAVE2") == "1"
    if gapf:
        feats = feats + ["g"]
    if gapw == "fold1":
        target = np.bincount(gap_bin(1, np.load(out / "y1.npz")["users"]), minlength=len(TEST_GAP)) / len(np.load(out / "y1.npz")["users"])
        print(f"GAPW=fold1 목표 구성 {np.round(target, 3)}", flush=True)
    elif gapw:
        target = TEST_GAP
    foldw = os.environ.get("FOLDW")
    assert not (foldw and gapw)
    # 보조 정답 label. LGAIN은 쉼표로 적은 label_gain이다
    ml, lg = os.environ.get("MLABEL"), os.environ.get("LGAIN")
    assert not (ml == "dup" and (foldw or gapw))
    gain = {"label_gain": [float(x) for x in lg.split(",")]} if lg else {}
    train_folds = sorted(map(int, os.environ.get("TRAIN", "346")))
    # 여러 학습 fold는 사용자 위치에 fold별 offset을 더해 query를 나눈다
    parts = []
    # group 크기를 u 순으로 세므로 fold도 offset 오름차순으로 이어 붙인다
    # CORE5=1이면 fold 입력에서 5회 미만이 된 책(test 입력에는 없다) 후보를 학습과 멈춤용 fold2에서 빼고,
    # 그 책이 정답인 사용자는 정답 행이 없어져 빠진다. 난수와 멈춤 사용자 표본이 기준 판과 같도록 표본을 뽑은 뒤에 뺀다
    core5 = os.environ.get("CORE5") == "1"

    def drop_low(x, what):
        n0, q0 = len(x), x.u.nunique()
        x = x[x.i_pop >= 5]
        x = x[x.groupby("u").label.transform("max") >= 1]
        print(f"CORE5: {what} 행 {n0:,}에서 {len(x):,}, query {q0:,}에서 {x.u.nunique():,}", flush=True)
        return x
    for k in train_folds:
        p = read(k)
        p = p[p.groupby("u").label.transform("max") == 1]
        if ml:
            p = mlabel(out, k, p, ml)
        if gapw or gapf:
            gb = gap_bin(k, np.load(out / f"y{k}.npz")["users"])[p.u.to_numpy()]
        if gapw:
            share = pd.Series(gb).groupby(p.u.to_numpy()).first().value_counts(normalize=True).sort_index()
            w = target / share.reindex(range(len(TEST_GAP))).to_numpy()
            print(f"fold{k} 학습 사용자 간격 구성 {np.round(share.to_numpy(), 3)}, 가중 {np.round(w, 2)}", flush=True)
            p = p.assign(w=w[gb])
        if gapf:
            p = p.assign(g=gb.astype(np.float32))
        if foldw:
            wk = float(foldw) ** (k - train_folds[0])
            print(f"fold{k} 학습 행 가중 {wk:.4f}", flush=True)
            p = p.assign(w=np.float32(wk))
        parts.append(p.assign(u=p.u + k * 1_000_000))
    tr = pd.concat(parts, ignore_index=True)
    # 상위 50개(blend 순)는 모두, 나머지 negative는 NEG 비율만 학습에 쓴다
    # 복제 query 행(MLABEL=dup)은 따로 만든 난수를 써서 원래 행의 난수와 fold2 early stopping 사용자가 기준 판과 같게 둔다
    orig = tr.u.to_numpy() % 1_000_000 < 500_000
    r = np.empty(len(tr))
    r[orig] = rng.random(orig.sum())
    r[~orig] = np.random.default_rng(seed + 1).random((~orig).sum())
    keep = (tr.label >= 1) | (tr.blend_rank <= 50) | (r < float(os.environ.get("NEG", "1")))
    tr = bp_mask(tr[keep], os.environ.get("MASK"))
    if core5:
        tr = drop_low(tr, "학습")
    assert (np.diff(tr.u.to_numpy()) >= 0).all()
    def load2():
        c = read(2)
        if gapf:
            c["g"] = gap_bin(2, np.load(out / "y2.npz")["users"])[c.u.to_numpy()].astype(np.float32)
        return c
    # FIXIT=n이면 멈춤용 fold2 없이 n회 학습한다. fold2를 학습 fold에 넣을 때 쓴다
    fixit = os.environ.get("FIXIT")
    if fixit:
        assert params != "yetirank" and not (save2 or gapf or gapw or ml == "dup")
    else:
        c2 = load2()
        va = c2[c2.groupby("u").label.transform("max") == 1]
        va = bp_mask(va[va.u.isin(rng.choice(va.u.unique(), int(os.environ.get("ESN", "15000")), replace=False))].copy(), os.environ.get("MASK"))
        if core5:
            va = drop_low(va, "멈춤용 fold2")
        # fold2 후보 표 전체는 학습 중 메모리를 줄이려고 버리고 채점할 때 다시 읽는다
        del c2
    if fixit:
        model = lgb.LGBMRanker(metric="ndcg", eval_at=[20], n_estimators=int(fixit), subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, n_jobs=int(os.environ.get("NJ", "24")), verbose=-1, deterministic=True,
                               force_row_wise=True, **PARAMS[params], **gain)
        model.fit(tr[feats], tr.label, group=tr.groupby("u").size().to_numpy())
        best_iter, predict = int(fixit), model.predict
    elif params == "yetirank":
        from catboost import CatBoostRanker, Pool

        # 하이퍼파라미터는 CatBoost 기본값이고 트리 수만 early stopping으로 고른다(Lyzhin et al., ICML 2023 기본값 비교).
        # 트리 상한은 CB_ITERS(기본 LightGBM 쪽과 같은 10000), 인내는 ESR(기본 500)이다.
        if os.environ.get("CB_GPU") == "1":
            # CatBoost GPU는 query 하나에 1023행까지라(CatBoostError 메시지) blend 1000위 밖 행을 라벨과 상관없이 뺀다.
            # 정답 행만 남기면 blend_rank가 큰 행이 정답이라는 누수를 배운다
            n0 = len(tr)
            tr = tr[tr.blend_rank <= 1000]
            va = va[va.blend_rank <= 1000]
            print(f"CB_GPU: 학습 행 {n0:,}에서 {len(tr):,}, 최대 query {tr.groupby('u').size().max()}", flush=True)
        model = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=20", iterations=int(os.environ.get("CB_ITERS", "10000")),
                               od_type="Iter", od_wait=int(os.environ.get("ESR", "500")), random_seed=seed, thread_count=int(os.environ.get("NJ", "24")),
                               verbose=100, **({"task_type": "GPU", "devices": "0"} if os.environ.get("CB_GPU") == "1" else {}))
        model.fit(Pool(tr[feats], tr.label, group_id=tr.u), eval_set=Pool(va[feats], va.label, group_id=va.u),
                  use_best_model=True)
        best_iter, predict = model.get_best_iteration(), model.predict
    else:
        model = lgb.LGBMRanker(metric="ndcg", eval_at=[20], n_estimators=10000, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, n_jobs=int(os.environ.get("NJ", "24")), verbose=-1, deterministic=True,
                               force_row_wise=True, **PARAMS[params], **gain)
        model.fit(tr[feats], tr.label, group=tr.groupby("u").size().to_numpy(), sample_weight=tr.w if (gapw or foldw or ml == "dup") else None,
                  eval_set=[(va[feats], va.label)], eval_group=[va.groupby("u").size().to_numpy()],
                  callbacks=[lgb.early_stopping(int(os.environ.get("ESR", "500")), verbose=False), lgb.log_evaluation(100)])
        best_iter = model.best_iteration_
        predict = lambda x: model.predict(x, num_iteration=best_iter)
    print(f"{name}: 학습 {len(tr):,}행, best iteration {best_iter}", flush=True)
    del tr
    te = bp_mask(read(1), os.environ.get("MASK"))
    n = len(np.load(out / "y1.npz")["users"])
    if gapf:
        te["g"] = gap_bin(1, np.load(out / "y1.npz")["users"])[te.u.to_numpy()].astype(np.float32)
    pred = predict(te[feats])
    np.save(out / f"fold1_{name}_pred.npy", pred.astype(np.float32))
    per = ndcg_from_scores(te, pred, n)
    base = ndcg_from_scores(te, te.blend.to_numpy(), n)
    d = paired([per], [base])
    print(f"{name}: fold1 NDCG@20 {per.mean():.4f}, 기준 blend {base.mean():.4f}, 차이 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
    if ref := os.environ.get("REF"):
        d = paired([per], [np.load(out / f"fold1_{ref}.npy")])
        print(f"{name}: {ref} 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
    if params != "yetirank":
        imp = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
        print((imp / imp.sum()).round(3).head(15).to_string(), flush=True)
    np.save(out / f"fold1_{name}.npy", per)
    if gapf:
        for j in range(len(TEST_GAP)):
            np.save(out / f"fold1_{name}_g{j}_pred.npy", predict(te[feats].assign(g=np.float32(j))).astype(np.float32))
    if save2 or gapf:
        np.save(out / f"fold2_{name}_es.npy", va.u.unique())
        del te
        c2 = bp_mask(load2(), os.environ.get("MASK"))
        if save2:
            np.save(out / f"fold2_{name}_pred.npy", predict(c2[feats]).astype(np.float32))
        if gapf:
            for j in range(len(TEST_GAP)):
                np.save(out / f"fold2_{name}_g{j}_pred.npy", predict(c2[feats].assign(g=np.float32(j))).astype(np.float32))
            print(f"{name}: fold1, fold2 구간별 채점 저장", flush=True)
    # SCORE=3처럼 주면 학습에 쓰지 않은 fold 후보 표도 채점한다(cross-fit)
    for k in map(int, os.environ.get("SCORE", "")):
        assert k not in train_folds
        c = bp_mask(read(k), os.environ.get("MASK"))
        np.save(out / f"fold{k}_{name}_pred.npy", predict(c[feats]).astype(np.float32))
        print(f"{name}: fold{k} 채점 저장 {len(c):,}행", flush=True)
        del c


def seedavg(out, names):
    """fit이 남긴 fold1 예측을 사용자 안 순위로 바꿔 평균한 NDCG@20과, seed마다 단독 점수와 짝지은 차이."""
    te = pd.read_pickle(out / "cand1.pkl")[["u", "label"]]
    n = len(np.load(out / "y1.npz")["users"])
    g = te.u.to_numpy()
    rank = sum(pd.Series(np.load(out / f"fold1_{m}_pred.npy")).groupby(g).rank(ascending=False, method="average").to_numpy()
               for m in names) / len(names)
    per = ndcg_from_scores(te, -rank, n)
    np.save(out / f"fold1_{names[0]}_avg.npy", per)
    print(f"seed 평균 {'+'.join(names)}: fold1 NDCG@20 {per.mean():.4f}", flush=True)
    for m in names:
        d = paired([per], [np.load(out / f"fold1_{m}.npy")])
        print(f"  {m} 단독 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)
    if ref := os.environ.get("REF"):
        d = paired([per], [np.load(out / f"fold1_{ref}.npy")])
        print(f"  {ref} 대비 {d['mean']:+.4f} se {d['se']:.4f}", flush=True)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    folds = tuple(map(int, os.environ.get("FOLDS", "321")))
    if cmd == "build":
        for k in folds:
            build(out, k)
    elif cmd == "norm":
        for k in folds:
            rescale(out, k)
    elif cmd == "feat":
        for k in folds:
            feat(out, k)
    elif cmd == "wgrid":
        for k in folds:
            wgrid(out, k)
    elif cmd == "seedavg":
        seedavg(out, sys.argv[3:])
    elif cmd in ("ctx", "seq", "prev", "ustat", "tpop", "trans", "arole", "pop17", "ret", "gpop", "clu", "rv", "llm", "llm_rule", "ugap", "llm2",
                 "img", "upop", "efull", "cfull", "csls", "anext", "lead", "ptail", "mhit", "ctail", "ical", "cefull", "a2full", "serpath", "xenc", "cfullt",
                 "serpath2"):
        for k in folds:
            {"ctx": ctx, "seq": seq, "prev": prev, "ustat": ustat, "tpop": tpop, "trans": trans, "arole": arole,
             "pop17": pop17, "ret": ret, "gpop": gpop, "clu": clu, "rv": rv, "llm": llm, "llm_rule": llm_rule, "ugap": ugap,
             "llm2": llm2, "img": img, "upop": upop, "efull": efull, "cfull": cfull, "csls": csls, "anext": anext, "lead": lead, "ptail": ptail,
             "mhit": mhit, "ctail": ctail, "ical": ical, "cefull": cefull, "a2full": a2full, "serpath": serpath, "xenc": xenc, "cfullt": cfullt,
             "serpath2": serpath2}[cmd](out, k)
    else:
        fit(out, sys.argv[3], sys.argv[4], sys.argv[5:] or ["model"], seed=int(os.environ.get("SEED", "0")))
