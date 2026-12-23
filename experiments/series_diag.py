"""같은 시리즈 권 교체 상한과 새 시리즈 입문권 대상 진단.

로컬 기준 reranker(alp14l100 seed 0-2 사용자 안 순위 평균)의 fold1, fold2 후보 순위에서 다섯 가지를 센다. 시리즈는 regex 키(src.features.parse_series)다.
1. 정답이 1위와 같은 시리즈이고 2-30위인 사용자 수와, 그 정답을 1위로 올렸을 때 fold 전체 NDCG@20 상한.
   그중 정답이 사용자가 읽은 그 시리즈 최대 권의 다음 권인 비율(권 번호 규칙의 대조)
2. 정답 위치(1위, 2-20위, 21위 밖, 후보 밖)별로 정답이 이력 밖 시리즈의 최소 권인 사용자 수와 놓친 NDCG@20
3. 사용자마다 후보 가운데 이력 밖 시리즈 최소 권의 수, 그런 정답이 그 안에서 모델 점수 1위인 비율
4. 그 정답 행과 같은 사용자의 다른 이력 밖 최소 권 후보의 둥지 순위(nest_rank) 분포
5. 후보 밖 정답이 base 출처 상위 100권 안에 있는 비율과 출처별 순위 중앙값
서버 CPU: python -u -W ignore -m experiments.series_diag results/rerank3 alp14l100   (결과 results/series_diag.json)
같은 시리즈 1위 올리기 후처리: python -u -W ignore -m experiments.series_diag results/rerank3 post alp14l100 alp14 alp14l100sp
  (첫 이름 완성본의 fold2 A로 규칙과 M을 고르고 모든 이름의 fold1, fold2 A, B 차이를 낸다. 결과 results/series_post.json)
FOLDS(기본 12)로 fold를 고르고, 표본 실행은 CAND로 후보 표 폴더를 바꾼다(출처 파일은 그 폴더의 상위 폴더에서 찾고 없으면 건너뛴다).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.gap_prior import metrics, ranks, seedrank, split2
from src.data import load_books, load_interactions
from src.features import parse_series, reverse_tie_blocks
from src.split import leave_last_out

SEEDS = ("", "_s1", "_s2")
SOURCES = {"e036": "blend/e036_top{k}.npz", "ease": "ease/ease100_top{k}.npz", "rp3": "cf_blend/rp3_top{k}.npz",
           "iknn": "cf_blend/knn_top{k}.npz", "txt_last": "text_emb/last_top{k}.npz", "txt_u20": "text_emb/u20_top{k}.npz",
           "ease_all": "ease_var/ease_all_top{k}.npz", "sas_window": "sasrec_tune/top{k}_len200_drop02_window.npz",
           "sas_a2": "sasrec_tune/top{k}_p14_a2.npz", "nest": "nest/top{k}_a1_r1.npz"}
# 같은 시리즈 권 교체를 보는 순위 끝
SWAP_MAX = 30
# 1위 올리기 후처리의 규칙과 순위 끝 M
POST_RULES = ("next", "lower", "path")
POST_M = (2, 3, 5, 10, 20, 30, 50, 100)


def series_of_books():
    bk = load_books()
    assert (bk.book_id.to_numpy() == np.arange(len(bk))).all()
    ps = [parse_series(t) for t in bk.title]
    key = np.array([p[0] if p else None for p in ps], dtype=object)
    vol = np.array([p[1] if p else np.nan for p in ps])
    minvol = pd.Series(vol).groupby(pd.Series(key)).transform("min").to_numpy()
    return key, vol, minvol


def gain(r):
    """정답을 1위로 올렸을 때 그 사용자의 NDCG@20 증가"""
    return 1 - np.where(r <= 20, 1 / np.log2(np.minimum(r, 20) + 1), 0.0)


def fold(out, name, k, df, key, vol, minvol):
    users = np.load(out / f"y{k}.npz")["users"]
    n = len(users)
    hist, target = leave_last_out(df, k)
    tgt = target.reindex(users)
    assert tgt.notna().all()
    tgt = tgt.to_numpy().astype(int)
    pos = pd.Series(np.arange(n), index=users)
    hu = pos.reindex(hist.user_id).to_numpy()
    ok = ~np.isnan(hu)
    h = pd.DataFrame({"u": hu[ok].astype(int), "book": hist.book_id.to_numpy()[ok]})
    h["key"] = key[h.book]
    h["vol"] = vol[h.book]
    seen_ser = h.dropna(subset=["key"]).groupby(["u", "key"]).vol.max()
    seen_pairs = set(seen_ser.index)

    c = pd.read_pickle(out / f"cand{k}.pkl")[["u", "book", "label", "nest_rank"]]
    u, book = c.u.to_numpy(), c.book.to_numpy()
    score = seedrank(u, [np.load(out / f"fold{k}_{name}{s}_pred.npy") for s in SEEDS])
    r = pd.Series(score).groupby(u).rank(ascending=False, method="first").to_numpy()
    m = c.label.to_numpy() == 1
    ans_r = np.full(n, np.inf)
    ans_r[u[m]] = r[m]
    top1 = np.full(n, -1)
    top1[u[r == 1]] = book[r == 1]
    rep = {"users": int(n)}

    # 1. 같은 시리즈 권 교체 상한
    ak = key[tgt]
    tk = np.where(top1 >= 0, key[np.maximum(top1, 0)], None)
    same = (ans_r >= 2) & (ans_r <= SWAP_MAX) & pd.notna(ak) & pd.notna(tk) & (ak == tk)
    nxt = np.array([vol[tgt[i]] == seen_ser.get((i, ak[i]), np.nan) + 1 for i in np.flatnonzero(same)], dtype=bool)
    rep["swap"] = {"사용자": int(same.sum()), "2-20위": int((same & (ans_r <= 20)).sum()),
                   "NDCG@20 상한": float(gain(ans_r[same]).sum() / n), "다음 권 비율": float(nxt.mean()) if len(nxt) else None}

    # 2. 정답이 이력 밖 시리즈 최소 권인 사용자
    new_ser = np.array([pd.notna(ak[i]) and (i, ak[i]) not in seen_pairs for i in range(n)])
    is_min = new_ser & (vol[tgt] == minvol[tgt])
    bucket = np.select([np.isinf(ans_r), ans_r > 20, ans_r > 1], ["후보 밖", "21위 밖", "2-20위"], "1위")
    rep["entry"] = {b: {"사용자": int((bucket == b).sum()), "이력 밖 시리즈": float(new_ser[bucket == b].mean()),
                        "이력 밖 시리즈 최소 권": float(is_min[bucket == b].mean()),
                        "최소 권 무리의 놓친 NDCG@20": float(gain(ans_r[(bucket == b) & is_min]).sum() / n)}
                    for b in ("1위", "2-20위", "21위 밖", "후보 밖")}

    # 3. 사용자마다 이력 밖 시리즈 최소 권 후보
    ck = key[book]
    has = pd.notna(ck)
    pair_seen = np.zeros(len(c), bool)
    pair_seen[has] = pd.MultiIndex.from_arrays([u[has], ck[has]]).isin(seen_ser.index)
    row_min = has & ~pair_seen & (vol[book] == minvol[book])
    cnt = np.bincount(u[row_min], minlength=n)
    tgt_users = np.flatnonzero(is_min & np.isfinite(ans_r) & (ans_r > 1))
    mr = pd.Series(np.where(row_min, score, np.nan)).groupby(u).rank(ascending=False, method="first").to_numpy()
    ans_mr = np.full(n, np.nan)
    ans_mr[u[m]] = mr[m]
    any_t = len(tgt_users) > 0
    rep["entry_rows"] = {"후보 중 이력 밖 최소 권 수 중앙값": float(np.median(cnt)), "평균": float(cnt.mean()),
                         "하나 이상인 사용자": float((cnt > 0).mean()), "대상 사용자": int(len(tgt_users)),
                         "대상의 그런 후보 수 중앙값": float(np.median(cnt[tgt_users])) if any_t else None,
                         "대상 정답이 그 안에서 점수 1위": float((ans_mr[tgt_users] == 1).mean()) if any_t else None,
                         "대상 정답의 그 안 순위 중앙값": float(np.nanmedian(ans_mr[tgt_users])) if any_t else None}

    # 4. 둥지 순위
    nr = c.nest_rank.to_numpy(dtype=float)
    tu = np.isin(u, tgt_users)
    a_rows, o_rows = m & tu & row_min, ~m & tu & row_min
    rep["nest"] = {"대상 정답 nest_rank 값 있음": float(np.isfinite(nr[a_rows]).mean()) if a_rows.any() else None,
                   "대상 정답 nest_rank 중앙값": float(np.nanmedian(nr[a_rows])) if a_rows.any() else None,
                   "같은 사용자 다른 최소 권 후보 nest_rank 값 있음": float(np.isfinite(nr[o_rows]).mean()) if o_rows.any() else None,
                   "같은 사용자 다른 최소 권 후보 nest_rank 중앙값": float(np.nanmedian(nr[o_rows])) if o_rows.any() else None}
    del c

    # 5. 후보 밖 정답의 base 출처 순위
    miss = np.isinf(ans_r)
    found_any = np.zeros(n, bool)
    src = {}
    for s, f in SOURCES.items():
        p = out.parent / f.format(k=k)
        if not p.exists():
            continue
        z = np.load(p)
        if "users" in z:
            assert (z["users"] == users).all(), s
        b = z["books"]
        assert len(b) == n, s
        hit = b == tgt[:, None]
        at = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        found = miss & (at > 0)
        found_any |= found
        src[s] = {"후보 밖 정답 비율": float(found.sum() / max(miss.sum(), 1)),
                  "그 순위 중앙값": float(np.median(at[found])) if found.any() else None}
    src["어느 출처든"] = float(found_any.sum() / max(miss.sum(), 1))
    src["후보 밖 사용자"] = int(miss.sum())
    rep["sources"] = src
    return rep


def seen_series(hist, pos, key, vol):
    """사용자와 시리즈마다 읽은 최대 권과 마지막으로 읽은 책(같은 시각 묶음은 뒤집은 순서). pos는 user_id에서 사용자 위치로 가는 Series"""
    h = reverse_tie_blocks(hist)
    hu = pos.reindex(h.user_id).to_numpy()
    ok = ~np.isnan(hu)
    d = pd.DataFrame({"u": hu[ok].astype(int), "book": h.book_id.to_numpy()[ok]})
    d["key"] = key[d.book]
    d["vol"] = vol[d.book]
    g = d[pd.notna(d.key)].groupby(["u", "key"], sort=False)
    return g.vol.max(), g.book.last()


def path_next(hist, key):
    """독자마다 같은 시리즈 책을 읽은 차례로 이은 쌍을 세어 책마다 가장 많이 이어 읽은 같은 시리즈 책(없으면 -1)"""
    h = reverse_tie_blocks(hist)
    k = key[h.book_id.to_numpy()]
    m = pd.notna(k)
    d = pd.DataFrame({"user": h.user_id.to_numpy()[m], "key": k[m], "book": h.book_id.to_numpy()[m]})
    d["nxt"] = d.groupby(["user", "key"], sort=False).book.shift(-1)
    d = d[d.nxt.notna() & (d.nxt != d.book)]
    c = d.groupby(["book", "nxt"]).size().reset_index(name="c").sort_values(["book", "c", "nxt"], ascending=[True, False, True])
    top = c.drop_duplicates("book")
    out = np.full(len(key), -1)
    out[top.book.to_numpy()] = top.nxt.to_numpy().astype(int)
    return out


def series_post(u, book, r, vmax, last, nxt, key, vol, rule, mmax):
    """사용자 안 순위 r에서 1위와 같은 시리즈의 2-mmax위 후보 가운데 규칙에 맞는 하나를 골라 그 행 번호를 낸다.
    next는 읽은 그 시리즈 최대 권 + 1, lower는 1위보다 낮고 읽은 최대 권보다 높은 권 가운데 가장 낮은 권,
    path는 사용자가 그 시리즈에서 마지막으로 읽은 책 뒤에 다른 독자가 가장 많이 이어 읽은 책이다"""
    n = int(u.max()) + 1
    t = np.full(n, -1)
    t[u[r == 1]] = book[r == 1]
    assert (t >= 0).all()
    tk, tv = key[t], vol[t]
    ck = key[book]
    same = (r >= 2) & (r <= mmax) & pd.notna(ck)
    same[same] = ck[same] == tk[u[same]]
    idx = np.flatnonzero(same)
    mi = pd.MultiIndex.from_arrays([u[idx], ck[idx]])
    smax = vmax.reindex(mi).to_numpy(float)
    slast = last.reindex(mi).to_numpy(float)
    cv = vol[book[idx]]
    if rule == "next":
        ok = cv == smax + 1
    elif rule == "lower":
        ok = (cv < tv[u[idx]]) & (np.isnan(smax) | (cv > smax))
    else:
        has = ~np.isnan(slast)
        ok = np.zeros(len(idx), bool)
        ok[has] = book[idx[has]] == nxt[slast[has].astype(int)]
    sel = idx[ok]
    order = np.lexsort((r[sel], np.nan_to_num(vol[book[sel]], nan=np.inf), u[sel]))
    sel = sel[order]
    return sel[np.r_[True, u[sel][1:] != u[sel][:-1]]] if len(sel) else sel


def post(out, names):
    key, vol, _ = series_of_books()
    df = load_interactions()
    n2 = len(np.load(out / "y2.npz")["users"])
    es = np.concatenate([np.load(out / f"fold2_{nm}{s}_es.npy") for nm in names for s in SEEDS])
    a_users, b_users = (x[~np.isin(x, es)] for x in split2(out, n2))
    print(f"fold2 A {len(a_users)}명, B {len(b_users)}명", flush=True)
    rep = {nm: {} for nm in names}
    for k in map(int, os.environ.get("FOLDS", "12")):
        users = np.load(out / f"y{k}.npz")["users"]
        n = len(users)
        hist, _ = leave_last_out(df, k)
        vmax, last = seen_series(hist, pd.Series(np.arange(n), index=users), key, vol)
        nx = path_next(hist, key)
        c = pd.read_pickle(out / f"cand{k}.pkl")[["u", "book", "label"]]
        u, book, label = c.u.to_numpy(), c.book.to_numpy(), c.label.to_numpy()
        del c
        groups = {"fold1": None} if k == 1 else {"fold2_a": a_users, "fold2_b": b_users}
        for nm in names:
            score = seedrank(u, [np.load(out / f"fold{k}_{nm}{s}_pred.npy") for s in SEEDS])
            r = pd.Series(score).groupby(u).rank(ascending=False, method="first").to_numpy()
            ans = ranks(u, label, score, n)
            m0 = metrics(ans)
            for rule in POST_RULES:
                for mm in POST_M:
                    sel = series_post(u, book, r, vmax, last, nx, key, vol, rule, mm)
                    new = ans.copy()
                    cu, cr = u[sel], r[sel]
                    new[cu] = np.where(label[sel] == 1, 1, np.where(ans[cu] < cr, ans[cu] + 1, ans[cu]))
                    m1 = metrics(new)
                    for g, us in groups.items():
                        d = {}
                        for key_ in ("ndcg", "hit1"):
                            x = m1[key_] - m0[key_]
                            x = x[us] if us is not None else x
                            d[key_] = (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))))
                        d["바뀐 사용자"] = int(len(sel) if us is None else np.isin(cu, us).sum())
                        rep[nm].setdefault(f"{rule}_{mm}", {})[g] = d
                        print(f"P {nm} {rule} M{mm} {g}: ndcg {d['ndcg'][0]:+.5f} se {d['ndcg'][1]:.5f}, hit1 {d['hit1'][0]:+.5f}, "
                              f"바뀐 사용자 {d['바뀐 사용자']}", flush=True)
    if {"1", "2"} <= set(os.environ.get("FOLDS", "12")):
        pick = max(rep[names[0]], key=lambda v: rep[names[0]][v]["fold2_a"]["ndcg"][0])
        rep["pick"] = pick
        for nm in names:
            p = rep[nm][pick]
            print(f"고른 판 {pick} {nm}: fold1 {p['fold1']['ndcg'][0]:+.5f} se {p['fold1']['ndcg'][1]:.5f}, "
                  f"fold2 A {p['fold2_a']['ndcg'][0]:+.5f}, fold2 B {p['fold2_b']['ndcg'][0]:+.5f} se {p['fold2_b']['ndcg'][1]:.5f}", flush=True)
    json.dump(rep, open(out.parent / os.environ.get("POST_OUT", "series_post.json"), "w"), ensure_ascii=False, indent=1)


def main(out, name):
    key, vol, minvol = series_of_books()
    df = load_interactions()
    res = {}
    for k in map(int, os.environ.get("FOLDS", "12")):
        res[f"fold{k}"] = fold(out, name, k, df, key, vol, minvol)
        print(f"fold{k}", json.dumps(res[f"fold{k}"], ensure_ascii=False, indent=1), flush=True)
    json.dump(res, open(out.parent / "series_diag.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[2] == "post":
        post(Path(os.environ.get("CAND", sys.argv[1])), sys.argv[3:])
    else:
        main(Path(os.environ.get("CAND", sys.argv[1])), sys.argv[2])
