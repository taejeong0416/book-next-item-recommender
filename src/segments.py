"""추천 결과의 사용자 구간별 NDCG@20. 구간은 이력 길이 같은 사용자 신호로 나눈다.

python -m src.segments 로 실행하면 직전 책 transition의 fold1 구간표를 출력한다.
base를 주면 구간마다 base와 짝지은 차이를 함께 낸다. "진단" 구간은 정답을 써서 나누므로 test에서는 feature로 쓸 수 없다.
"""
import numpy as np
import pandas as pd

from .features import first_author, lang_of, parse_series, reader_group
from .metrics import ndcg_per_user, rank_of_target


def user_segments(hist, users, y, ans_ts, books):
    """사용자 순서(users)에 맞춘 구간 이름 DataFrame."""
    g = hist.groupby("user_id")
    lastrow = g.tail(1).set_index("user_id").reindex(users)
    lts = lastrow["ts"].to_numpy()
    n = g.size().reindex(users).to_numpy()
    tie = hist.merge(lastrow[["ts"]].rename(columns={"ts": "lts"}), left_on="user_id", right_index=True)
    tie = (tie.ts == tie.lts).groupby(tie.user_id).sum().reindex(users).to_numpy()
    h = lts % 86400
    gap = ans_ts.reindex(users).to_numpy() - lts

    ser = books["title"].map(lambda t: (parse_series(t) or (None,))[0])
    fa = books["author"].map(first_author)
    lang = pd.Series([lang_of(t, p if isinstance(p, str) else "") for t, p in zip(books.title, books.publisher)], index=books.index)
    seq = g["book_id"].agg(list).reindex(users)
    hist_ser = [set(ser.loc[s].dropna()) for s in seq]
    hist_fa = [set(fa.loc[s]) for s in seq]
    major_lang = hist.book_id.map(lang).groupby(hist.user_id).agg(lambda s: s.mode().iloc[0]).reindex(users).to_numpy()
    ys, yfa, ls = ser.loc[y].to_numpy(), fa.loc[y].to_numpy(), ser.loc[lastrow.book_id].to_numpy()
    kind = np.select(
        [pd.notna(ys) & (ys == ls),
         np.array([s in hs for s, hs in zip(ys, hist_ser)]) & pd.notna(ys),
         np.array([a in ha for a, ha in zip(yfa, hist_fa)])],
        ["직전 책과 같은 시리즈", "이력의 다른 시리즈", "이력 첫 저자"], "그 밖")

    return pd.DataFrame({
        "독자 계열": reader_group(hist, books).reindex(users).fillna("unknown").to_numpy(),
        "이력 길이": pd.cut(n, [0, 7, 15, 37, 87, 426, np.inf], labels=["1-7", "8-15", "16-37", "38-87", "88-426", "427+"]),
        "직전 묶음 크기": np.select([tie >= 5, tie >= 2], ["5+", "2-4"], "1"),
        "직전 기록 리뷰": np.where(lastrow["review_id"].to_numpy() != -1, "있음", "없음"),
        "직전 기록 날짜": np.where((h == 7 * 3600) | (h == 8 * 3600), "날짜만", "시각 있음"),
        "이력 최빈 언어": np.where(major_lang == "en", "영어", "비영어"),
        "진단: 정답 간격": pd.cut(gap, [-np.inf, 0, 86400, 30 * 86400, 365 * 86400, np.inf],
                              labels=["같은 시각", "1일 미만", "1-30일", "30일-1년", "1년 이상"]),
        "진단: 정답 유형": kind,
    }, index=users)


def segment_table(recs, y, seg, base=None):
    per = ndcg_per_user(recs, y)
    hit1 = rank_of_target(recs[:, :20], y) == 1
    d = None if base is None else per - ndcg_per_user(base, y)
    rows = []
    for col in seg.columns:
        for grp, idx in seg.groupby(col, observed=True).indices.items():
            r = {"구간": col, "값": grp, "사용자": len(idx), "비율": len(idx) / len(y),
                 "ndcg20": per[idx].mean(), "hit1": hit1[idx].mean()}
            if d is not None:
                r["차이"] = d[idx].mean()
                r["차이 se"] = d[idx].std(ddof=1) / np.sqrt(len(idx)) if len(idx) > 1 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def answer_ts(df, k):
    pos = df.groupby("user_id").cumcount(ascending=False)
    return df.loc[pos == k - 1].set_index("user_id")["ts"]


if __name__ == "__main__":
    from .baselines import transition
    from .data import load_books, load_interactions
    from .split import leave_last_out

    df = load_interactions()
    books = load_books().set_index("book_id")
    hist, target = leave_last_out(df, 1)
    users, y = target.index.to_numpy(), target.to_numpy()
    seg = user_segments(hist, users, y, answer_ts(df, 1), books)
    pd.set_option("display.width", 200)
    print(segment_table(transition(hist, users), y, seg).round(4).to_string(index=False))
