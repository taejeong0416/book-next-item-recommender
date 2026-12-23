"""대회 데이터 로더."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


def _days_from_civil(y, m, d):
    # 1970-01-01 기준 일수 (proleptic Gregorian, 연도 615 같은 값도 그대로 계산)
    y = y - (m <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    mp = (m + 9) % 12
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def parse_read_at(s: pd.Series) -> np.ndarray:
    """'Thu Nov 20 13:19:22 -0800 2014' -> UTC 초(int64)."""
    p = s.str.split(" ", expand=True)
    month = p[1].map(_MONTHS).to_numpy(np.int64)
    day = p[2].astype(np.int64).to_numpy()
    hms = p[3].str.split(":", expand=True).astype(np.int64).to_numpy()
    off = p[4]
    sign = np.where(off.str[0] == "-", -1, 1)
    off_sec = sign * (off.str[1:3].astype(np.int64) * 3600 + off.str[3:5].astype(np.int64) * 60).to_numpy()
    year = p[5].astype(np.int64).to_numpy()
    local = _days_from_civil(year, month, day) * 86400 + hms[:, 0] * 3600 + hms[:, 1] * 60 + hms[:, 2]
    return local - off_sec


def load_interactions() -> pd.DataFrame:
    """파일 순서를 유지한 interactions. ts는 UTC 초."""
    df = pd.read_csv(DATA_DIR / "interactions.csv", encoding="utf-8-sig")
    df["ts"] = parse_read_at(df["read_at"])
    return df


def load_books(clean: bool = False) -> pd.DataFrame:
    """clean=True면 값 이상을 결측으로 바꾸고 pub_ts(UTC 초), has_cover를 붙인다.

    """
    bk = pd.read_csv(DATA_DIR / "books.csv", encoding="utf-8-sig")
    if not clean:
        return bk
    # 0쪽, 1쪽은 결측 표기
    bk.loc[bk.num_page <= 1, "num_page"] = np.nan
    # 0013, 0192 같은 연도 오기
    year = pd.to_numeric(bk.publication_date.str[:4], errors="coerce")
    bk.loc[year < 1800, "publication_date"] = np.nan
    pub = pd.to_datetime(bk.publication_date, format="%Y-%m-%d", errors="coerce")
    bk["pub_ts"] = (pub - pd.Timestamp("1970-01-01")).dt.total_seconds()
    # undefined, <> 같은 자리표시 문구
    desc = bk.description.str.strip()
    bk.loc[desc.isin(["", "undefined", "<>"]), "description"] = np.nan
    bk["has_cover"] = ~bk.image_url.str.contains("nophoto")
    return bk


def load_reviews() -> pd.DataFrame:
    """informative는 평점만, 링크만 적었거나 20자 미만인 리뷰를 False로 둔다."""
    rv = pd.read_csv(DATA_DIR / "reviews.csv", encoding="utf-8-sig")
    t = rv.review_text.fillna("").str.strip()
    rating_only = t.str.fullmatch(r"(?i)[0-5](\.5)?\s*(/\s*5|stars?|out of 5)?\.?")
    link_only = t.str.contains(r"https?://|see (?:my )?full review", case=False) & (t.str.len() < 200)
    rv["informative"] = ~(rating_only | link_only | (t.str.len() < 20))
    return rv


def load_user_ids() -> np.ndarray:
    """제출에 들어갈 전체 사용자 명단 (submission_sample 순서)."""
    sample = pd.read_csv(DATA_DIR.parent / "docs" / "submission_sample.csv",
                         usecols=["user_id"], encoding="utf-8-sig")
    return sample["user_id"].to_numpy()
