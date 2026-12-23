"""제출 CSV 쓰기와 형식 검사."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_books, load_interactions, load_user_ids

HEADER = ["user_id"] + [f"rank{i}" for i in range(1, 21)]
_INT = re.compile(r"^(0|[1-9][0-9]*)$")


def write_submission(user_ids: np.ndarray, recs: np.ndarray, path, allow_seen: bool = False) -> None:
    df = pd.DataFrame(recs[:, :20].astype(np.int64), columns=HEADER[1:])
    df.insert(0, "user_id", np.asarray(user_ids, dtype=np.int64))
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    check_submission(path, allow_seen)


def check_submission(path, allow_seen: bool = False) -> None:
    """형식 오류가 있으면 AssertionError. allow_seen이면 이미 읽은 책 검사를 건너뛴다(사이트는 받는다, public 구간 probe)."""
    text = Path(path).read_bytes().decode("utf-8")
    assert not text.startswith("﻿"), "BOM이 있다"
    assert "\r" not in text, "줄바꿈이 CRLF다 (샘플은 LF)"
    lines = text.splitlines()
    assert lines[0].split(",") == HEADER, f"헤더가 다르다: {lines[0][:80]}"

    rows = [ln.split(",") for ln in lines[1:]]
    assert all(len(r) == 21 for r in rows), "열 수가 21이 아닌 행이 있다"
    bad = next((c for r in rows for c in r if not _INT.match(c)), None)
    assert bad is None, f"정수 표기가 아닌 값: {bad!r}"

    arr = np.array(rows, dtype=np.int64)
    users = arr[:, 0]
    expected = load_user_ids()
    assert len(users) == len(expected), f"행 수 {len(users)} != {len(expected)}"
    assert len(np.unique(users)) == len(users), "사용자 중복"
    assert set(users) == set(expected), "사용자 명단이 다르다"

    items = arr[:, 1:]
    catalog = load_books()["book_id"].to_numpy()
    assert np.isin(items, catalog).all(), "catalog에 없는 book_id"
    srt = np.sort(items, axis=1)
    assert not (srt[:, 1:] == srt[:, :-1]).any(), "한 행에 중복 book_id"

    # 이미 읽은 책은 정답이 될 수 없다
    if allow_seen:
        return
    seen = load_interactions()[["user_id", "book_id"]].drop_duplicates()
    pred = pd.DataFrame({"user_id": np.repeat(users, 20), "book_id": items.ravel()})
    n_seen = len(pred.merge(seen, on=["user_id", "book_id"]))
    assert n_seen == 0, f"이미 읽은 책 {n_seen}개"
