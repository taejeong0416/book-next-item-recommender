"""평가 함수 검증용 휴리스틱: 본 아이템을 뺀 인기도, 직전 책 transition.

python -m src.baselines 로 실행하면 끝에서 1번째 정답 기준 점수를 출력한다.
기대값: 인기도 0.038, transition 0.2843.
여기 구현은 transition 동점을 인기도로 깨서 0.2847이 나온다.
"""
import numpy as np
import pandas as pd

from .data import load_interactions
from .features import transition_table
from .metrics import evaluate
from .split import leave_last_out


def _fill(ranked, seen, fallback, n=20):
    out = []
    for b in ranked:
        if b not in seen:
            out.append(b)
            seen.add(b)
            if len(out) == n:
                return out
    for b in fallback:
        if b not in seen:
            out.append(b)
            seen.add(b)
            if len(out) == n:
                break
    return out


def popularity(hist: pd.DataFrame, users) -> np.ndarray:
    pop = hist["book_id"].value_counts().index.to_numpy()
    seen = hist.groupby("user_id")["book_id"].agg(set)
    return np.array([_fill([], set(seen[u]), pop) for u in users])


def transition(hist: pd.DataFrame, users, top=100) -> np.ndarray:
    """마지막 책 a에서 바로 다음 책 b로 넘어간 횟수 순, 동점은 전체 인기도 순. 부족하면 인기도로 채운다."""
    nbrs, pop = transition_table(hist, top)

    seen = hist.groupby("user_id")["book_id"].agg(set)
    last = hist.groupby("user_id")["book_id"].last()
    empty = np.array([], dtype=np.int64)
    return np.array([_fill(nbrs.get(last[u], empty), set(seen[u]), pop) for u in users])


if __name__ == "__main__":
    df = load_interactions()
    hist, target = leave_last_out(df, k=1)
    users = target.index.to_numpy()
    y = target.to_numpy()
    for name, fn in [("popularity", popularity), ("transition", transition)]:
        print(name, evaluate(fn(hist, users), y))
