"""정답 1개 기준 NDCG@20과 Hit@k."""
import numpy as np


def rank_of_target(recs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """정답의 순위(1부터). 목록에 없거나 정답이 없으면(-1) 0."""
    hit = (recs == target[:, None]) & (target[:, None] >= 0)
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def _ndcg_from_rank(r: np.ndarray) -> np.ndarray:
    return np.where(r > 0, 1.0 / np.log2(np.maximum(r, 1) + 1), 0.0)


def ndcg_per_user(recs: np.ndarray, target: np.ndarray) -> np.ndarray:
    """짝지은 비교와 bootstrap에 쓰는 사용자별 점수."""
    return _ndcg_from_rank(rank_of_target(recs[:, :20], target))


def evaluate(recs: np.ndarray, target: np.ndarray) -> dict:
    """recs: (사용자 수, 20) book_id 배열, target: 같은 순서의 정답 book_id."""
    r = rank_of_target(recs[:, :20], target)
    per_user = _ndcg_from_rank(r)
    return {
        "ndcg20": per_user.mean(),
        "se": per_user.std(ddof=1) / np.sqrt(len(per_user)),
        "hit1": (r == 1).mean(),
        "hit20": (r > 0).mean(),
        "n": len(per_user),
    }


def paired(per_a: list, per_b: list) -> dict:
    """fold별 사용자 점수 목록 둘의 짝지은 차이(a - b). 합산 se는 사용자별 fold 평균 차이로 구한다(사용자 단위 묶음)."""
    d = [a - b for a, b in zip(per_a, per_b)]
    m = np.mean(d, axis=0)
    return {"fold": [x.mean() for x in d], "fold_se": [x.std(ddof=1) / np.sqrt(len(x)) for x in d],
            "mean": m.mean(), "se": m.std(ddof=1) / np.sqrt(len(m))}
