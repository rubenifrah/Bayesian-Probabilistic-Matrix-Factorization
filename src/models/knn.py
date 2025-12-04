# src/models/knn.py
import numpy as np


def knn_predict(R_train: np.ndarray,
                mode: str = "item",            # "item" or "user"
                k: int = 50,                   # number of neighbors per row
                center: bool = True,           # mean-centering (Pearson-like)
                similarity: str = "cosine",    # only "cosine" is implemented; with centering ~ Pearson
                shrinkage: float = 10.0,       # reliability shrinkage on small co-rating counts
                clip_max: float | None = 5.0,  # clip ratings to [0, clip_max]
                eps: float = 1e-8) -> np.ndarray:
    """
    kNN rating prediction (item or user-based) with NaNs as missing.

    Inputs
    ------
    R_train : (m, n) np.ndarray
        Ratings matrix with NaN for missing entries.
        Convention here: rows = ITEMS, cols = USERS (m items, n users).
    mode : "item" or "user"
        - "item": item-item similarities, predict each (item,user) from similar items rated by that user.
        - "user": user-user similarities, predict each (item,user) from similar users who rated that item.
    k : int
        Keep only top-k neighbors per row in the similarity matrix (0/None = use all).
    center : bool
        Mean-center rows (item mode) or columns (user mode). With cosine, this approximates Pearson.
    similarity : str
        Currently only "cosine" (after optional centering). Left here for API compatibility.
    shrinkage : float
        Apply s = s * (c / (c + shrinkage)), where c is co-rating count, to downweight unreliable pairs.
    clip_max : float | None
        If not None, clip predictions into [0, clip_max].
    eps : float
        Numerical stability.

    Returns
    -------
    R_pred : (m, n) np.ndarray
        Dense matrix of predicted ratings.
    """
    if similarity != "cosine":
        raise ValueError("Only 'cosine' similarity is implemented in this simple version.")

    R = R_train.copy()
    M = ~np.isnan(R)  # observed mask

    if mode == "item":
        # ---- Item-based kNN ----
        # Mean-center by item if requested
        if center:
            item_means = np.nanmean(R, axis=1)  # (m,)
            R_centered = R - item_means[:, None]
        else:
            item_means = np.nan_to_num(np.nanmean(R, axis=1), nan=0.0)
            R_centered = R.copy()

        # Replace NaNs with zeros for linear algebra
        X = np.where(M, R_centered, 0.0)       # (m, n)

        # Cosine similarity between items (rows)
        # S = (X @ X.T) / (||X|| * ||X||)
        norms = np.sqrt(np.sum(X * X, axis=1, keepdims=True)) + eps  # (m,1)
        S = (X @ X.T) / (norms @ norms.T + eps)                      # (m,m)

        # Co-rating counts (intersection size) for shrinkage
        C = (M.astype(np.float32) @ M.astype(np.float32).T)          # (m,m)
        if shrinkage and shrinkage > 0:
            S *= C / (C + shrinkage)

        # Zero self-similarity and keep only top-k neighbors per item
        np.fill_diagonal(S, 0.0)
        if k and k > 0 and k < S.shape[1]:
            _topk_inplace(S, k)

        # Weighted aggregation:
        # Numerator: S @ X  (uses only neighbors a user has rated because X has zeros elsewhere)
        # Denominator: |S| @ M  (per (i,u): sum of abs(sim_ij) over neighbors j rated by user u)
        num = S @ X                                               # (m, n)
        denom = (np.abs(S) @ M.astype(np.float32)) + eps          # (m, n)
        R_centered_pred = num / denom

        # Add back means if centered; otherwise R_centered == R
        R_pred = R_centered_pred + (item_means[:, None] if center else 0.0)

    elif mode == "user":
        # ---- User-based kNN ----
        # Mean-center by user if requested
        if center:
            user_means = np.nanmean(R, axis=0)  # (n,)
            R_centered = R - user_means[None, :]
        else:
            user_means = np.nan_to_num(np.nanmean(R, axis=0), nan=0.0)
            R_centered = R.copy()

        # Replace NaNs with zeros for linear algebra
        X = np.where(M, R_centered, 0.0)       # (m, n)

        # Cosine similarity between users (columns)
        # Work on transposed matrix so rows=users
        XT = X.T                                # (n, m)
        norms = np.sqrt(np.sum(XT * XT, axis=1, keepdims=True)) + eps  # (n,1)
        S = (XT @ XT.T) / (norms @ norms.T + eps)                      # (n,n)

        # Co-rating counts for users (common items)
        C = (M.astype(np.float32).T @ M.astype(np.float32))            # (n,n)
        if shrinkage and shrinkage > 0:
            S *= C / (C + shrinkage)

        np.fill_diagonal(S, 0.0)
        if k and k > 0 and k < S.shape[1]:
            _topk_inplace(S, k)

        # Aggregate over users:
        # num = X @ S^T   because X: (m,n), S: (n,n), want (m,n)
        # denom = M @ |S|^T  counts only neighbors who rated the item
        num = X @ S.T
        denom = (M.astype(np.float32) @ np.abs(S).T) + eps
        R_centered_pred = num / denom

        R_pred = R_centered_pred + (user_means[None, :] if center else 0.0)

    else:
        raise ValueError("mode must be 'item' or 'user'")

    # Clip predictions if requested
    if clip_max is not None:
        R_pred = np.clip(R_pred, 0.0, float(clip_max))

    # Where no info at all (denominator zero before eps), the formula reduces to the mean
    # (already handled by the math above). Still, ensure no NaNs leak:
    R_pred = np.nan_to_num(R_pred, nan=np.nanmean(R))

    return R_pred


def _topk_inplace(S: np.ndarray, k: int):
    """
    Keep only the top-k absolute similarities per row; zero out the rest (in place).
    """
    m = S.shape[0]
    # Indices of top-k by absolute value per row via argpartition
    kth = np.argpartition(np.abs(S), -k, axis=1)[:, -k:]
    # Build a mask of kept entries
    keep = np.zeros_like(S, dtype=bool)
    rows = np.arange(m)[:, None]
    keep[rows, kth] = True
    # Zero out others
    S[~keep] = 0.0
