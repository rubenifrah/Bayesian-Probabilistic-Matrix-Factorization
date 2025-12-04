import numpy as np
import matplotlib.pyplot as plt
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import *




# ---------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------
def mse_sparse(R_true: np.ndarray,
               R_pred: np.ndarray,
               zero_is_missing: bool = True) :
    """Mean Squared Error computed only on observed entries."""
    R_true, R_pred = check_arrays(R_true, R_pred) # converting arrays to float arrays if not already
    M = infer_mask(R_true, zero_is_missing) # boolean mask of observed entries
    if not np.any(M):
        return np.nan
    diff = (R_true - R_pred)[M] # only observed entries
    return float(np.mean(diff ** 2))


def rmse_sparse(R_true: np.ndarray,
                R_pred: np.ndarray,
                zero_is_missing: bool = True):
    """Root Mean Squared Error (RMSE) on observed entries."""
    mse = mse_sparse(R_true, R_pred, zero_is_missing)
    return float(np.sqrt(mse)) if np.isfinite(mse) else np.nan


def mae_sparse(R_true: np.ndarray,
               R_pred: np.ndarray,
               zero_is_missing: bool = True) -> float:
    """Mean Absolute Error (MAE) on observed entries."""
    R_true, R_pred = check_arrays(R_true, R_pred) # converting arrays to float arrays if not already
    M = infer_mask(R_true, zero_is_missing) # boolean mask of observed entries
    if not np.any(M):
        return np.nan
    diff = np.abs((R_true - R_pred)[M])
    return float(np.mean(diff))


def accuracy_within(R_true: np.ndarray,
                    R_pred: np.ndarray,
                    tol: float = 0.5,
                    zero_is_missing: bool = True):
    """
    Accuracy = proportion of predictions within +/-tol of the true value,
    computed only on observed entries.
    """
    R_true, R_pred = check_arrays(R_true, R_pred)
    M = infer_mask(R_true, zero_is_missing)
    if not np.any(M):
        return np.nan
    ok = np.abs(R_true[M] - R_pred[M]) <= float(tol) # boolean array of correct predictions
    return float(np.mean(ok))                        # proportion of correct predictions


# ---------------------------------------------------------------------
# Unified evaluation helper
# ---------------------------------------------------------------------
def evaluate_all(R_true: np.ndarray,
                 R_pred: np.ndarray,
                 tol: float = 0.5,
                 zero_is_missing: bool = True):
    """
    Compute a set of evaluation metrics on observed entries of R_true.

    Parameters
    ----------
    R_true : np.ndarray
        Ground truth matrix (e.g. ratings_test.npy)
    R_pred : np.ndarray
        Predicted dense matrix (trained on ratings_train.npy)
    tol : float
        Tolerance for accuracy (±tol)
    mask : np.ndarray, optional
        Boolean mask of observed entries
    zero_is_missing : bool
        If True, zero entries are considered missing

    Returns
    -------
    dict with {"rmse", "mae", "mse", "acc_within_tol"}
    """
    return {
        "rmse": rmse_sparse(R_true, R_pred, zero_is_missing),
        f"acc +/-{tol}": accuracy_within(R_true, R_pred, tol, zero_is_missing)
    }
