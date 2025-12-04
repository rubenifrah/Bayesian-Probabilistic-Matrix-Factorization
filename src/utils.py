import os
import csv
import json
import time
import random
import numpy as np

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "log", "historics.csv")

# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------
def infer_mask(R_true: np.ndarray,
                zero_is_missing: bool = True) -> np.ndarray:
    """
    Build a boolean mask of observed entries.
    - If mask is provided, use it directly.
    - Otherwise, entries are observed if not NaN
      (and optionally non-zero when zero_is_missing=True).
    """
    if zero_is_missing:
        return (R_true != 0) & (~np.isnan(R_true))
    return ~np.isnan(R_true)


def check_arrays(R_true: np.ndarray, R_pred: np.ndarray):
    """Ensure same shape and convert to float arrays."""
    if R_true.shape != R_pred.shape:
        raise ValueError(f"Shape mismatch: R_true {R_true.shape} vs R_pred {R_pred.shape}")
    return R_true.astype(float, copy=False), R_pred.astype(float, copy=False)

# --------------------------------------------------------------------------
# 1) Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int = 42):
    """Fix random seeds across numpy and random."""
    np.random.seed(seed)
    random.seed(seed)


# -------------------------------------------------------------------------
# 2) Timer utilities
# -------------------------------------------------------------------------
class Timer:
    """Context manager to measure wall-clock time."""

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end = time.time()
        self.elapsed = self.end - self.start


# -------------------------------------------------------------------------
# 3) Logging utilities
# -------------------------------------------------------------------------
def init_logs():
    """Create the logs directory and CSV header if not present."""
    log_dir = os.path.dirname(LOG_PATH)
    os.makedirs(log_dir, exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["datetime", "file_name", "hyperparams", "test_RMSE", "test_accuracy"])

## make it look cleaner than 2025-10-09 16:38:35,ALS,"{""k"": 10, ""lambda_"": 0.1, ""mu"": 0.1, ""n_iter"": 20, ""verbose"": true, ""plot"": true}",1.27496,0.36677
# no double quotes on the hyperparams, no extra spaces after commas
def log_result(file_name: str, hyperparams: dict, test_RMSE: float, test_accuracy: float):
    """
    Append a line to logs/historics.csv.
    - file_name: the script or model file used
    - hyperparams: dict of parameters (saved as JSON string)
    - test_RMSE: float
    - test_accuracy: float
    """
    init_logs()
    dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        # Use json.dumps to serialize hyperparams dict but no DOUBLE QUOTES
        # not this: 2025-10-09 16:38:35,ALS,"{""k"": 10, ""lambda_"": 0.1, ""mu"": 0.1, ""n_iter"": 20, ""verbose"": true, ""plot"": true}",1.27496,0.36677
        # but this: 2025-10-09 16:38:35,ALS,{"k":10,"lambda_":0.1,"mu":0.1,"n_iter":20,"verbose":true,"plot":true},1.27496,0.36677
        hyperparams_str = json.dumps(hyperparams, separators=(',', ':'))
        hyperparams_str = hyperparams_str.replace('"', '')  # remove double quotes
        hyperparams_str = hyperparams_str.replace('true', 'True').replace('false', 'False')  # Python style booleans
        writer.writerow([dt, file_name, hyperparams_str, f"{test_RMSE:.5f}", f"{test_accuracy:.5f}"])

# -------------------------------------------------------------------------
# 4) Pretty printer
# -------------------------------------------------------------------------
def log(msg: str):
    """Simple console log with timestamp."""
    dt = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{dt}] {msg}")


