import numpy as np
import matplotlib.pyplot as plt

import os, sys

import test
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from metrics import rmse_sparse as rmse  

def ALS(R_train, R_test = None, k=10, lambda_=0.01, mu=0.01, n_iter=30, verbose=True, plot = False):
    R_filled = np.nan_to_num(R_train, nan=0.0)
    mask = ~np.isnan(R_train)
    m, n = R_train.shape
    np.random.seed(42)

    U = np.random.normal(scale=0.1, size=(m, k))
    V = np.random.normal(scale=0.1, size=(n, k))
    I_k = np.eye(k)
    train_history = []
    test_history = []

    for t in range(n_iter):
        # --- Mise à jour des utilisateurs ---
        for u in range(m):
            idx = np.where(mask[u])[0]
            if len(idx) == 0: continue
            V_i = V[idx]
            r_u = R_filled[u, idx]
            A = V_i.T @ V_i + mu * I_k     # régularisation spécifique utilisateurs
            b = V_i.T @ r_u
            U[u] = np.linalg.solve(A, b)

        # --- Mise à jour des items ---
        for i in range(n):
            idx = np.where(mask[:, i])[0]
            if len(idx) == 0: continue
            U_j = U[idx]
            r_i = R_filled[idx, i]
            A = U_j.T @ U_j + lambda_ * I_k   # régularisation spécifique items
            b = U_j.T @ r_i
            V[i] = np.linalg.solve(A, b)

        R_pred = U @ V.T
        train_error = rmse(R_train, R_pred, zero_is_missing=True)
        train_history.append(train_error)

        if R_test is not None: 
            test_error = rmse(R_test, R_pred, zero_is_missing=True)
            test_history.append(test_error)
            
        if verbose:
            print(f"Itération {t+1}/{n_iter} - RMSE: {train_error:.4f}")

    R_pred = np.clip(R_pred, 0, 5)  # keep within rating range

    # Optional plot
    if plot:
        plt.plot(range(1, n_iter + 1), train_history, label="Training RMSE")
        if R_test is not None:
            plt.plot(range(1, n_iter + 1), test_history, label="Test RMSE")
        plt.xlabel("Itérations")
        plt.ylabel("RMSE")
        plt.title("RMSE d'entraînement au fil des itérations")
        plt.legend()
        plt.show()

    return R_pred, train_history, test_history
