import numpy as np
import matplotlib.pyplot as plt
import os, sys

import test
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from metrics import rmse_sparse as rmse  



def gd_iu(R_train, R_test = None, n_epochs=1000, k=10, lambda_=0.2, mu=0.2, lr=0.0005, plot=True):
    """
    Perform Gradient Descent for Matrix Factorization and return full prediction matrix.

    Parameters
    ----------
    R_train : np.ndarray
        Training ratings matrix (with NaNs for missing values)
    n_epochs : int
        Number of training epochs
    k : int
        Latent rank (number of factors)
    lambda_ : float
        Regularization for item matrix I
    mu : float
        Regularization for user matrix U
    lr : float
        Learning rate
    plot : bool
        If True, plots training RMSE over epochs

    Returns
    -------
    R_pred : np.ndarray
        Full dense prediction matrix of shape (m, n)
    train_errors : list[float]
        RMSE values over epochs
    """
    # Convert NaNs to zeros for computations
    R_train = np.nan_to_num(R_train)
    if R_test is not None: R_test = np.nan_to_num(R_test)
    # Mask of observed entries (non-NaN)
    mask = ~np.isnan(R_train)

    m, n = R_train.shape
    np.random.seed(42)
    U = np.random.normal(scale=0.1, size=(k, n))
    I = np.random.normal(scale=0.1, size=(m, k))
    train_errors = []
    test_errors = []

    for epoch in range(n_epochs):
        R_pred = I @ U
        difference = (R_train - R_pred) * mask
        

        # Compute gradients
        U_grad = -(I.T @ difference) + lambda_ * U
        I_grad = -(difference @ U.T) + mu * I

        # Update parameters
        U -= lr * U_grad
        I -= lr * I_grad

        # Compute RMSE on observed entries
        train_error = rmse(R_train, R_pred, zero_is_missing=True)
        train_errors.append(train_error)
        if R_test is not None:
            test_error = rmse(R_test, R_pred, zero_is_missing=True)
            test_errors.append(test_error)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}, Training RMSE: {train_error:.4f}")

    # Final prediction
    R_pred = I @ U
    R_pred = np.clip(R_pred, 0, 5)  # keep within rating range

    # Optional plot
    if plot:
        plt.plot(range(1, n_epochs + 1), train_errors, label="Training RMSE")
        if R_test is not None:
            plt.plot(range(1, n_epochs + 1), test_errors, label="Test RMSE")
        plt.xlabel("Epochs")
        plt.ylabel("RMSE")
        plt.title("Training RMSE over Epochs")
        plt.legend()
        plt.show()

    return R_pred, train_errors, test_errors
