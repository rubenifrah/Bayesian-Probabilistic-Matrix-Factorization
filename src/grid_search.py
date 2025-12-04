import numpy as np
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import ALS
from src.models import GD_IU
from src.models import bayesian
from utils import log, log_result, set_seed
from metrics import evaluate_all, rmse_sparse as rmse
import matplotlib.pyplot as plt
from itertools import product

## grid search procedure to tune hyperparameters of your model based on sparse RMSE on the test set. should be
## able to work with any model that takes R_train as input and returns R_pred and potentially training history
## (see example with ALS and GD_IU models)

def grid_search(model_func, R_train, R_test, param_grid, model_name="Model", n_runs=1):
    """
    Perform grid search over hyperparameters for a given model.

    Parameters
    ----------
    model_func : function
        The model function to evaluate. Should take R_train and hyperparameters as input and return R_pred, train_history.
    R_train : np.ndarray
        Training ratings matrix (with NaNs for missing values)
    R_test : np.ndarray
        Test ratings matrix (with NaNs for missing values)
    param_grid : dict
        Dictionary where keys are hyperparameter names and values are lists of values to try.
    model_name : str
        Name of the model (for logging purposes)
    n_runs : int
        Number of runs to average results over for each hyperparameter setting.
    Returns
    -------
    best_params : dict
        Hyperparameters that achieved the best sparse RMSE on the test set.
    best_rmse : float
        Best sparse RMSE achieved on the test set.
    results : list of dict
        List of all results with hyperparameters and corresponding RMSE.
    """
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_param_combinations = list(product(*param_values))

    best_rmse = float("inf")
    best_params = None
    results = []

    for param_combination in all_param_combinations:
        params = dict(zip(param_names, param_combination))
        avg_rmse = 0.0
        log(f"Evaluating {model_name} with params: {params}")

        for run in range(n_runs):
            set_seed(42 + run)  # Different seed for each run
            R_pred, *history = model_func(R_train, R_test, **params)
            metrics = evaluate_all(R_test, R_pred, tol=0.5)
            avg_rmse += metrics["rmse"]

        avg_rmse /= n_runs
        results.append({"params": params, "rmse": avg_rmse})
        log(f"Avg RMSE over {n_runs} runs: {avg_rmse:.4f}")

        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_params = params


    log(f"Best params for {model_name}: {best_params} with RMSE: {best_rmse:.4f}")
    return best_params, best_rmse, results

if __name__ == "__main__":
    set_seed(42)
    log("Loading data...")
    R_train = np.load("data/ratings_train.npy").astype(float)
    R_test = np.load("data/ratings_test.npy").astype(float)
    R_train[R_train == 0] = np.nan
    R_test[R_test == 0] = np.nan

    bayesian_parameters_grid = {
        "k": [8,12,20],
        "n_iterations":[100,200],
        "burn_in":[10,20]
    }

    best_bayesian_params, best_bayesian_rmse, abyesian_results = grid_search(bayesian.bpmf_gibbs, R_train, R_test, bayesian_parameters_grid, model_name="bayesian", n_runs=1)

    log("Grid search complete.")
    log(f"Best ALS params: {best_bayesian_params} with RMSE: {best_bayesian_rmse:.4f}")

    
