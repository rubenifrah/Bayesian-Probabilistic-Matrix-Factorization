from re import A
import numpy as np
from sympy import hyper
from utils import log, log_result, set_seed
from metrics import evaluate_all, rmse_sparse as rmse, accuracy_within as accuracy
import matplotlib.pyplot as plt
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# -------- EXAMPLE: IMPORT GRADIENT DESCENT  ---------
import src.models.GD_IU as GD_IU
import src.models.bayesian as bayesian
# ---------------------------------------------------- 

# -------- IMPORT YOUR MODEL AS GS_IU EXAMPLE --------
import src.models.ALS as ALS
# ---------------------------------------------------- 


def baseline_item_mean(R_train):
    """Simple baseline model: predict each movie’s mean rating."""
    X = R_train.copy()
    item_means = np.nanmean(X, axis=1)
    global_mean = np.nanmean(X)
    item_means = np.where(np.isnan(item_means), global_mean, item_means)
    R_pred = np.tile(item_means[:, None], (1, X.shape[1]))
    return np.clip(R_pred, 0, 5)


def main():
    set_seed(42)
    log("Loading data...")
    R_train = np.load("data/ratings_train.npy").astype(float)
    R_test = np.load("data/ratings_test.npy").astype(float)
    R_train[R_train == 0] = np.nan
    R_test[R_test == 0] = np.nan


    # --------------------------------------------------------------------------------------------------------
    # -------- HERE IS WHAT TO CHANGE - JUST PUT YOUR MODEL HERE AND GET THE PREDICTION MATRIX OUTPUT --------
    log("Running Bayesian MF...")
    parameters_bay = {
        "k": 10,
        "n_iterations":50,
        "burn_in":30,
        "verbose":True, 
        "random_state":0
    }

    R_pred_bay, res_bay = bayesian.bpmf_gibbs(R_train, R_test, **parameters_bay)

    parameters_ALS = {
        "k": 10,
        "n_iter":50,
        "verbose":True
    }
    log("Running ALS MF...")
    R_pred_ALS, history_train_als, history_test_als = ALS.ALS(R_train, R_test, **parameters_ALS)

    parameters_gd_ui = {
        "k": 10,
        "n_epochs":50,
        "lambda_":0.1,
        "mu":0.1,
        "lr":0.001
    }
    log("Running GD IU MF...")
    R_pred_gd_ui, history_train_gd_ui, history_test_gd_ui = GD_IU.gd_iu(R_train, R_test, **parameters_gd_ui)




    ## plot
    if res_bay["history_rmse_test"] is not None:
        plt.plot(res_bay["history_rmse_test"], label="Test RMSE bayesian")
        plt.plot(history_test_als, label="Test RMSE ALS")
        plt.plot(history_test_gd_ui, label="Test RMSE GD IU")
    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title(f"RMSE over iterations - comparison")



    plt.legend()
    plt.show()


    # --------------------------------------------------------------------------------------------------------
    # --------------------------------------------------------------------------------------------------------

    # Evaluate predictions
    log("Evaluating...")
    RMSE_bay = rmse(R_test, R_pred_bay, zero_is_missing=True)
    ACC_bay = accuracy(R_test, R_pred_bay, tol=0.5)

    RMSE_ALS = rmse(R_test, R_pred_ALS, zero_is_missing=True)
    ACC_ALS = accuracy(R_test, R_pred_ALS, tol=0.5)

    RMSE_gd_ui = rmse(R_test, R_pred_gd_ui, zero_is_missing=True)
    ACC_gd_ui = accuracy(R_test, R_pred_gd_ui, tol=0.5)

    log(f"Bayesian MF Test RMSE: {RMSE_bay:.4f}, ACC (within 0.5): {ACC_bay:.4f}")
    log(f"ALS MF Test RMSE: {RMSE_ALS:.4f}, ACC (within 0.5): {ACC_ALS:.4f}")
    log(f"GD IU MF Test RMSE: {RMSE_gd_ui:.4f}, ACC (within 0.5): {ACC_gd_ui:.4f}")

    #log in csv 
    log_result("Bayesian", parameters_bay, RMSE_bay, ACC_bay)
    log_result("ALS", parameters_ALS, RMSE_ALS, ACC_ALS)
    log_result("GD_IU", parameters_gd_ui, RMSE_gd_ui, ACC_gd_ui)
    # Log results and hyperparameters 



if __name__ == "__main__":
    main()
