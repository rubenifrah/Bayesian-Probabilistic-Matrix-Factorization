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


set_seed(42)
log("Loading data...")
R_train = np.load("data/ratings_train.npy").astype(float)
R_test = np.load("data/ratings_test.npy").astype(float)
name_genre = np.load("data/namesngenre.npy")
R_train[R_train == 0] = np.nan
R_test[R_test == 0] = np.nan
print(name_genre)

