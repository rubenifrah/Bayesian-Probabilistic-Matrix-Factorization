
import numpy as np
import argparse
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.ALS import ALS
from src.models.bayesian import bpmf_gibbs
from src.models.GD_IU import gd_iu


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate a completed ratings table.')
    parser.add_argument("--name", type=str, default="Data/ratings_train_test.npy",
                      help="Name of the npy of the ratings table to complete")

    args = parser.parse_args()



    # Open Ratings table
    print('Ratings loading...') 
    table = np.load(args.name) ## DO NOT CHANGE THIS LINE
    print('Ratings Loaded.')
    

    # Any method you want to fill in the missing values
   

    # --------------------------------------------------------------------------------------------------------
    # -------------------- HERE IS WHAT TO CHANGE - JUST PUT THE CHOSEN MODEL MODEL HERE  --------------------
    parameters = {
        "k": 12,
        "n_iterations":200,
        "burn_in":150,
        "verbose":False, 
        "random_state":0
    }

    table, *res = bpmf_gibbs(table, R_test = None, **parameters)

    # --------------------------------------------------------------------------------------------------------
    # --------------------------------------------------------------------------------------------------------


    # Save the completed table 
    np.save("output.npy", table) ## DO NOT CHANGE THIS LINE