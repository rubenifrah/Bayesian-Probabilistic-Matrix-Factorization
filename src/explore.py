import numpy as np
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils import log, log_result, set_seed
from metrics import evaluate_all
import matplotlib.pyplot as plt

# -------- exploration of the matrix R_train, R_test, and R_train_test and construction of new split train/test ---------

def plot_rating_distribution(R, title="Distribution des notes"):
    """Plot the distribution of ratings in the matrix R."""
    ratings = R[~np.isnan(R)].flatten()
    plt.hist(ratings, bins=np.arange(0.5, 6.5, 1), edgecolor='black', alpha=0.7)
    plt.xticks(np.arange(1, 6))
    plt.xlabel("Note")
    plt.ylabel("Nombre de notes")
    plt.title(title)
    plt.show()
    mean_rating = np.mean(ratings)
    std_rating = np.std(ratings)
    log(f"Mean rating: {mean_rating:.2f}, Std Dev: {std_rating:.2f}")
    return mean_rating, std_rating

def analyze_sparsity(R):
    """Analyze the sparsity of the ratings matrix R."""
    total_entries = R.size
    non_nan_entries = np.count_nonzero(~np.isnan(R))
    sparsity = 1 - (non_nan_entries / total_entries)
    log(f"Sparsity: {sparsity:.4f} ({non_nan_entries}/{total_entries} non-NaN entries)")
    return sparsity

def create_train_test_split(R, test_ratio=0.2, seed=42):
    """Create a new train/test split from the ratings matrix R."""
    np.random.seed(seed)
    R_train = R.copy()
    R_test = np.full(R.shape, np.nan)

    for user in range(R.shape[0]):
        rated_items = np.where(~np.isnan(R[user]))[0]
        n_test = max(1, int(len(rated_items) * test_ratio))
        test_items = np.random.choice(rated_items, size=n_test, replace=False)
        R_train[user, test_items] = np.nan
        R_test[user, test_items] = R[user, test_items]

    return R_train, R_test

def main():

    set_seed(42)
    log("Loading data...")
    R_train = np.load("data/ratings_train.npy").astype(float)
    R_test = np.load("data/ratings_test.npy").astype(float)
    R_train[R_train == 0] = np.nan
    R_test[R_test == 0] = np.nan

    log("Analyzing training set...")
    plot_rating_distribution(R_train, title="Distribution des notes - Train")
    analyze_sparsity(R_train)

    log("Analyzing test set...")
    plot_rating_distribution(R_test, title="Distribution des notes - Test")
    analyze_sparsity(R_test)

    log("Creating new train/test split from combined data...")
    R_combined = np.where(np.isnan(R_train), R_test, R_train)
    R_new_train, R_new_test = create_train_test_split(R_combined, test_ratio=0.2, seed=42)

    log("Analyzing new training set...")
    plot_rating_distribution(R_new_train, title="Distribution des notes - New Train")
    analyze_sparsity(R_new_train)

    log("Analyzing new test set...")
    plot_rating_distribution(R_new_test, title="Distribution des notes - New Test")
    analyze_sparsity(R_new_test)

    # Rename old files and save new splits as the main train/test files
    os.rename("data/ratings_train.npy", "data/ratings_train_old.npy")
    os.rename("data/ratings_test.npy", "data/ratings_test_old.npy")
    np.save("data/ratings_train.npy", R_new_train)
    np.save("data/ratings_test.npy", R_new_test)
    log("New train/test splits saved.")

if __name__ == "__main__":
    main()