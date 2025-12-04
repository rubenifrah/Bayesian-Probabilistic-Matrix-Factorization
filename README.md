# Bayesian Probabilistic Matrix Factorization (BPMF)

## Introduction

This project is part of the Data Science Lab course at the University of Paris Dauphine-PSL. Our objective is to implement a Bayesian Probabilistic Matrix Factorization (BPMF) model for recommender systems, as introduced by Salakhutdinov and Mnih (2008). Unlike traditional Matrix Factorization methods that rely on point estimates (e.g., Alternating Least Squares or Gradient Descent), BPMF adopts a fully Bayesian approach. By placing priors on the user and item feature vectors and integrating over these distributions using Markov Chain Monte Carlo (MCMC) methods, specifically Gibbs Sampling, BPMF effectively handles sparse datasets and avoids overfitting.

The core advantage of this approach is **posterior averaging**: instead of committing to a single "best" factorization, the model averages predictions over many plausible factorizations, resulting in more robust and accurate ratings.

## Methodology

### Probabilistic Model

The model assumes that user latent vectors $U_u$ and item latent vectors $V_i$ are generated from Gaussian distributions:

$$
U_u \sim \mathcal{N}(\mu_U, \Lambda_U^{-1})
$$
$$
V_i \sim \mathcal{N}(\mu_V, \Lambda_V^{-1})
$$

The observed ratings $R_{ui}$ are then modeled as:

$$
R_{ui} \sim \mathcal{N}(U_u^T V_i, \alpha^{-1})
$$

where $\alpha$ is the observation precision.

### Gibbs Sampling Inference

Since exact inference is intractable, we use Gibbs Sampling to iteratively sample from the conditional distributions of the latent variables:

1.  **Sample User Vectors ($U$)**: Sample each $U_u$ conditional on $V$ and the ratings $R$.
2.  **Sample Item Vectors ($V$)**: Sample each $V_i$ conditional on $U$ and the ratings $R$.
3.  **Update Hyperparameters**: Update the hyperparameters $\mu_U, \Lambda_U, \mu_V, \Lambda_V$ given the current $U$ and $V$ samples, using conjugate Normal-Wishart priors.

### Prediction via Posterior Averaging

After a "burn-in" period (to allow the chain to reach stationarity), we collect samples from the posterior distribution. The final predicted rating is the average of the predictions from these samples:

$$
\hat{R}_{ui} \approx \frac{1}{T} \sum_{t=1}^T (U_u^{(t)})^T V_i^{(t)}
$$

## Repository Structure

```
Matrix_factorization/
├── data/                   # Dataset files (train/test splits)
│   ├── ratings_train.npy
│   └── ratings_test.npy
├── src/
│   ├── models/             # Model implementations
│   │   ├── bayesian.py     # BPMF via Gibbs Sampling
│   │   ├── ALS.py          # Alternating Least Squares baseline
│   │   └── GD_IU.py        # Gradient Descent baseline
│   └── grid_search.py      # Script for hyperparameter tuning and evaluation
├── report.pdf              # Detailed project report
└── requirements.txt        # Python dependencies
```

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository_url>
    cd Matrix_factorization
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

To run the grid search for BPMF hyperparameters and evaluate the model, execute:

```bash
python src/grid_search.py
```

### Key Parameters

The `bpmf_gibbs` function in `src/models/bayesian.py` and the grid search script accept the following parameters:

| Parameter | Description | Typical Values |
| :--- | :--- | :--- |
| `k` | Latent dimension size | 8, 12, 20 |
| `n_iterations` | Total number of Gibbs sampling iterations | 100 - 200 |
| `burn_in` | Number of initial iterations to discard | 20 - 50 |
| `alpha_fixed` | Observation precision (fixed) | 2.0 |

## Results

We evaluated the model on a sparse rating dataset and compared it against ALS and Gradient Descent baselines.

### Performance (RMSE)

| Model | Test RMSE |
| :--- | :--- |
| **BPMF (Bayesian)** | **~0.854 - 0.858** |
| ALS (Baseline) | ~0.94 |
| Gradient Descent (Baseline) | ~0.94 |

### Insights

-   **Convergence**: BPMF converges rapidly, often stabilizing within the first 10-20 iterations.
-   **Latent Dimension**: Increasing $k$ beyond 12 yields diminishing returns for this dataset, as the model capacity saturates relative to the data sparsity.
-   **Robustness**: The Bayesian averaging significantly improves generalization compared to the point estimates of ALS/GD.

## References

-   Salakhutdinov, R., & Mnih, A. (2008). Bayesian Probabilistic Matrix Factorization using Markov Chain Monte Carlo. *Proceedings of the 25th International Conference on Machine Learning (ICML)*.
