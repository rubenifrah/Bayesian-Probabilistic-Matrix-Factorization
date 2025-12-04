import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wishart


def sample_wishart(df, scale):
    return wishart(df=df, scale=scale).rvs()

def rmse_observed(R, R_pred):
    mask = ~np.isnan(R)
    if mask.sum() == 0:
        return np.nan
    return np.sqrt(np.mean((R[mask] - R_pred[mask])**2))

def bpmf_gibbs(R_train, R_test = None, k=10, n_iterations=1000, burn_in=500,
                        U_init=None, V_init=None,
                        mu0=None, beta0=2.0, W0=None, nu0=None,
                        alpha_fixed=2.0,
                        lam=0.5,
                        verbose=True, random_state=0):
    """
    BPMF Gibbs sampler qui initialise U,V par des estimés MAP (PMF via ALS) si fournis ou demande un pretrain.
    - R: matrice (n_users, n_items) avec np.nan pour missing
    - alpha_fixed: valeur d'alpha (precision) fixée à 2.0 comme dans l'article (si None, on pourrait échantillonner)
    - pmf_pretrain: si True et U_init/V_init non fournis, on entraîne un PMF-ALS rapide pour initialiser
    """
    rng = np.random.RandomState(random_state) # meme chose que seed()

    R_train = np.array(R_train, dtype=float)
    n_users, n_items = R_train.shape
    mask = ~np.isnan(R_train)

    # priors défauts
    if mu0 is None:
        mu0 = np.zeros(k)
    if W0 is None:
        W0 = np.eye(k)
    if nu0 is None:
        nu0 = k   # minimal

    if U_init == None or V_init == None:
        U = 0.1 * rng.randn(n_users, k)
        V = 0.1 * rng.randn(n_items, k)

    # hyperparamètres initiaux, comme dit dans l'article
    mu_U = np.mean(U, axis=0)
    mu_V = np.mean(V, axis=0)
    Lambda_U = np.eye(k)
    Lambda_V = np.eye(k)
    alpha = float(alpha_fixed)

    # précompute indices, optimiser par chatgpt
    items_by_user = [np.where(mask[u])[0] for u in range(n_users)]
    users_by_item = [np.where(mask[:, i])[0] for i in range(n_items)]

    sum_U = np.zeros_like(U)
    sum_V = np.zeros_like(V)
    n_collected = 0
    history_rmse_train = []
    if R_test is not None:
        history_rmse_test = []

    sum_R = np.zeros((n_users, n_items))



    # Gibbs sampler
    for it in range(1, n_iterations + 1):
        
        # Pour U
        for u in range(n_users):
            idx_items = items_by_user[u]
            if idx_items.size == 0:
                cov = np.linalg.inv(Lambda_U)
                U[u] = mu_U + rng.multivariate_normal(np.zeros(k), cov)
                continue
            
            V_i = V[idx_items]
            r_u = R_train[u, idx_items]
            
            # posterior distribution
            # Calcule du posterior variance: 
            # alpha * sum_j v_j v_j^T + Lambda_U (formule 12)
            precision = alpha * (V_i.T @ V_i) + Lambda_U
            cov = np.linalg.inv(precision) # posterior covariance

            # posterior mean: cov * (alpha * sum_j v_j * r_uj + Lambda_U @ mu_U) (formule 13)
            rhs = alpha * (V_i.T @ r_u) + (Lambda_U @ mu_U)
            mean = cov @ rhs

            #  Ui^t+1 = p(Ui| R, Vt, omegau^t) (formule 11)
            # sample U[u] ~ N(postrior_mean, posterior_cov)
            U[u] = mean + rng.multivariate_normal(np.zeros(k), cov)

        # sample V
        for i in range(n_items):
            idx_users = users_by_item[i]
            if idx_users.size == 0:
                cov = np.linalg.inv(Lambda_V)
                V[i] = mu_V + rng.multivariate_normal(np.zeros(k), cov)
                continue
            U_j = U[idx_users]
            r_i = R_train[idx_users, i]

            # posterior variance of Vt
            precision = alpha * (U_j.T @ U_j) + Lambda_V
            cov = np.linalg.inv(precision)
            
            # posterior mean of Vt
            rhs = alpha * (U_j.T @ r_i) + (Lambda_V @ mu_V)
            mean = cov @ rhs

            # formule (11), appliquée à V
            V[i] = mean + rng.multivariate_normal(np.zeros(k), cov)

        # On met à jour les hyperparamètres de U 
        nU = n_users

        mean_U = np.mean(U, axis=0)
        # S = sum (U_u - mean_U)(U_u - mean_U)^T
        U_centered = U - mean_U
        S_U = U_centered.T @ U_centered

        # Posterior parameters
        beta_n = beta0 + nU
        mu_n = (beta0 * mu0 + nU * mean_U) / beta_n
        nu_n = nu0 + nU # OK

        # On est au niveau en haut à droite sur la page 4
        # W_n^{-1} = W0^{-1} + S_U + (beta0 * nU / beta_n) * (mean_U - mu0)(mean_U - mu0)^T
        diff = (mean_U - mu0).reshape(-1, 1)
        W0_inv = np.linalg.inv(W0)
        Wn_inv = W0_inv + S_U + (beta0 * nU / beta_n) * (diff @ diff.T)
        Wn = np.linalg.inv(Wn_inv)

        # On applique la formule (14)
        # Lambda_U ~ Wishart(nu_n, Wn)
        Lambda_U = sample_wishart(nu_n, Wn)
        cov_muU = np.linalg.inv(beta_n * Lambda_U)
        # Sample mu_U ~ N(mu_n, (1/beta_n) Lambda_U^{-1})
        # partie gauche
        mu_U = mu_n + rng.multivariate_normal(np.zeros(k), cov_muU)

        # On met à jour les hyperparamètres de U 
        nV = n_items
        mean_V = np.mean(V, axis=0)
        V_centered = V - mean_V
        S_V = V_centered.T @ V_centered
        beta_n_v = beta0 + nV
        mu_n_v = (beta0 * mu0 + nV * mean_V) / beta_n_v
        nu_n_v = nu0 + nV
        diff_v = (mean_V - mu0).reshape(-1, 1)
        Wn_inv_v = W0_inv + S_V + (beta0 * nV / beta_n_v) * (diff_v @ diff_v.T)
        Wn_v = np.linalg.inv(Wn_inv_v)
        Lambda_V = sample_wishart(nu_n_v, Wn_v)
        cov_muV = np.linalg.inv(beta_n_v * Lambda_V)
        mu_V = mu_n_v + rng.multivariate_normal(np.zeros(k), cov_muV)

        # RMSE on observed for current sample
        R_pred = U @ V.T

        rmse_cur_train = rmse_observed(R_train, R_pred)

        history_rmse_train.append(rmse_cur_train)
        if R_test is not None:
            rmse_cur_test = rmse_observed(R_test, R_pred)
            history_rmse_test.append(rmse_cur_test)
        if verbose and (it <= 10 or it % max(1, n_iterations // 10) == 0):
            print(f"[BPMF] iter {it}/{n_iterations} - RMSE train: {rmse_cur_train:.4f} - RMSE test: {rmse_cur_test:.4f}")

        # Récupère U et V après burn_in
        if it >= burn_in:
            sum_U += U
            sum_V += V
            sum_R += U @ V.T
            n_collected += 1
            
    U_mean = sum_U / n_collected
    V_mean = sum_V / n_collected
    R_from_means = U_mean @ V_mean.T         # Ancienne approximation
    R_pred_mean = sum_R / n_collected             # Nouvelle prédiction bayésienne



    return R_pred_mean, {
    "U_mean": U_mean,
    "V_mean": V_mean,
    "R_mean": R_from_means,   # on conserve l’ancienne clé si le reste du code l’utilise
    "R_pred": R_pred_mean,         # nouvelle sortie à utiliser
    "history_rmse": np.array(history_rmse_train),
    "history_rmse_test": np.array(history_rmse_test) if R_test is not None else None,
    "mu_U": mu_U, "Lambda_U": Lambda_U,
    "mu_V": mu_V, "Lambda_V": Lambda_V,
    "n_collected": n_collected
}
