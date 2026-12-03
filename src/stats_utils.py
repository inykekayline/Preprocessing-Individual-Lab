"""Statistical helpers that are not available in the allowed libraries.

- em_mvn: maximum-likelihood mean and covariance of a multivariate normal with missing
  values, estimated with the EM algorithm.
- littles_mcar_test: Little's (1988) chi-square test of the MCAR hypothesis.
- binary_encode: binary encoding of a categorical column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _patterns(X: np.ndarray):
    """Group row indices by their missingness pattern (True = observed)."""
    observed = ~np.isnan(X)
    keys, inverse = np.unique(observed, axis=0, return_inverse=True)
    return keys, inverse.ravel()


def em_mvn(X: np.ndarray, max_iter: int = 200, tol: float = 1e-6):
    """EM estimate of the mean vector and covariance matrix when X contains NaN.

    E-step: for every row, the missing part is replaced by its conditional expectation
    given the observed part, and the conditional covariance is added to the second
    moment. M-step: the mean and covariance are recomputed from those sufficient
    statistics. Rows are processed in groups that share the same missingness pattern.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    keys, inverse = _patterns(X)
    mu = np.nanmean(X, axis=0)
    sigma = np.diag(np.nanvar(X, axis=0))
    for _ in range(max_iter):
        sum_x = np.zeros(p)
        sum_xx = np.zeros((p, p))
        for k, obs in enumerate(keys):
            rows = X[inverse == k]
            mis = ~obs
            if not obs.any():
                filled = np.tile(mu, (len(rows), 1))
                cond_cov = sigma.copy()
            else:
                filled = rows.copy()
                cond_cov = np.zeros((p, p))
                if mis.any():
                    s_oo_inv = np.linalg.pinv(sigma[np.ix_(obs, obs)])
                    s_mo = sigma[np.ix_(mis, obs)]
                    reg = s_mo @ s_oo_inv
                    filled[:, mis] = mu[mis] + (rows[:, obs] - mu[obs]) @ reg.T
                    cond_cov[np.ix_(mis, mis)] = sigma[np.ix_(mis, mis)] - reg @ s_mo.T
            sum_x += filled.sum(axis=0)
            sum_xx += filled.T @ filled + len(rows) * cond_cov
        new_mu = sum_x / n
        new_sigma = sum_xx / n - np.outer(new_mu, new_mu)
        converged = np.max(np.abs(new_mu - mu)) < tol and np.max(np.abs(new_sigma - sigma)) < tol
        mu, sigma = new_mu, new_sigma
        if converged:
            break
    return mu, sigma


def littles_mcar_test(df: pd.DataFrame) -> dict:
    """Little's MCAR test.

    d2 = sum_j n_j (ybar_j - mu_j)^T Sigma_j^{-1} (ybar_j - mu_j), where j runs over the
    missingness patterns, ybar_j is the mean of the observed variables in pattern j and
    mu_j, Sigma_j are the EM estimates restricted to those variables. Under MCAR, d2
    follows a chi-square distribution with sum_j p_j - p degrees of freedom.

    Returns a dict with the statistic, degrees of freedom, p-value and number of patterns.
    """
    X = df.to_numpy(dtype=float)
    p = X.shape[1]
    mu, sigma = em_mvn(X)
    keys, inverse = _patterns(X)
    d2 = 0.0
    dof = 0
    for k, obs in enumerate(keys):
        if not obs.any():
            continue
        rows = X[inverse == k][:, obs]
        diff = rows.mean(axis=0) - mu[obs]
        s_inv = np.linalg.pinv(sigma[np.ix_(obs, obs)])
        d2 += len(rows) * float(diff @ s_inv @ diff)
        dof += int(obs.sum())
    dof -= p
    p_value = float(stats.chi2.sf(d2, dof))
    return {"statistic": d2, "df": dof, "p_value": p_value, "n_patterns": int(len(keys))}


def binary_encode(series: pd.Series, prefix: str | None = None) -> pd.DataFrame:
    """Binary encoding: map each category to an integer code, then write the code in
    base 2 with one column per bit. k categories need ceil(log2(k + 1)) columns instead
    of k for one-hot. Code 0 is kept for unseen or missing values."""
    prefix = prefix or str(series.name)
    categories = pd.Index(sorted(series.dropna().unique()))
    codes = categories.get_indexer(series) + 1  # -1 (unknown) becomes 0
    n_bits = int(np.ceil(np.log2(len(categories) + 1)))
    bits = (codes[:, None] >> np.arange(n_bits)[::-1]) & 1
    return pd.DataFrame(bits, index=series.index, columns=[f"{prefix}_bin{i}" for i in range(n_bits)])
