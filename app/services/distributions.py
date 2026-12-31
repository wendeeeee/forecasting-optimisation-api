import numpy as np
from scipy.stats import poisson, nbinom

def forecast_ppf(quantile, mean, alpha):
    quantile, mean, alpha = np.broadcast_arrays(
        np.asarray(quantile, dtype=float),
        np.asarray(mean, dtype=float),
        np.asarray(alpha, dtype=float)
    )
    values = np.empty(mean.shape, dtype=float)
    poisson_mask = alpha == 0
    nb_mask = alpha > 0
    if poisson_mask.any():
        values[poisson_mask] = poisson.ppf(quantile[poisson_mask], mean[poisson_mask])
    if nb_mask.any():
        size = 1 / alpha[nb_mask]
        probability = 1 / (1 + alpha[nb_mask] * mean[nb_mask])
        values[nb_mask] = nbinom.ppf(quantile[nb_mask], size, probability)
    return values

def forecast_cdf(values, mean, alpha):
    if alpha == 0:
        return poisson.cdf(values, mean)
    size = 1 / alpha
    probability = 1 / (1 + alpha * mean)
    return nbinom.cdf(values, size, probability)
