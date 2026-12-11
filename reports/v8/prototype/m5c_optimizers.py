"""CEM and CMA-ES over a box, each calling one batch evaluator.

Both optimizers take the same contract: `ask(points)` returns one float per row
of a `(population, dimension)` array. Neither knows anything about the market,
so both are tested against a known quadratic as well as against the clearing.

Box handling is clipping: a sample outside the box is evaluated at its nearest
inside point, while the distribution update uses the sample drawn. This is
standard practice for a bounded domain and it biases the search towards the
boundary planes the optimum actually touches; the alternative, resampling,
wastes draws whenever the distribution straddles an edge.
"""

from __future__ import annotations

import numpy as np

#: Below this fraction of the box width a coordinate is treated as converged.
STD_FLOOR = 1e-3


def _report(gen, best_value, mean, std, extra=None):
    entry = {"generation": gen, "best_value": float(best_value),
             "mean": [float(v) for v in mean],
             "std": [float(v) for v in std]}
    if extra:
        entry.update(extra)
    return entry


def cem(ask, mean, std, low, high, *, population=32, generations=20,
        elite_fraction=0.25, smoothing=(0.7, 0.7), seed=0, callback=None):
    """Cross-entropy method with a diagonal Gaussian.

    `smoothing` damps the mean and the std; without it a population whose elite
    collapses onto one point loses the variance it needs to leave a flat region.
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    width = high - low
    mean, std = np.clip(np.asarray(mean, float), low, high), np.asarray(std, float)
    rng = np.random.default_rng(seed)
    elite_count = max(1, int(round(population * elite_fraction)))
    best_x, best_value, history = None, -np.inf, []
    for gen in range(generations):
        population_x = np.clip(rng.normal(mean, std, size=(population, mean.size)),
                               low, high)
        values = np.asarray(ask(population_x), float)
        order = np.argsort(values)[::-1]
        if values[order[0]] > best_value:
            best_value, best_x = float(values[order[0]]), population_x[order[0]].copy()
        elite = population_x[order[:elite_count]]
        mean = (smoothing[0] * mean + (1.0 - smoothing[0]) * elite.mean(axis=0))
        std = np.maximum(smoothing[1] * std
                         + (1.0 - smoothing[1]) * elite.std(axis=0),
                         STD_FLOOR * width)
        entry = _report(gen, best_value, mean, std)
        history.append(entry)
        if callback is not None:
            callback(entry)
    return {"best_x": best_x, "best_value": best_value,
            "mean": mean, "std": std, "history": history,
            "evaluations": population * generations}


def cmaes(ask, mean, sigma, low, high, *, population=32, generations=20,
          seed=0, callback=None):
    """The (mu/mu_w, lambda)-CMA-ES with rank-one and rank-mu updates.

    Full covariance, so it rotates towards a ridge the diagonal CEM cannot
    follow -- the reason for running both rather than one with two settings.
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    width = high - low
    n = int(np.asarray(mean).size)
    lam = population
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / weights.sum()
    mueff = 1.0 / float(np.sum(weights ** 2))
    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1,
              2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
    m = np.array(mean, float)
    sigma = float(sigma)
    C = np.eye(n)
    pc = np.zeros(n)
    ps = np.zeros(n)
    rng = np.random.default_rng(seed)
    best_x, best_value, history = None, -np.inf, []
    for gen in range(generations):
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(C)
        except np.linalg.LinAlgError:
            eigenvalues, eigenvectors = np.ones(n), np.eye(n)
        eigenvalues = np.maximum(eigenvalues, 1e-20)
        root = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        z = rng.standard_normal((lam, n))
        y = z @ root.T
        x = m + sigma * y
        x_eval = np.clip(x, low, high)
        values = np.asarray(ask(x_eval), float)
        order = np.argsort(values)[::-1]
        if values[order[0]] > best_value:
            best_value, best_x = float(values[order[0]]), x_eval[order[0]].copy()
        y_w = np.sum(weights[:, None] * y[order[:mu]], axis=0)
        m = m + sigma * y_w
        # `C^{-1/2} y_w` from the eigen root: root is C^{1/2}, so solve against it.
        ps = ((1.0 - cs) * ps
              + np.sqrt(cs * (2.0 - cs) * mueff) * np.linalg.solve(root, y_w))
        hs = (np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2.0 * (gen + 1)))
              / chi_n) < (1.4 + 2.0 / (n + 1.0))
        pc = (1.0 - cc) * pc + hs * np.sqrt(cc * (2.0 - cc) * mueff) * y_w
        rank_mu = np.sum([weights[i] * np.outer(y[order[i]], y[order[i]])
                          for i in range(mu)], axis=0)
        C = ((1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc)
                                          + (1.0 - hs) * cc * (2.0 - cc) * C)
             + cmu * rank_mu)
        sigma = sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0))
        if not np.isfinite(sigma) or sigma <= 0.0:
            sigma = float(np.mean(width) * 1e-6)
        std = sigma * np.sqrt(np.diag(C))
        entry = _report(gen, best_value, m, std, {"sigma": float(sigma)})
        history.append(entry)
        if callback is not None:
            callback(entry)
    std = sigma * np.sqrt(np.maximum(np.diag(C), 1e-20))
    return {"best_x": best_x, "best_value": best_value,
            "mean": m, "std": std, "sigma": float(sigma), "history": history,
            "evaluations": lam * generations}
