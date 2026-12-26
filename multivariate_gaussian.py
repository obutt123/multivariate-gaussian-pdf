"""Multivariate Gaussian PDF implemented from scratch."""

import numpy as np


def multivariate_gaussian_pdf(mean, cov, points):
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    points = np.asarray(points, dtype=float)

    n = mean.shape[0]
    det = np.linalg.det(cov)
    inv = np.linalg.inv(cov)
    const = 1.0 / ((2.0 * np.pi) ** (n / 2.0) * np.sqrt(det))

    results = []
    for x in points:
        diff = x - mean
        pdf = const * np.exp(-0.5 * diff.T @ inv @ diff)
        results.append(float(pdf))
        print(f"pdf at {x.tolist()} = {pdf:.8e}")
    return results


if __name__ == "__main__":
    mu = [1, 3, 5]
    Sigma = [[4, 2, 1],
             [2, 5, 2],
             [1, 2, 3]]
    points = [[2, 2, 2],
              [1, 4, 3],
              [1, 1, 5]]
    multivariate_gaussian_pdf(mu, Sigma, points)
