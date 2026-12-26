"""Opt-in Phase-1 calibration, before updating the observed set."""
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def timestamp():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def marginal_metrics(mean, variance, target, bins=10):
    """Observation marginals on the original scale; ENCE uses equal-count bins."""
    mean, variance, target = [v.detach().flatten().double().cpu() for v in (mean, variance, target)]
    if not (len(mean) == len(target) == len(variance) and len(mean)):
        raise ValueError("Need nonempty, aligned predictions and labels")
    if not torch.isfinite(torch.stack([mean, variance, target])).all() or (variance <= 0).any():
        raise ValueError("Non-finite inputs or nonpositive predictive variance")
    std = variance.sqrt()
    err = (mean - target).abs()
    squared = err.square()
    standardized = squared / variance
    groups = torch.tensor_split(variance.argsort(), min(len(mean), bins))
    rmv = torch.stack([variance[g].mean().sqrt() for g in groups])
    rmse = torch.stack([squared[g].mean().sqrt() for g in groups])

    def rho(a, b):
        if a.min() == a.max() or b.min() == b.max():
            return float("nan")
        return float(spearmanr(a.numpy(), b.numpy()).statistic)

    return {
        "mse": squared.mean().item(),
        "rmse": squared.mean().sqrt().item(),
        "mae": err.mean().item(),
        "spearman": rho(mean, target),
        "marginal_nlpd": (0.5 * (math.log(2 * math.pi) + variance.log() + standardized)).mean().item(),
        "msse": standardized.mean().item(),
        "coverage_95": (err <= 1.95996398454 * std).double().mean().item(),
        "ence": ((rmv - rmse).abs() / rmv).mean().item(),
        "mean_predictive_std": std.mean().item(),
        "uncertainty_error_spearman": rho(std, err),
    }


@torch.no_grad()
def evaluate(model, x, y, ids, epoch, out):
    start = timestamp()
    means, variances = [], []
    for block in x.split(256):
        posterior = model.posterior(block, observation_noise=True)
        means.append(posterior.mean.reshape(-1).cpu())
        variances.append(posterior.variance.reshape(-1).cpu())
    elapsed = timestamp() - start
    mu, var = torch.cat(means), torch.cat(variances)
    metrics = marginal_metrics(mu, var, y)
    pd.DataFrame({"epoch": epoch, "index": np.asarray(ids),
                  "target": y.flatten().cpu().numpy(), "mean": mu.numpy(),
                  "observation_variance": var.numpy()}).to_csv(
        Path(out) / "acquired_predictions.csv", index=False,
        mode="w" if epoch == 1 else "a", header=epoch == 1)
    return {f"acquired/{k}": v for k, v in {**metrics, "predict_seconds": elapsed}.items()}
