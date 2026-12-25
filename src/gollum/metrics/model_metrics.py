from gpytorch.metrics import (
    mean_standardized_log_loss,
    negative_log_predictive_density,
    quantile_coverage_error,
)
from linear_operator.utils.errors import NotPSDError
import math
import warnings
from scipy.stats import spearmanr
import wandb
import torch
import torch.nn.functional as F


def log_model_parameters(model, epoch=0):
    for name, param in model.named_hyperparameters():
        if "finetuning_model" not in name:
            transformed_name = name.replace("raw_", "")
            attr = model
            for part in transformed_name.split("."):
                attr = getattr(attr, part)
            if isinstance(attr, torch.Tensor):
                value = attr.cpu().detach().numpy()
            else:
                value = attr

        wandb.log({transformed_name: value, "epoch": epoch})


def calculate_predictive_calibration(preds, variances, y, stage="train", n_bins=10):
    """Calibration of single-output Gaussian predictive marginals."""
    preds = preds.reshape(-1)
    variances = variances.reshape(-1).to(preds)
    y = y.reshape(-1).to(preds)
    variances = variances.clamp_min(torch.finfo(variances.dtype).tiny)
    squared_error = (y - preds).square()
    std = variances.sqrt()
    standardized_error = squared_error / variances

    # ENCE uses equal-sized bins ordered by predicted uncertainty.
    bins = torch.tensor_split(variances.argsort(), min(n_bins, y.numel()))
    rmv = torch.stack([variances[idx].mean().sqrt() for idx in bins])
    rmse = torch.stack([squared_error[idx].mean().sqrt() for idx in bins])
    ence = ((rmv - rmse).abs() / rmv).mean()
    marginal_nlpd = 0.5 * (math.log(2 * math.pi) + variances.log() + standardized_error).mean()
    deviation = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.975)).to(preds)
    coverage = ((y - preds).abs() < deviation * std).double().mean()

    absolute_error = (y - preds).abs()
    error_spearman = float("nan")
    if y.numel() > 1 and std.min() < std.max() and absolute_error.min() < absolute_error.max():
        error_spearman = float(spearmanr(
            std.detach().cpu().numpy(), absolute_error.detach().cpu().numpy()
        ).correlation)

    return {
        f"{stage}/marginal_nlpd": marginal_nlpd.item(),
        f"{stage}/ence": ence.item(),
        f"{stage}/msse": standardized_error.mean().item(),
        f"{stage}/coverage_95": coverage.item(),
        f"{stage}/uncertainty_error_spearman": error_spearman,
        f"{stage}/mean_predictive_std": std.mean().item(),
    }


def calculate_model_fit_metrics(posterior, y, stage="train", train_y=None):
    """Score a single-output predictive distribution on the original target scale."""
    posterior = getattr(posterior, "mvn", posterior)
    preds = posterior.mean.reshape(-1)
    variances = posterior.variance.reshape(-1)
    y = y.reshape(-1).to(preds)
    mse = F.mse_loss(preds, y)
    mae = torch.mean(torch.abs(preds - y))
    total_variation = torch.sum((y - y.mean()) ** 2)
    r2 = y.new_tensor(float("nan"))
    if total_variation > 0:
        r2 = 1 - torch.sum((y - preds) ** 2) / total_variation
    try:
        nlpd = negative_log_predictive_density(posterior, y)
    except NotPSDError as exc:
        if stage != "acquired":
            raise
        # Only joint NLPD needs the full batch covariance. Keep marginal scores
        # and the already selected BO batch when its factorization fails.
        warnings.warn(f"Acquired joint NLPD unavailable: {exc}", RuntimeWarning)
        nlpd = y.new_tensor(float("nan"))
    if train_y is not None:
        train_y = train_y.reshape(-1).to(preds)
    if train_y is not None and (train_y.numel() < 2 or train_y.var() == 0):
        msll = y.new_tensor(float("nan"))
    else:
        msll = mean_standardized_log_loss(posterior, y, train_y=train_y)
    qce = quantile_coverage_error(posterior, y)

    metrics = {
        f"{stage}/mse": mse.item(),
        f"{stage}/mae": mae.item(),
        f"{stage}/r2": r2.item(),
        f"{stage}/nlpd": nlpd.item(),
        f"{stage}/msll": msll.item(),
        f"{stage}/qce": qce.item(),
        **calculate_predictive_calibration(preds, variances, y, stage=stage),
    }
    
   
    return metrics

def calculate_weighted_metrics(preds, y, stage="full"):
    quantiles = [0.99, 0.95, 0.90, 0.75]
    weighted_metrics = {}

    for q in quantiles:
        threshold = torch.quantile(y, q)
        weights = torch.where(y >= threshold, 3.0, 1.0)

        w_mse = torch.sum(weights * (preds - y)**2) / torch.sum(weights)
        w_mae = torch.sum(weights * torch.abs(preds - y)) / torch.sum(weights)
        w_r2 = 1 - (torch.sum(weights * (y - preds) ** 2) /
                    torch.sum(weights * (y - torch.mean(y)) ** 2))

        weighted_metrics[f"{stage}/weighted_mse@{int(q*100)}"] = w_mse.item()
        weighted_metrics[f"{stage}/weighted_mae@{int(q*100)}"] = w_mae.item()
        weighted_metrics[f"{stage}/weighted_r2@{int(q*100)}"] = w_r2.item()
    
    r2 = 1 - (torch.sum((y - preds) ** 2) / torch.sum((y - torch.mean(y)) ** 2))
    mse = F.mse_loss(preds, y)
    mae = torch.mean(torch.abs(preds - y))
    
    weighted_metrics[f"{stage}/mae"] = mae.item()
    weighted_metrics[f"{stage}/mse"] = mse.item()
    weighted_metrics[f"{stage}/r2"] = r2.item()

    return weighted_metrics


def log_model_fit_metrics(metrics, epoch=0, log_images=False):
    """
    Log model fit metrics to WandB.
    """
    log_data = {key: value for key, value in metrics.items()}
    log_data["epoch"] = epoch
    wandb.log(log_data)
