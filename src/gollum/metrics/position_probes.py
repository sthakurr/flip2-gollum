"""Position-specific ridge probes of pretrained and adapted ESM-C embeddings."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata


def fit_position_ridge(embeddings, targets, alpha, device, chunk_size=8):
    """Fit independent ridge regressions with unpenalized intercepts."""
    targets = targets.reshape(-1).to(device=device, dtype=torch.float64)
    centered_y = targets - targets.mean()
    weights, biases = [], []
    # Solve in the dual because the observed set is smaller than the embedding
    # dimension in the matched BO experiments.
    for chunk in embeddings.split(chunk_size, dim=1):
        features = chunk.to(device=device, dtype=torch.float64).transpose(0, 1)
        mean = features.mean(dim=1)
        centered = features - mean[:, None, :]
        gram = centered @ centered.transpose(1, 2)
        gram.diagonal(dim1=1, dim2=2).add_(alpha)
        dual = torch.linalg.solve(gram, centered_y.expand(len(chunk[0]), -1).unsqueeze(-1))
        weight = (centered.transpose(1, 2) @ dual).squeeze(-1)
        weights.append(weight)
        biases.append(targets.mean() - (mean * weight).sum(dim=1))
    return torch.cat(weights), torch.cat(biases)


def position_metrics(predictions, targets):
    targets = np.asarray(targets).reshape(-1, 1)
    errors = predictions - targets
    mse = np.mean(errors**2, axis=0)
    variance = np.var(targets)
    r2 = 1 - mse / variance if variance > 0 else np.full_like(mse, np.nan)
    ranks = rankdata(predictions, axis=0)
    ranks -= ranks.mean(axis=0)
    target_ranks = rankdata(targets, axis=0)
    target_ranks -= target_ranks.mean(axis=0)
    denominator = np.sqrt((ranks**2).sum(axis=0) * (target_ranks**2).sum())
    spearman = np.divide(
        (ranks * target_ranks).sum(axis=0), denominator,
        out=np.full_like(mse, np.nan), where=denominator > 0,
    )
    return {"mse": mse, "r2": r2, "spearman": spearman}


def residue_tokens(x):
    """Select aligned protein positions, excluding special tokens and padding."""
    ids, mask = x.chunk(2, dim=-1)
    lengths = mask.sum(dim=1).long()
    if not torch.all(lengths == lengths[0]) or lengths[0] < 3:
        raise ValueError("Position probes require equal-length aligned sequences")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Position probes require unnormalized ESM-C tokens")
    length = int(lengths[0]) - 2
    expected_mask = torch.arange(mask.shape[1], device=mask.device) < length + 2
    if not torch.all(mask.bool() == expected_mask):
        raise ValueError("Position probes require right-padded ESM-C tokens")
    return ids[:, 1:length + 1].long()


@torch.no_grad()
def evaluate_position_probes(featurizer, dm, epoch, alpha, output_dir, batch_size=32):
    """Fit probes on observed labels and evaluate on the pre-acquisition pool."""
    if not getattr(featurizer, "uses_esmc", False) or not hasattr(featurizer.llm, "disable_adapter"):
        raise ValueError("Position probes require a LoRA-adapted ESM-C featurizer")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Position probe ridge alpha must be finite and positive")

    tokens = residue_tokens(torch.cat([dm.train_x, dm.heldout_x]))
    consensus = tokens.mode(dim=0).values
    mutation_counts = (tokens != consensus).sum(dim=0).cpu().numpy()
    length = tokens.shape[1]
    llm = featurizer.llm
    device = next(llm.parameters()).device

    def embeddings(x):
        for batch in x.split(batch_size):
            ids = batch[:, :batch.shape[1] // 2].to(device=device, dtype=torch.long)
            yield llm(sequence_tokens=ids, sequence_id=None).embeddings[:, 1:length + 1].float()

    def evaluate():
        training = torch.cat([emb.cpu() for emb in embeddings(dm.train_x)])
        weights, biases = fit_position_ridge(training, dm.train_y, alpha, device)
        del training
        predictions = torch.cat([
            (torch.einsum("bld,ld->bl", emb.double(), weights) + biases).cpu()
            for emb in embeddings(dm.heldout_x)
        ])
        return position_metrics(predictions.numpy(), dm.heldout_y.cpu().numpy())

    # Disabling LoRA recovers the pretrained representation without loading a
    # second backbone. Preserve parameter flags and module modes for BO.
    parameter_flags = [(p, p.requires_grad) for p in llm.parameters()]
    module_modes = [(module, module.training) for module in llm.modules()]
    llm.eval()
    try:
        with llm.disable_adapter():
            before = evaluate()
        after = evaluate()
    finally:
        for parameter, requires_grad in parameter_flags:
            parameter.requires_grad_(requires_grad)
        for module, training in module_modes:
            module.training = training

    rows = pd.DataFrame({
        "epoch": epoch,
        "position": np.arange(1, length + 1),
        "mutation_site": mutation_counts > 0,
        "mutation_count": mutation_counts,
        "n_train": len(dm.train_y),
        "n_heldout": len(dm.heldout_y),
        "ridge_alpha": alpha,
    })
    metric_columns = []
    for metric in before:
        rows[f"before_{metric}"] = before[metric]
        rows[f"after_{metric}"] = after[metric]
        rows[f"delta_{metric}"] = after[metric] - before[metric]
        metric_columns.extend([f"before_{metric}", f"after_{metric}", f"delta_{metric}"])
    summary = rows.groupby(["epoch", "mutation_site"])[metric_columns].mean().reset_index()
    summary["n_positions"] = rows.groupby("mutation_site").size().reindex(summary.mutation_site).to_numpy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in (
        ("position_probes.csv", rows),
        ("position_probe_summary.csv", summary),
    ):
        path = output_dir / filename
        if epoch > 1 and path.exists():
            previous = pd.read_csv(path)
            frame = pd.concat([previous[previous.epoch != epoch], frame], ignore_index=True)
        frame.to_csv(path, index=False)
