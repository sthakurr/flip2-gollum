"""Exact finite-pool Kermut adapter. The optimizer sees one immutable row ID per sequence."""
from functools import lru_cache
from pathlib import Path

import gpytorch
import numpy as np
import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from torch.nn.functional import one_hot

from gollum.surrogate_models.gp import SurrogateModel
from ._upstream import ExactGPKermut, Kermut
from .features import AA, EMBEDDING_DIM, MODEL, read_manifest


@lru_cache(maxsize=2)
def _features(directory, fingerprint):
    # Arrays are read-only memory maps. Gather just one block before device transfer.
    return {p.stem: np.load(p, mmap_mode="r") for p in Path(directory).glob("*.npy")}


class KermutGP(SurrogateModel, Model):
    """Exact single-output GP for discrete top-k UCB. Input column = cached row ID."""

    def __init__(self, train_x: torch.Tensor = None, train_y: torch.Tensor = None, cache_dir: str = None,
                 variant: str = "kermut_full", n_steps: int = 150, lr: float = 0.1,
                 chunk_size: int = 256):
        super().__init__()
        if variant not in {"kermut_full", "kermut_constant_mean",
                           "kermut_structure_only", "kermut_sequence_only"}:
            raise ValueError(f"Invalid Kermut variant: {variant}")
        if train_x is None or train_y is None or not cache_dir:
            raise ValueError("Kermut needs train_x, train_y and cache_dir")
        if n_steps < 0 or chunk_size < 1 or train_x.shape != train_y.shape or train_x.shape[1:] != (1,):
            raise ValueError("Expected [n,1] row IDs and targets, nonnegative steps and positive chunk size")
        meta = read_manifest(cache_dir)
        if meta.get("model") != MODEL or meta.get("version") != 2:
            raise ValueError("Rebuild frozen features with the ESM-C 600M benchmark preprocessor")
        self.features = _features(cache_dir, meta["fingerprint"])
        self.chunk_size = chunk_size
        self.n_steps, self.lr = n_steps, lr
        self.full = variant == "kermut_full"
        self.global_kernel = variant != "kermut_structure_only"
        self.local_kernel = variant != "kermut_sequence_only"
        self.device = train_x.device
        self._num_outputs = 1
        self.register_buffer("train_x", train_x)
        self.register_buffer("train_y", train_y)
        y = train_y.flatten().float()
        self.offset = y.mean()
        self.scale = y.std() if len(y) > 1 and y.std() > 0 else y.new_ones(())
        targets = (y - self.offset) / self.scale
        features = self._pack(train_x)
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_prior=gpytorch.priors.HalfCauchyPrior(scale=0.1)
        )
        if self.local_kernel:
            wt = torch.tensor([AA.index(a) for a in meta["reference"]])
            kernel = Kermut(torch.tensor(self.features["probs"]),
                            one_hot(wt, 20).flatten(), torch.tensor(self.features["coords"]),
                            h_scale=1., h_lengthscale=.1, d_lengthscale=.1, p_lengthscale=.1)
            self.gp = ExactGPKermut(features, targets, likelihood, kernel,
                                    use_zero_shot=self.full, use_global_kernel=self.global_kernel,
                                    embedding_dim=EMBEDDING_DIM)
        else:
            from ._upstream import ExactGPModelRBF
            self.gp = ExactGPModelRBF(features, targets, likelihood, use_zero_shot=False)
        self.gp.to(train_x.device)
        self._factor = None

    @property
    def num_outputs(self):
        return 1

    @property
    def batch_shape(self):
        return torch.Size()

    def _pack(self, x):
        idx = x.reshape(-1).detach().cpu().numpy()
        if not np.all((idx >= 0) & (idx < len(self.features["tokens"])) & (idx == np.floor(idx))):
            raise ValueError("Expected original unscaled Kermut candidate IDs")
        idx = idx.astype(np.int64)

        def take(key):
            if key not in self.features:
                raise ValueError(f"Missing cached {key} for requested Kermut arm")
            return torch.from_numpy(self.features[key][idx]).to(self.device)

        pieces = []
        if self.local_kernel:
            pieces.append(one_hot(take("tokens").long(), 20).flatten(1).float())
        if self.full:
            pieces.append(take("scores").reshape(-1, 1))
        if self.global_kernel:
            pieces.append(take("embeddings"))
        return torch.cat(pieces, dim=1)

    def fit(self):
        self._factor = None
        self.gp.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.gp.likelihood, self.gp)
        optimizer = torch.optim.AdamW(self.gp.parameters(), lr=self.lr)
        (x,) = self.gp.train_inputs
        for _ in range(self.n_steps):
            optimizer.zero_grad()
            loss = -mll(self.gp(x), self.gp.train_targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Kermut negative MLL")
            loss.backward()
            optimizer.step()
        self.eval()

    def _parts(self, x):
        if self.global_kernel:
            embeddings = x[:, -EMBEDDING_DIM:]
            x = x[:, :-EMBEDDING_DIM]
        else:
            embeddings = None
        if self.full:
            return x[:, :-1], embeddings, x[:, -1]
        return x, embeddings, None

    def _cross(self, x, y, diag=False):
        # Call the pinned kernel on bounded blocks. No joint train + pool evaluation.
        if not self.local_kernel:
            return self.gp.covar_module(x, y, diag=diag).to_dense()
        a, ex, _ = self._parts(x)
        b, ey, _ = self._parts(y)
        kernel = self.gp.k_1
        if diag:
            # Sum only intra-variant mutation pairs. The upstream forward assumes
            # 2D inputs and would otherwise evaluate all pairs within the chunk.
            toks = a.reshape(len(a), -1, 20).argmax(-1)
            row, pos = torch.where(toks != kernel.wt_toks)
            counts = torch.bincount(row, minlength=len(a))
            result = a.new_zeros(len(a))
            if row.numel():
                # Group by mutation count to avoid padding sparse mutants to max length.
                for count in counts.unique().tolist():
                    if not count:
                        continue
                    mask = counts == count
                    keep = mask[row]
                    sites = pos[keep].view(-1, count)
                    p = kernel.conditional_probs[sites, toks[mask].gather(1, sites)].log()
                    d = torch.cdist(kernel.coords[sites], kernel.coords[sites],
                                    compute_mode="donot_use_mm_for_euclid_dist")
                    h = kernel.hellinger[sites[:, :, None], sites[:, None, :]]
                    diff = (p[:, :, None] - p[:, None, :]).abs()
                    result[mask] = kernel.h_scale * (
                        torch.exp(-kernel.d_lengthscale * d)
                        * torch.exp(-kernel.h_lengthscale * h)
                        * torch.exp(-kernel.p_lengthscale * diff)
                    ).sum((1, 2))
        else:
            result = kernel.forward(a.contiguous(), b.contiguous())
        if not self.global_kernel:
            return result
        weight = self.gp.alpha.sigmoid()
        return weight * result + (1 - weight) * self.gp.k_2(ex, ey, diag=diag).to_dense()

    @torch.no_grad()
    def _moments(self, x, noisy, joint=False):
        (observed,) = self.gp.train_inputs
        if self._factor is None:
            prior = self.gp.likelihood(self.gp.forward(observed))
            chol = torch.linalg.cholesky(prior.covariance_matrix)
            residual = self.gp.train_targets - prior.mean
            self._factor = chol, torch.cholesky_solve(residual[:, None], chol).flatten()
        chol, weights = self._factor
        candidates = self._pack(x)
        tokens, _, scores = self._parts(candidates)
        mu = self.gp.mean_module(tokens)
        if self.full:
            mu = mu + self.gp.zero_shot_scale * scores
        cross = self._cross(candidates, observed)
        mu = mu + cross @ weights
        solved = torch.linalg.solve_triangular(chol, cross.T, upper=False)
        cov = self._cross(candidates, candidates, diag=not joint)
        if joint:
            cov = cov - solved.T @ solved
            if noisy:
                cov.diagonal().add_(self.gp.likelihood.noise)
        else:
            cov = (cov - solved.square().sum(0)).clamp_min(1e-6)
            if noisy:
                cov = cov + self.gp.likelihood.noise
        return (mu * self.scale + self.offset).to(x), (cov * self.scale.square()).to(x)

    def posterior(self, X, observation_noise=False, posterior_transform=None, **kwargs):
        """BoTorch analytic UCB uses [batch,1,1]. Bound dense joint requests."""
        if X.shape[-1] != 1 or not isinstance(observation_noise, bool):
            raise ValueError("Kermut expects scalar row IDs and boolean observation_noise")
        q = X.shape[-2]
        if q == 1:
            mu, var = self.predict(X.reshape(-1, 1), observation_noise=observation_noise)
            shape = X.shape[:-1]
            from linear_operator.operators import DiagLinearOperator
            dist = gpytorch.distributions.MultivariateNormal(
                mu.reshape(shape), DiagLinearOperator(var.reshape(shape)))
        elif X.ndim == 2 and q <= self.chunk_size:
            mu, cov = self._moments(X, observation_noise, joint=True)
            from linear_operator.operators import DenseLinearOperator
            dist = gpytorch.distributions.MultivariateNormal(mu, DenseLinearOperator(cov))
        else:
            raise ValueError("Use predict() for chunked marginal predictions on a large pool")
        result = GPyTorchPosterior(dist)
        return posterior_transform(result) if posterior_transform else result

    def predict(self, x, observation_noise=True, return_var=True, return_posterior=False):
        if return_posterior:
            return self.posterior(x, observation_noise=observation_noise)
        chunks = [self._moments(block, observation_noise) for block in x.split(self.chunk_size)]
        mean, var = (torch.cat(parts).unsqueeze(-1) for parts in zip(*chunks))
        return (mean, var) if return_var else mean
