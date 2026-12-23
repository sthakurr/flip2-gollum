# from __future__ import annotations
import sys

from gollum.featurization.deep import BaseNNFeaturizer
from botorch import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.likelihoods.gaussian_likelihood import GaussianLikelihood
from gpytorch.means import ConstantMean
from torch.optim.lr_scheduler import StepLR

from botorch.optim.fit import fit_gpytorch_mll_torch
from botorch.optim.core import torch_minimize
from botorch.optim.stopping import ExpMAStoppingCriterion
import wandb
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP

from abc import ABC, abstractmethod
from gpytorch.means.mean import Mean
from gpytorch.module import Module
from gpytorch.kernels import MaternKernel, ScaleKernel

from typing import Union
import numpy as np
import torch
import gpytorch
import os



os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


class SurrogateModel(ABC):
    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass



class GP(SurrogateModel, SingleTaskGP):
    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        likelihood: Union[GaussianLikelihood, None] = None,
        covar_module: Union[Module, None] = None,
        mean_module: Union[Mean, None] = None,
        standardize: bool = True,
        normalize: bool = False,
        initial_noise_val: float = 1e-4,
        noise_constraint: float = 1e-5,
        initial_outputscale_val: float = 1.0,
        initial_lengthscale_val: float = 1.0,
        gp_lr: float = 0.2,
    ) -> None:

        super().__init__(
            train_X=train_x,
            train_Y=train_y,
            likelihood=likelihood,
            covar_module=covar_module,
            mean_module=mean_module,
            outcome_transform=Standardize(train_y.shape[-1]) if standardize else None,
            input_transform=Normalize(train_x.shape[-1]) if normalize else None,
        )

        self.train_x = train_x
        self.train_y = train_y

        self.likelihood.noise_covar.register_constraint(
            "raw_noise", GreaterThan(noise_constraint)
        )

        hypers = {
            "likelihood.noise_covar.noise": torch.tensor(initial_noise_val),
            "covar_module.base_kernel.lengthscale": torch.tensor(initial_lengthscale_val),
            "covar_module.outputscale": torch.tensor(initial_outputscale_val),
        }

        existing_parameters = {name for name, _ in self.named_parameters()}
        print(f"Existing parameters in the model: {existing_parameters}")
        hypers_to_use = {
            k: torch.tensor(v)
            for k, v in hypers.items()
            if k in existing_parameters and v is not None
        }

        self.initialize(**hypers_to_use)
        self.gp_lr = gp_lr
        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def fit(self):
        self.train()
        self.likelihood.train()
        mll = ExactMarginalLogLikelihood(self.likelihood, self)
        mll.train()
        mll = mll.to(self.train_x)

        if wandb.run is not None and not wandb.run.disabled:
            with torch.no_grad():
                kx = self.transform_inputs(self.train_x)
                wandb.log({
                    "embed/median_pairwise_dist": torch.pdist(kx).median().item(),
                    "fit_step": 0,
                })

        try:

            fit_gpytorch_mll(
                mll
            )

        except Exception as e:
            print(f"Exception caught during fit: {str(e)}")

    def predict(
        self, x, observation_noise=False, return_var=True, return_posterior=False
    ):
        self.eval()
        self.likelihood.eval()

        with torch.no_grad():
            posterior = self.posterior(x, observation_noise=observation_noise)
        return (
            posterior
            if return_posterior
            else (posterior.mean, posterior.variance) if return_var else posterior.mean
        )


class DeepGP(SurrogateModel, SingleTaskGP):
    def __init__(
        self,
        train_x: Union[np.ndarray, torch.Tensor] = None,
        train_y: Union[np.ndarray, torch.Tensor] = None,
        likelihood: Union[GaussianLikelihood, None] = None,
        covar_module: Union[Module, None] = None,
        mean_module: Union[Mean, None] = None,
        standardize: bool = True,
        normalize: bool = False,
        initial_noise_val: float = 1e-4,
        noise_constraint: float = 1e-5,
        initial_outputscale_val: float = 2.0,
        initial_lengthscale_val: float = 5,
        ft_lr: float = 0.002,
        gp_lr: float = 0.02,
        gp_step_lr: float = 0.95,
        wd: float = 1e-3,
        wd_llm: float = 1e-3,
        scale_embeddings: bool = True,
        train_mll_additionally: bool = False,
        finetuning_model: Union[None, BaseNNFeaturizer] = None,
        max_fit_iter: int = 100,
        finetuning_mode: str = "joint",
    ) -> None:

        if finetuning_mode not in ("joint", "supervised"):
            raise ValueError("finetuning_mode must be 'joint' or 'supervised'")

        tkwargs = {
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            "dtype": torch.float64,
        }
        train_x = train_x.to(torch.float64)
        train_y = train_y.to(**tkwargs)

        # TODO device handling
        super().__init__(
            train_X=train_x,
            train_Y=train_y,
            likelihood=likelihood,
            covar_module=covar_module,
            mean_module=mean_module,
            outcome_transform=Standardize(train_y.shape[-1]) if standardize else None,
            input_transform=Normalize(train_x.shape[-1]) if normalize else None,
        )

        self.train_x = train_x
        self.train_y = train_y

        if covar_module is None:
            covar_module = ScaleKernel(MaternKernel(nu=2.5))
        if mean_module is None:
            mean_module = ConstantMean()

        self.mean_module = mean_module
        self.covar_module = covar_module

        self.finetuning_model = finetuning_model
        self.finetuning_model = self.finetuning_model.to(**tkwargs)
        self.likelihood.noise_covar.register_constraint(
            "raw_noise", GreaterThan(noise_constraint)
        )

        hypers = {
            "likelihood.noise_covar.noise": torch.tensor(initial_noise_val),
            "covar_module.base_kernel.lengthscale": torch.tensor(initial_lengthscale_val),
            "covar_module.outputscale": torch.tensor(initial_outputscale_val),
        }

        existing_parameters = {name for name, _ in self.named_parameters()}
        hypers_to_use = {
            k: torch.tensor(v)
            for k, v in hypers.items()
            if k in existing_parameters and v is not None
        }
        self.initialize(**hypers_to_use)
        self.train_x = self.train_x.to(**tkwargs)
        self.train_y = self.train_y.to(**tkwargs)
        self.scale_to_bounds = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)

        self.ft_lr = ft_lr
        self.gp_lr = gp_lr
        self.gp_step_lr = gp_step_lr
        self.wd = wd
        self.wd_llm = wd_llm
        self.scale_embeddings = scale_embeddings
        self.train_mll_additionally = train_mll_additionally
        self.max_fit_iter = max_fit_iter
        self.finetuning_mode = finetuning_mode

        self.to_gpu()

    def embed(self, x):
        """Featurize + scale x into the space the kernel sees (what forward feeds
        the mean/covar modules)."""
        if self.finetuning_mode == "supervised":
            self.finetuning_model.eval()
            with torch.no_grad():
                finetuned = self.finetuning_model(x)
        else:
            finetuned = self.finetuning_model(x)
        if self.scale_embeddings:
            finetuned = self.scale_to_bounds(finetuned)
        return finetuned

    def forward(self, x):
        finetuned = self.embed(x)
        self.finetuned = finetuned
        return self._embedding_distribution(finetuned)

    def _embedding_distribution(self, embeddings):
        mean_x = self.mean_module(embeddings)
        covar_x = self.covar_module(embeddings)

        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def _kernel_input(self):
        """Projected + scaled train embeddings — the space the kernel sees."""
        emb = self.finetuning_model(self.train_x)
        if self.scale_embeddings:
            emb = self.scale_to_bounds(emb)
        return emb

    def to_gpu(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.likelihood.to(device)
        self.finetuning_model.to(device)
        self.train_x = self.train_x.to(device)
        self.train_targets = self.train_targets.to(device)
        self.train_y = self.train_y.to(device)

    def _fit_supervised(self):
        embedding_dim = (
            self.finetuning_model.projection_dim or self.finetuning_model.input_dim
        )
        head = torch.nn.Linear(embedding_dim, 1).to(self.train_y)
        parameters = {
            name: param
            for name, param in self.finetuning_model.named_parameters()
            if param.requires_grad
        }
        parameters.update({
            f"regression_head.{name}": param for name, param in head.named_parameters()
        })
        optimizer = torch.optim.AdamW(
            parameters.values(), lr=self.ft_lr, weight_decay=self.wd_llm
        )
        scheduler = StepLR(optimizer, step_size=1, gamma=self.gp_step_lr)

        def mse_closure():
            optimizer.zero_grad()
            predictions = head(self.finetuning_model(self.train_x)).squeeze(-1)
            loss = torch.nn.functional.mse_loss(
                predictions, self.train_targets.reshape_as(predictions)
            )
            loss.backward()
            if wandb.run is not None and not wandb.run.disabled:
                wandb.log({
                    "loss/supervised_mse": loss.item(),
                    "lr/llm_lr": optimizer.param_groups[0]["lr"],
                })
            return loss, [param.grad for param in parameters.values()]

        result = torch_minimize(
            closure=mse_closure,
            parameters=parameters,
            optimizer=optimizer,
            scheduler=scheduler,
            step_limit=self.max_fit_iter,
            stopping_criterion=ExpMAStoppingCriterion(),
        )
        self.supervised_fit_steps = result.step
        self.supervised_mse = result.fval
        optimizer.zero_grad(set_to_none=True)
        self.finetuning_model.requires_grad_(False)
        self.finetuning_model.eval()
        print(f"[supervised] DONE {result.step} steps, MSE={result.fval:.6f}", flush=True)

    def fit(self):
        self.train()
        self.likelihood.train()
        self.finetuning_model.train()
        mll = ExactMarginalLogLikelihood(self.likelihood, self)
        mll.train()

        # Learned pooling weights are created lazily on the first forward.
        if getattr(self.finetuning_model, "pooling_method", None) == "learned":
            with torch.no_grad():
                self.finetuning_model(self.train_x)

        train_embeddings = None
        if self.finetuning_mode == "supervised":
            self._fit_supervised()
            train_embeddings = self.embed(self.train_x)

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        mll.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        # --- DEBUG timing: per-step loss + wall-clock. Comment out when done. ---
        import time as _time
        _dbg = {"step": 0, "t0": _time.perf_counter(), "t_prev": _time.perf_counter()}

        def gp_closure():
            self.optimizer.zero_grad()
            if train_embeddings is None:
                output = self(self.train_x)
            else:
                output = self._embedding_distribution(train_embeddings)
            mll_loss = -mll(output, self.train_targets.squeeze())
            mll_loss.backward()
            grads = [p.grad for p in self.parameters() if p.requires_grad]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _now = _time.perf_counter()
            _dbg["step"] += 1
            print(
                f"[fit] step {_dbg['step']:3d}  loss={mll_loss.item():.6f}  "
                f"noise={self.likelihood.noise.detach().mean().item():.6f}  "
                f"dt={_now - _dbg['t_prev']:.3f}s  total={_now - _dbg['t0']:.2f}s",
                flush=True,
            )
            _dbg["t_prev"] = _now
            if wandb.run is not None and not wandb.run.disabled:
                base = getattr(self.covar_module, "base_kernel", self.covar_module)
                log = {
                    "kernel/lengthscale_mean": base.lengthscale.detach().mean().item(),
                    "fit_step": _dbg["step"],
                    "lr/gp_lr": self.optimizer.param_groups[-1]["lr"],
                }
                if self.finetuning_mode == "joint":
                    log["lr/llm_lr"] = self.optimizer.param_groups[0]["lr"]
                if hasattr(self.covar_module, "outputscale"):
                    log["kernel/outputscale"] = self.covar_module.outputscale.detach().mean().item()
                wandb.log(log)
            return mll_loss, grads

        param_groups = [
            {"params": self.covar_module.parameters()},
            {"params": self.mean_module.parameters()},
            {"params": self.likelihood.parameters()},
        ]
        if self.finetuning_mode == "joint":
            param_groups.insert(
                0,
                {
                    "params": (
                        p for p in self.finetuning_model.parameters() if p.requires_grad
                    ),
                    "lr": self.ft_lr,
                    "weight_decay": self.wd_llm,
                },
            )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.gp_lr,
            weight_decay=self.wd,
        )
        
        scheduler = StepLR(self.optimizer, step_size=1, gamma=0.95)
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        # Recount now that any lazily-created pooling weights exist.
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Baseline embedding spread before any training step (fit_step=0).
        # Moved out of the fit loop; embedding spread is now logged once after the
        # fit completes (per epoch) — see end of fit().
        # with torch.no_grad():
        #     wandb.log({
        #         "embed/median_pairwise_dist": torch.pdist(self._kernel_input()).median().item(),
        #         "fit_step": 0,
        #     })

        # total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        # print(f"Total number of parameters: {total_params}")
        
        
        fit_gpytorch_mll(
            mll,
            closure=gp_closure,
            optimizer=fit_gpytorch_mll_torch,
            optimizer_kwargs={
                "optimizer": self.optimizer,
                "scheduler": scheduler,
                "step_limit": self.max_fit_iter,
            },
        )
        print(
            f"[fit] DONE  {_dbg['step']} steps in {_time.perf_counter() - _dbg['t0']:.2f}s "
            f"({(_time.perf_counter() - _dbg['t0']) / max(_dbg['step'], 1):.3f}s/step)  "
            f"trainable_params={total_params}",
            flush=True,
        )
        self.gp_fit_steps = _dbg["step"]

        if self.train_mll_additionally:
            for param in self.finetuning_model.parameters():
                param.requires_grad = False
            fit_gpytorch_mll(mll)

        # Embedding spread after the fit completes — one value per epoch (BO
        # iteration), replacing the per-fit-step logging in gp_closure.
        if wandb.run is not None and not wandb.run.disabled:
            with torch.no_grad():
                wandb.log({
                    "embed/median_pairwise_dist": torch.pdist(self._kernel_input()).median().item(),
                })
                # Learned pooling: line plot of the per-position weight (softmax of
                # pool_logits) after training, to see which residues are weighted.
                pool_logits = getattr(self.finetuning_model, "pool_logits", None)
                if pool_logits is not None:
                    alpha = torch.softmax(pool_logits.detach().float(), dim=0).cpu().tolist()
                    table = wandb.Table(
                        data=[[i, w] for i, w in enumerate(alpha)],
                        columns=["position", "weight"],
                    )
                    wandb.log({"pool/position_weights": wandb.plot.line(
                        table, "position", "weight",
                        title="Learned pooling weight by position")})

    def predict(
        self, x, observation_noise=True, return_var=True, return_posterior=False
    ):
        torch.cuda.empty_cache()
        for param in self.finetuning_model.parameters():
            param.requires_grad = False

        self.eval()
        self.finetuning_model.eval()
        self.likelihood.eval()

        with torch.no_grad():
            posterior = self.posterior(x, observation_noise=observation_noise)

        return (
            posterior
            if return_posterior
            else (posterior.mean, posterior.variance) if return_var else posterior.mean
        )

    def embed_eval(self, x):
        """Eval-mode projected embeddings, scaled like the kernel input."""
        emb = self.finetuning_model(x)
        if self.scale_embeddings:
            emb = self.scale_to_bounds(emb)
        return emb


