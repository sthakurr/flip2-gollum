"""MIT-licensed excerpts from petergroth/kermut, reproduce @ e6500221b5159a1896272bfc4a3c6e3896eb0027.
See LICENSE.kermut. Hydra factory replaced with direct kernel injection.
"""

import torch
import torch.nn as nn
import gpytorch
from gpytorch.kernels import Kernel

CDIST_COMPUTE_MODE = "donot_use_mm_for_euclid_dist"

def hellinger_distance(p: torch.tensor, q: torch.tensor) -> torch.Tensor:
    """Compute Hellinger distance between input distributions:

    HD(p, q) = sqrt(0.5 * sum((sqrt(p) - sqrt(q))^2))

    Args:
        x1 (torch.Tensor): Shape (n, 20)
        x2 (torch.Tensor): Shape (n, 20)

    Returns:
        torch.Tensor: Shape (n, n)
    """
    batch_size = p.shape[0]
    # Compute only the lower triangular elements if p == q
    if torch.allclose(p, q):
        tril_i, tril_j = torch.tril_indices(batch_size, batch_size, offset=-1)
        hellinger_tril = torch.sqrt(
            0.5 * torch.sum((torch.sqrt(p[tril_i]) - torch.sqrt(q[tril_j])) ** 2, dim=1)
        )
        hellinger_matrix = torch.zeros((batch_size, batch_size))
        hellinger_matrix[tril_i, tril_j] = hellinger_tril
        hellinger_matrix[tril_j, tril_i] = hellinger_tril
    else:
        mesh_i, mesh_j = torch.meshgrid(
            torch.arange(batch_size), torch.arange(batch_size), indexing="ij"
        )
        mesh_i, mesh_j = mesh_i.flatten(), mesh_j.flatten()
        hellinger = torch.sqrt(
            0.5 * torch.sum((torch.sqrt(p[mesh_i]) - torch.sqrt(q[mesh_j])) ** 2, dim=1)
        )
        hellinger_matrix = hellinger.reshape(batch_size, batch_size)
    return hellinger_matrix.float()

class Kermut(Kernel):
    """Main kernel"""

    def __init__(
        self,
        conditional_probs: torch.Tensor,
        wt_sequence: torch.LongTensor,
        coords: torch.Tensor,
        h_scale: float = 1.0,
        h_lengthscale: float = 1.0,
        d_lengthscale: float = 1.0,
        p_lengthscale: float = 1.0,
        **kwargs,
    ):
        super(Kermut, self).__init__()
        # Register fixed parameters
        self.seq_len = wt_sequence.size(0) // 20
        wt_sequence = wt_sequence.view(self.seq_len, 20)
        self.register_buffer("wt_toks", torch.nonzero(wt_sequence)[:, 1])
        self.register_buffer("conditional_probs", conditional_probs.float())
        self.register_buffer(
            "hellinger", hellinger_distance(conditional_probs, conditional_probs)
        )
        self.register_buffer("coords", coords.float())

        if h_scale is not None:
            self.register_parameter(
                "_h_scale", torch.nn.Parameter(torch.tensor(h_scale))
            )
        else:
            self.register_buffer("_h_scale", None)

        self.register_parameter(
            "_h_lengthscale",
            torch.nn.Parameter(torch.tensor(h_lengthscale)),
        )
        self.register_parameter(
            "_d_lengthscale",
            torch.nn.Parameter(torch.tensor(d_lengthscale)),
        )
        self.register_parameter(
            "_p_lengthscale",
            torch.nn.Parameter(torch.tensor(p_lengthscale)),
        )
        self.transform_fn = nn.Softplus()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, **kwargs):
        # Reshape inputs
        x1 = x1.view(-1, self.seq_len, 20)
        x2 = x2.view(-1, self.seq_len, 20)
        # 1H to tokens
        x1_toks = torch.nonzero(x1)[:, 2].view(x1.size(0), -1)
        x2_toks = torch.nonzero(x2)[:, 2].view(x2.size(0), -1)
        # Indices where x1 and x2 differ to the WT. First column is batch, second is position, third is AA.
        x1_idx = torch.argwhere(x1_toks != self.wt_toks)
        x2_idx = torch.argwhere(x2_toks != self.wt_toks)

        # Distance kernel
        x1_coords = self.coords[x1_idx[:, 1]]
        x2_coords = self.coords[x2_idx[:, 1]]
        distances = torch.cdist(
            x1_coords, x2_coords, p=2.0, compute_mode=CDIST_COMPUTE_MODE
        )
        k_dist = torch.exp(-self.d_lengthscale * distances)

        # Extract and transform Hellinger distances
        hn = self.hellinger[x1_idx[:, 1].unsqueeze(1), x2_idx[:, 1].unsqueeze(0)]
        k_hn = torch.exp(-self.h_lengthscale * hn)

        # Extract and transform probabilities
        p_x1 = self.conditional_probs[x1_idx[:, 1], x1_toks[x1_idx[:, 0], x1_idx[:, 1]]]
        p_x2 = self.conditional_probs[x2_idx[:, 1], x2_toks[x2_idx[:, 0], x2_idx[:, 1]]]
        p_x1 = torch.log(p_x1)
        p_x2 = torch.log(p_x2)
        p_diff = torch.abs(p_x1.unsqueeze(1) - p_x2.unsqueeze(0))
        k_p = torch.exp(-self.p_lengthscale * p_diff)

        # Multiply kernels
        k_mult = k_hn * k_dist * k_p

        # Sum over all mutations
        one_hot_x1 = torch.zeros(
            x1_idx[:, 0].size(0), x1.size(0)
        ).to(x1.device)
        one_hot_x2 = torch.zeros(
            x2_idx[:, 0].size(0), x2.size(0)
        ).to(x1.device)
        one_hot_x1.scatter_(1, x1_idx[:, 0].unsqueeze(1), 1)
        one_hot_x2.scatter_(1, x2_idx[:, 0].unsqueeze(1), 1)
        k_sum = torch.transpose(
            torch.transpose(k_mult @ one_hot_x2, 0, 1) @ one_hot_x1, 0, 1
        )

        # Scaling
        if self._h_scale is not None:
            k_sum = self.h_scale * k_sum

        return k_sum

    def get_params(self) -> dict:
        return {
            "h_scale": self.h_scale.item(),
            "h_lengthscale": self.h_lengthscale.item(),
            "d_lengthscale": self.d_lengthscale.item(),
            "p_lengthscale": self.p_lengthscale.item(),
        }

    @property
    def h_scale(self):
        return self.transform_fn(self._h_scale)

    @property
    def h_lengthscale(self):
        return self.transform_fn(self._h_lengthscale)

    @property
    def d_lengthscale(self):
        return self.transform_fn(self._d_lengthscale)

    @property
    def p_lengthscale(self):
        return self.transform_fn(self._p_lengthscale)

class ExactGPKermut(gpytorch.models.ExactGP):
    """
    GP class to support mutation kernel (with Gaussian likelihood)

    k(x, x') = k_m(x, x')

    If specified, will add RBF-kernel (global kernel) and weigh by alpha:

    k(x, x') = pi * k_m() + (1 - pi) * k_rbf()

    where 0 <= pi <= 1.

    If specified, will use (precomputed) zero-shot estimates as mean function:
    mean(x) = intercept + scale * zero_shot_score(x)

    Main Kermut formulation uses RBF-kernel on mean-pooled ESM-2 embeddings and zero-shot ESM-2 scores. This is specified
    in the config files (configs/gp).

    Note: GPyTorch requires kernels to operate on a single tensor x, which for kermut is flattened one-hot encoded
    sequences. If using zero-shot estimates for mean function, the zero-shot score is concatenated at the end.
    If furthermore using pre-computed embeddings, these are concatenated at the end as well.

    Example:
    - Kermut kernel only: x is [B, seq_len*20]
    - Kermut kernel + zero-shot estimates: x is [B, seq_len*20 + 1]
    - Kermut kernel + zero-shot estimates + embeddings: x is [B, seq_len*20 + 1 + 1280] (in the case of ESM-2 embeddings)
    - Kermut kernel + embeddings: x is [B, seq_len*20 + 1280] (in the case of ESM-2 embeddings)

    """

    def __init__(
        self,
        train_x,
        train_y,
        likelihood,
        km_cfg: Kernel,
        use_zero_shot: bool = True,
        embedding_dim: int = 1280,
        **kermut_params,
    ):
        super(ExactGPKermut, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()

        # If true, will use zero-shot estimates as mean function
        self.use_zero_shot = use_zero_shot
        if use_zero_shot:
            self.register_parameter(
                "zero_shot_scale", torch.nn.Parameter(torch.tensor(1.0))
            )

        self.k_1 = km_cfg

        self.use_global_kernel = kermut_params["use_global_kernel"]
        if self.use_global_kernel:
            self.register_parameter("alpha", torch.nn.Parameter(torch.tensor(0.5)))
            self.k_2 = gpytorch.kernels.RBFKernel()
            self.embedding_dim = embedding_dim

    def forward(self, x):
        # Unpack input tensor
        if self.use_global_kernel:
            x_embed = x[:, -self.embedding_dim :]
            x = x[:, : -self.embedding_dim]

        if self.use_zero_shot:
            zero_shot = x[:, -1]
            x_oh = x[:, :-1]
            mean_x = self.mean_module(x_oh) + self.zero_shot_scale * zero_shot
        else:
            x_oh = x
            mean_x = self.mean_module(x_oh)

        # Kermut kernel
        covar_x = self.k_1(x_oh)

        if self.use_global_kernel:
            covar_2 = self.k_2(x_embed)

            # Weighted sum of kernels
            covar_x = (
                torch.sigmoid(self.alpha) * covar_x
                + (1 - torch.sigmoid(self.alpha)) * covar_2
            )

        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class ExactGPModelRBF(gpytorch.models.ExactGP):
    """Exact GP model with (scaled) RBF kernel"""

    def __init__(
        self, train_x, train_y, likelihood, use_zero_shot: bool = False, **kwargs
    ):
        super(ExactGPModelRBF, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

        # If true, will use zero-shot estimates as mean function
        self.use_zero_shot = use_zero_shot
        if use_zero_shot:
            self.register_parameter(
                "zero_shot_scale", torch.nn.Parameter(torch.tensor(1.0))
            )

    def forward(self, x):
        if self.use_zero_shot:
            # Last column is now zero-shot score
            zero_shot = x[:, -1]
            x = x[:, :-1]
            mean_x = self.mean_module(x) + self.zero_shot_scale * zero_shot
        else:
            mean_x = self.mean_module(x)

        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
