"""
optimizer.py — OrthogonalOptimizer

Implements streaming orthogonal gradient projection via Oja's online PCA rule.
Gradients are projected into the complement of the current activation subspace,
preventing updates from overwriting previously learned representations.

Reference:
  "You Don't Need Exact Null Spaces: Streaming Orthogonal Projection for Lifelong RLVR"
"""

import torch
import torch.nn as nn


class OrthogonalOptimizer(torch.optim.Optimizer):
    """
    SGD-based optimizer that projects each gradient into the orthogonal complement
    of a streaming low-rank approximation of the activation subspace.

    The subspace basis V_t ∈ R^{hidden_dim × rank} is maintained online using
    Oja's rule and re-orthonormalized via QR decomposition at each step.

    Args:
        params:     Iterable of parameters to optimize (typically LoRA params only).
        lr:         Learning rate for the parameter update (default: 1e-4).
        rank:       Rank of the subspace approximation (default: 16).
        hidden_dim: Hidden dimension of the model (default: 1536 for Qwen2.5-1.5B).
        oja_lr:     Learning rate for Oja's subspace update rule (default: 1e-3).

    Example::
        >>> trainable = [p for p in model.parameters() if p.requires_grad]
        >>> optimizer = OrthogonalOptimizer(trainable, lr=2e-5, rank=16, hidden_dim=1536)
        >>> optimizer.update_subspace(hidden_states)
        >>> loss.backward()
        >>> optimizer.step()
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        rank: int = 16,
        hidden_dim: int = 1536,
        oja_lr: float = 1e-3,
    ):
        defaults = dict(lr=lr, rank=rank, hidden_dim=hidden_dim, oja_lr=oja_lr)
        super().__init__(params, defaults)

        # Initialise subspace basis with a random orthonormal matrix
        self.V_t = torch.randn(hidden_dim, rank, device="cuda", dtype=torch.float32)
        self.V_t, _ = torch.linalg.qr(self.V_t)

    # ------------------------------------------------------------------
    # Subspace update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_subspace(self, hidden_states: torch.Tensor) -> None:
        """
        Update the subspace basis V_t using one step of Oja's online PCA rule.

        The update rule is:
            V_{t+1} = V_t + oja_lr * (H^T H V_t − V_t V_t^T H^T H V_t)

        followed by QR re-orthonormalization to keep V_t orthonormal.

        Args:
            hidden_states: Tensor of shape (batch, seq_len, hidden_dim) or
                           (tokens, hidden_dim). Will be reshaped automatically.
        """
        oja_lr = self.defaults["oja_lr"]
        hidden_dim = self.defaults["hidden_dim"]

        H = hidden_states.view(-1, hidden_dim).to(torch.float32)

        # Oja's rule: approximate top-r eigenvectors of H^T H
        HV = torch.matmul(H, self.V_t)               # (tokens, rank)
        HtHV = torch.matmul(H.t(), HV)               # (hidden_dim, rank)
        VVtHtHV = torch.matmul(
            self.V_t,
            torch.matmul(self.V_t.t(), HtHV)
        )                                             # (hidden_dim, rank)

        self.V_t = self.V_t + oja_lr * (HtHV - VVtHtHV)
        self.V_t, _ = torch.linalg.qr(self.V_t)      # Re-orthonormalize

    # ------------------------------------------------------------------
    # Gradient projection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _project_gradient(self, grad: torch.Tensor) -> torch.Tensor:
        """
        Project gradient g into the complement of the current subspace V_t:
            g_ortho = g - V_t (V_t^T g)

        Handles both (hidden_dim, r) and (r, hidden_dim) shaped LoRA weight tensors.

        Args:
            grad: Raw gradient tensor.

        Returns:
            Projected gradient tensor with the same shape and dtype as input.
        """
        hidden_dim = self.defaults["hidden_dim"]
        orig_shape = grad.shape
        orig_dtype = grad.dtype

        if len(orig_shape) != 2:
            return grad  # Skip 1-D bias / scale tensors

        if orig_shape[0] == hidden_dim:
            # Shape: (hidden_dim, r) — project rows
            g_mat = grad.to(torch.float32)
            proj = torch.matmul(self.V_t, torch.matmul(self.V_t.t(), g_mat))
            return (g_mat - proj).to(orig_dtype)

        elif orig_shape[1] == hidden_dim:
            # Shape: (r, hidden_dim) — transpose, project, transpose back
            g_mat = grad.t().to(torch.float32)
            proj = torch.matmul(self.V_t, torch.matmul(self.V_t.t(), g_mat))
            return (g_mat - proj).t().to(orig_dtype)

        return grad  # Shape does not match hidden_dim; skip projection

    # ------------------------------------------------------------------
    # Optimizer step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step with orthogonal gradient projection.

        Each parameter's gradient is first projected orthogonally to the current
        activation subspace, then a standard SGD update is applied.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                projected_grad = self._project_gradient(p.grad.data)
                p.data.sub_(projected_grad, alpha=group["lr"])

        return loss
