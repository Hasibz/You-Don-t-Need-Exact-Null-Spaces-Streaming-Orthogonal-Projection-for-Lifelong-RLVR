"""
tests/test_optimizer.py — Unit tests for OrthogonalOptimizer.

Run with:
    pytest tests/test_optimizer.py -v

These tests use CPU tensors (no GPU required) to verify:
  1. Subspace orthonormality after update_subspace
  2. Gradient projection correctness
  3. Parameter update direction
  4. Handling of 1-D tensors (bias params, no projection)
"""

import math
import pytest
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ogrpo.optimizer import OrthogonalOptimizer


HIDDEN_DIM = 64
RANK = 4


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_optimizer(params=None, hidden_dim=HIDDEN_DIM, rank=RANK, lr=1e-3, oja_lr=1e-2):
    """Return an OrthogonalOptimizer whose subspace lives on CPU."""
    if params is None:
        w = nn.Parameter(torch.randn(hidden_dim, rank))
        params = [w]

    opt = OrthogonalOptimizer.__new__(OrthogonalOptimizer)
    defaults = dict(lr=lr, rank=rank, hidden_dim=hidden_dim, oja_lr=oja_lr)
    torch.optim.Optimizer.__init__(opt, params, defaults)

    # Override GPU init to use CPU for tests
    opt.V_t = torch.randn(hidden_dim, rank, dtype=torch.float32)
    opt.V_t, _ = torch.linalg.qr(opt.V_t)
    return opt, params


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSubspaceOrthonormality:
    """V_t should remain orthonormal after update_subspace."""

    def test_columns_orthonormal_after_init(self):
        opt, _ = make_optimizer()
        VtV = opt.V_t.t() @ opt.V_t
        assert torch.allclose(VtV, torch.eye(RANK), atol=1e-5)

    def test_columns_orthonormal_after_update(self):
        opt, _ = make_optimizer()
        hidden_states = torch.randn(8, HIDDEN_DIM)  # (tokens, hidden_dim)
        opt.update_subspace(hidden_states)
        VtV = opt.V_t.t() @ opt.V_t
        assert torch.allclose(VtV, torch.eye(RANK), atol=1e-5)

    def test_repeated_updates_stay_orthonormal(self):
        opt, _ = make_optimizer()
        for _ in range(10):
            h = torch.randn(4, HIDDEN_DIM)
            opt.update_subspace(h)
        VtV = opt.V_t.t() @ opt.V_t
        assert torch.allclose(VtV, torch.eye(RANK), atol=1e-5)

    def test_3d_hidden_states_are_reshaped(self):
        opt, _ = make_optimizer()
        h = torch.randn(2, 5, HIDDEN_DIM)   # (batch, seq, hidden_dim)
        opt.update_subspace(h)              # should not raise
        VtV = opt.V_t.t() @ opt.V_t
        assert torch.allclose(VtV, torch.eye(RANK), atol=1e-5)


class TestGradientProjection:
    """_project_gradient should zero the component along V_t."""

    def test_projected_grad_orthogonal_to_subspace(self):
        opt, _ = make_optimizer()
        g = torch.randn(HIDDEN_DIM, RANK)  # (hidden_dim, r)
        g_ortho = opt._project_gradient(g)
        # V_t^T g_ortho should be (nearly) zero
        residual = opt.V_t.t() @ g_ortho
        assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-5)

    def test_projected_grad_transposed_shape(self):
        opt, _ = make_optimizer()
        g = torch.randn(RANK, HIDDEN_DIM)  # (r, hidden_dim)
        g_ortho = opt._project_gradient(g)
        # After projection and transpose, V_t^T g_ortho^T ≈ 0
        residual = opt.V_t.t() @ g_ortho.t()
        assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-5)

    def test_1d_gradient_unchanged(self):
        opt, _ = make_optimizer()
        g = torch.randn(HIDDEN_DIM)
        g_out = opt._project_gradient(g)
        assert torch.equal(g, g_out), "1-D gradients should pass through unchanged"

    def test_unrelated_shape_unchanged(self):
        opt, _ = make_optimizer()
        g = torch.randn(10, 20)  # Neither dim == HIDDEN_DIM
        g_out = opt._project_gradient(g)
        assert torch.equal(g, g_out)

    def test_projection_is_idempotent(self):
        """Projecting twice should give the same result as projecting once."""
        opt, _ = make_optimizer()
        g = torch.randn(HIDDEN_DIM, RANK)
        g1 = opt._project_gradient(g)
        g2 = opt._project_gradient(g1)
        assert torch.allclose(g1, g2, atol=1e-5)


class TestOptimizerStep:
    """Verify parameter updates are in the correct direction."""

    def test_step_decreases_param_in_gradient_direction(self):
        w = nn.Parameter(torch.ones(HIDDEN_DIM, RANK))
        opt, _ = make_optimizer(params=[w])

        # Set a constant gradient pointing in the +1 direction
        w.grad = torch.ones_like(w)
        param_before = w.data.clone()
        opt.step()
        # After step, parameters should have decreased
        assert (w.data < param_before).all()

    def test_step_with_no_grad_skips_param(self):
        w = nn.Parameter(torch.ones(HIDDEN_DIM, RANK))
        opt, _ = make_optimizer(params=[w])
        w.grad = None
        param_before = w.data.clone()
        opt.step()
        assert torch.equal(w.data, param_before)
