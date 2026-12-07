"""Variational Neural Annealing (VNA / Binary VCA) in PyTorch (Hibat-Allah et al., 2021)."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .data_loader import CorridorSegment, EconomicCostConfig, score_route
from .qubo_compiler import build_routing_qubo, decode_ordered_edges


if HAS_TORCH:
    class AutoregressiveBinaryRNN(nn.Module):
        def __init__(self, n_vars: int, hidden_dim: int = 48) -> None:
            super().__init__()
            self.n_vars = n_vars
            self.hidden_dim = hidden_dim
            self.cell = nn.GRUCell(input_size=n_vars + 2, hidden_size=hidden_dim)
            self.head = nn.Linear(hidden_dim, 1)

        def sample_and_logprob(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
            h = torch.zeros(batch_size, self.hidden_dim, device=device)
            prev_bit = torch.zeros(batch_size, 2, device=device)
            samples = []
            log_probs = torch.zeros(batch_size, device=device)

            for site in range(self.n_vars):
                pos_enc = torch.zeros(batch_size, self.n_vars, device=device)
                pos_enc[:, site] = 1.0
                inp = torch.cat([prev_bit, pos_enc], dim=-1)
                h = self.cell(inp, h)
                logit = self.head(h).squeeze(-1)
                prob = torch.sigmoid(logit).clamp(1e-6, 1.0 - 1e-6)
                bit = torch.bernoulli(prob)
                lp = bit * torch.log(prob) + (1.0 - bit) * torch.log(1.0 - prob)
                log_probs = log_probs + lp
                samples.append(bit)
                prev_bit = torch.stack([1.0 - bit, bit], dim=-1)

            return torch.stack(samples, dim=-1), log_probs


def solve_qubo_vna(
    Q: np.ndarray,
    offset: float = 0.0,
    n_warmup: int = 80,
    n_anneal_steps: int = 120,
    n_train_per_step: int = 4,
    batch_size: int = 128,
    t_init: float = 80.0,
    t_final: float = 0.05,
    hidden_dim: int = 48,
    lr: float = 3e-3,
    seed: int = 42,
) -> Tuple[np.ndarray, float, List[float]]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for VNA. Install with: pip install torch")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_vars = Q.shape[0]
    Q_t = torch.tensor(Q, dtype=torch.float32, device=device)
    model = AutoregressiveBinaryRNN(n_vars=n_vars, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_energy = float("inf")
    best_sample = np.zeros(n_vars, dtype=int)
    best_trace: List[float] = []

    def qubo_energy_batch(z: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bi,ij,bj->b", z, Q_t, z) + float(offset)

    def step_update(temp: float) -> None:
        nonlocal best_energy, best_sample
        opt.zero_grad()
        z, log_p = model.sample_and_logprob(batch_size, device)
        with torch.no_grad():
            e_vals = qubo_energy_batch(z)
            f_local = e_vals + temp * log_p
            adv = f_local - f_local.mean()
            min_idx = int(torch.argmin(e_vals).item())
            min_e = float(e_vals[min_idx].item())
            if min_e < best_energy:
                best_energy = min_e
                best_sample = z[min_idx].detach().cpu().numpy().astype(int)

        loss = (adv * log_p).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    for _ in range(n_warmup):
        step_update(t_init)

    for temp in np.linspace(t_init, t_final, n_anneal_steps):
        for _ in range(n_train_per_step):
            step_update(float(temp))
        best_trace.append(best_energy)

    return best_sample, best_energy, best_trace


def solve_single_vehicle_vna(
    road_segments: List[CorridorSegment],
    origin: str,
    destination: str,
    cfg: EconomicCostConfig,
    n_anneal_steps: int = 120,
    seed: int = 42,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    Q, offset, A, b = build_routing_qubo(road_segments, origin, destination, cfg)
    x_opt, energy, _ = solve_qubo_vna(Q, offset, n_anneal_steps=n_anneal_steps, seed=seed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ordered = decode_ordered_edges(road_segments, x_opt, origin, destination)
    rep = score_route("5. Variational Neural Annealing (VNA)", road_segments, ordered, cfg, dt_ms)
    rep["qubo_energy_ghs"] = round(energy, 4)
    rep["flow_residual_l2"] = round(float(np.linalg.norm(A @ x_opt - b)), 6)
    return rep
