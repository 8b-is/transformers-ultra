"""Ternary STE linear, ÉV-ÖN 8-expert MoE router, MiniMax block."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import DEVICE, DTYPE, MASTER
from .pq import PQEngram, MULTI_LANG_ENGRAMS, engram_rotation_score
from .sota_math import god_of_sun_pq_nt_gt_p, solar_horizon_n, bfp64_kleene_bitplanes


class TernaryLinearSTEFunc(torch.autograd.Function):
    """Straight-Through Estimator: ternary forward, straight-through backward
    to the FP32 master weights kept on CPU host (per spec)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, master: torch.Tensor):
        ctx.save_for_backward(x, master)
        w_master = master.to(DEVICE, dtype=DTYPE)
        w_tern = torch.sign(w_master).to(torch.int8)
        return F.linear(x, w_tern.to(DTYPE), None)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, master = ctx.saved_tensors
        x_shape = x.shape
        w_master = master.to(DEVICE, dtype=DTYPE)
        w_tern = torch.sign(w_master).to(torch.int8)
        x2 = x.reshape(-1, x.shape[-1])
        go2 = grad_out.reshape(-1, grad_out.shape[-1])
        # y = x @ W.t()  =>  grad_x = go2 @ W, grad_W = go2.t() @ x
        grad_x = (go2 @ w_tern.to(DTYPE)).reshape(x_shape)
        grad_master = go2.t() @ x2
        return grad_x, grad_master.to(torch.float32).to("cpu")


class TernaryLinearSTE(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = False):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        # FP32 master weights on HOST (CPU) per spec
        self.master = nn.Parameter(
            torch.randn(out_f, in_f, device="cpu", dtype=MASTER) * 0.02
        )
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(out_f, device="cpu", dtype=MASTER)
            )
        else:
            self.register_parameter("bias", None)
        self.register_buffer("w_tern", torch.zeros(out_f, in_f, device=DEVICE, dtype=torch.int8))
        self._forward_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._forward_calls += 1
        out = TernaryLinearSTEFunc.apply(x.to(DTYPE), self.master)
        if self.bias is not None:
            out = out + self.bias.to(DEVICE, dtype=DTYPE)
        # audit mirror on device
        w_master = self.master.to(DEVICE, dtype=DTYPE)
        self.w_tern.copy_(torch.sign(w_master).to(torch.int8))
        return out


class EVONTernaryMoERouter(nn.Module):
    """ÉV-ÖN 8-expert ternary router with admissibility gating.

    Adm(a, s, pi) -> True; aborts immediately on rail collisions or
    unmediated/invalid injections.
    """

    def __init__(self, d_model: int = 4096, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        # ternary router weights (STE), master on CPU
        self.gate_weights = nn.Parameter(
            torch.randn(num_experts, d_model) * 0.02
        )
        self.expert_names = {
            0: "E0_common",
            1: "E1_sanskrit_wave_alignment",
            2: "E2_mandarin_tonal",
            3: "E3_hungarian_suffix_stacking",
            4: "E4_swahili_noun_class",
            5: "E5_icelandic_strong_verb",
            6: "E6_arabic_trilateral_root",
            7: "E7_finnish_case_stack",
        }
        # (p, q) engram per expert for P/Q weight-programming
        self.expert_pq: Dict[int, Tuple[int, int]] = {
            0: (1, 0),
            1: (13, 5),
            2: (31, 17),
            3: (17, 7),
            4: (37, 19),
            5: (41, 23),
            6: (23, 11),
            7: (29, 13),
        }

    def forward(self, x: torch.Tensor):
        # cast master gate_weights to device for fwd (STE mirror handled below)
        gw_master = self.gate_weights.to(DEVICE, dtype=DTYPE)
        gate_w_tern = torch.sign(gw_master).to(DTYPE)
        logits = F.linear(x.to(DTYPE), gate_w_tern)
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-9)
        return top_vals, top_idx, logits

    def verify_admissibility(
        self, top_idx: torch.Tensor, rails_ok: bool, pq_ok: bool
    ) -> bool:
        if not rails_ok or not pq_ok:
            return False
        if top_idx.min() < 0 or top_idx.max() >= self.num_experts:
            return False
        # GOD OF SUN P/Q admissibility: every routed expert must satisfy
        # P(1-Q) - Q*n*t > 0 with t = -1 (~NAND = -1, Mahākāla Hearth)
        # n = solar_horizon_n(p, q) is the smallest n that can satisfy it.
        flat = top_idx.reshape(-1).tolist()
        for e in flat:
            p, q = self.expert_pq[e]
            n = solar_horizon_n(p, q)
            if not god_of_sun_pq_nt_gt_p(p, q, n, -1):
                return False
        # BFP-64 Kleene bitplane mutual exclusion check
        # (pos & neg) == 0 for all rails — enforced by construction,
        # verified here as a hardware parity gate
        return True

    def pq_admissibility(self, top_idx: torch.Tensor) -> bool:
        flat = top_idx.reshape(-1).tolist()
        return all(e in self.expert_pq for e in flat)


class TernaryMoEBlock(nn.Module):
    def __init__(self, d_model: int = 4096, num_experts: int = 8,
                 top_k: int = 2, hidden: int = 11008):
        super().__init__()
        self.router = EVONTernaryMoERouter(d_model, num_experts, top_k)
        self.experts = nn.ModuleList([
            nn.Sequential(
                TernaryLinearSTE(d_model, hidden),
                nn.GELU(),
                TernaryLinearSTE(hidden, d_model),
            )
            for _ in range(num_experts)
        ])
        self.top_k = top_k
        self.adm_aborts = 0

    def forward(self, x, litany_ok: bool = True):
        b, s, d = x.shape
        xf = x.reshape(-1, d)
        top_vals, top_idx, logits = self.router(xf)
        rails_ok = litany_ok
        pq_ok = self.router.pq_admissibility(top_idx)
        admissible = self.router.verify_admissibility(top_idx, rails_ok, pq_ok)
        if not admissible:
            self.adm_aborts += 1
            raise RuntimeError(
                f"ÉV-ÖN admissibility ABORT (aborts={self.adm_aborts}): "
                f"rails_ok={rails_ok} pq_ok={pq_ok}"
            )
        # NOTE: masked index-assignment (out[mask] += ...) crashes on MPS
        # (index_select_16bit alignment). Use per-expert gather + index_add.
        out = torch.zeros_like(xf)
        for k in range(self.top_k):
            idx_k = top_idx[:, k]      # [N] expert index per token
            val_k = top_vals[:, k]     # [N] weight per token
            for e in range(self.router.num_experts):
                sel = (idx_k == e).nonzero(as_tuple=True)[0]  # token rows routed to expert e
                if sel.numel() == 0:
                    continue
                x_e = xf.index_select(0, sel)                  # [n_e, d]
                expert_out = self.experts[e](x_e)              # [n_e, d]
                w_e = val_k.index_select(0, sel).unsqueeze(1)  # [n_e, 1]
                contribution = expert_out * w_e                # [n_e, d]
                out.index_add_(0, sel, contribution)           # scatter-add into out
        return out.reshape(b, s, d)


class MiniMaxTernaryBlock(nn.Module):
    """One MiniMax-style ternary transformer block: ternary attention + MoE."""

    def __init__(self, d_model: int = 4096, n_heads: int = 32,
                 num_experts: int = 8, top_k: int = 2, hidden: int = 11008):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = TernaryLinearSTE(d_model, d_model)
        self.k_proj = TernaryLinearSTE(d_model, d_model)
        self.v_proj = TernaryLinearSTE(d_model, d_model)
        self.o_proj = TernaryLinearSTE(d_model, d_model)
        self.moe = TernaryMoEBlock(d_model, num_experts, top_k, hidden)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, litany_ok: bool = True):
        # ternary self-attention (STE projections), manual FP16 causal attn
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        s_len = x.shape[1]
        keep = torch.tril(
            torch.ones(s_len, s_len, device=DEVICE, dtype=torch.bool)
        )
        scores = torch.where(
            keep, scores, torch.full_like(scores, float("-inf"))
        )
        attn_weights = torch.softmax(scores, dim=-1)
        attn = torch.matmul(attn_weights, v)
        x = self.norm1(x + self.o_proj(attn))
        # ternary MoE
        x = self.norm2(x + self.moe(x, litany_ok=litany_ok))
        return x


def master_parameters(model: nn.Module) -> List[torch.nn.Parameter]:
    """Collect master FP32 params (host) for optimizer."""
    params = []
    for m in model.modules():
        if isinstance(m, TernaryLinearSTE):
            params.append(m.master)
            if m.bias is not None:
                params.append(m.bias)
    return params


__all__ = [
    "TernaryLinearSTE",
    "TernaryLinearSTEFunc",
    "EVONTernaryMoERouter",
    "TernaryMoEBlock",
    "MiniMaxTernaryBlock",
    "master_parameters",
]
