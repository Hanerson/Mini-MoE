"""Top-K sparse mixture-of-experts FFN with Switch-style load balancing.

Role B component. ``MiniLM(top_k=1 or 2)`` builds one ``MoE`` per Transformer
block and calls it as ``out, aux, counts = moe(z)`` where ``z`` is the tensor
after the block's second LayerNorm.
"""
import torch
from torch import nn

from model import dense_ffn


class MoE(nn.Module):
    """Four (or ``num_experts``) expert FFNs behind a linear router.

    forward(x) accepts ``[B, S, dim]`` and returns:
      out      -- ``[B, S, dim]``, selected experts' outputs weighted by their
                  raw softmax probabilities (never renormalised over the top-K)
      aux_loss -- scalar tensor ``L_bal = E * sum_i f_i * P_i`` before the
                  coefficient alpha; ``f_i`` is detached, ``P_i`` keeps gradient
      counts   -- long tensor ``[E]`` on x's device: times each expert was
                  selected in this forward pass, summing to ``B * S * top_k``
    """

    def __init__(self, dim, hidden, num_experts, top_k):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        if top_k not in (1, 2):  # top_k > 2 is not part of the project design
            raise ValueError("top_k must be 1 or 2")
        if top_k > num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(dense_ffn(dim, hidden) for _ in range(num_experts))

    def forward(self, x):
        if x.size(-1) != self.dim:
            raise ValueError(f"expected last dimension {self.dim}, got {x.size(-1)}")
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        tokens = flat.size(0)

        probs = self.router(flat).softmax(dim=-1)          # [T, E], all experts
        top_probs, top_idx = probs.topk(self.top_k, dim=-1)  # [T, K], raw softmax weights

        # Group tokens by expert: topk indices are distinct within a token, so
        # each token appears at most once in any expert's group.
        out = flat.new_zeros(flat.shape)
        for expert, layer in enumerate(self.experts):
            rows, slots = torch.nonzero(top_idx == expert, as_tuple=True)
            if rows.numel() == 0:  # an unused expert contributes nothing
                continue
            weight = top_probs[rows, slots].unsqueeze(-1)
            out = out.index_add(0, rows, layer(flat[rows]) * weight)

        counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_experts)
        # f_i: share of the T*K assignments, discrete so it carries no gradient.
        f = counts.to(probs.dtype) / (tokens * self.top_k)
        # P_i: mean softmax probability of expert i over all T tokens.
        p_mean = probs.mean(dim=0)
        aux = self.num_experts * (f.detach() * p_mean).sum()
        return out.reshape(shape), aux, counts
