"""Pre-LN byte language model. A custom expert factory is useful for CPU tests."""
import torch
from torch import nn


def dense_ffn(dim, hidden):
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))


class Block(nn.Module):
    def __init__(self, dim, heads, ffn, sparse):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = ffn
        self.sparse = sparse

    def forward(self, x, mask):
        z = self.norm1(x)
        x = x + self.attn(z, z, z, attn_mask=mask, need_weights=False)[0]
        z = self.norm2(x)
        if self.sparse:
            out, aux, counts = self.ffn(z)
        else:
            out = self.ffn(z)
            aux = x.new_zeros(())
            counts = x.new_zeros(4, dtype=torch.long)
        return x + out, aux, counts


class MiniLM(nn.Module):
    def __init__(self, top_k=0, *, dim=128, hidden=512, heads=4, layers=4,
                 max_len=128, moe_factory=None):
        super().__init__()
        if top_k not in (0, 1, 2):
            raise ValueError("top_k must be 0 (Dense), 1 or 2")
        if top_k and moe_factory is None:
            from moe import MoE
            moe_factory = MoE
        self.token = nn.Embedding(257, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            ffn = (moe_factory(dim=dim, hidden=hidden, num_experts=4, top_k=top_k)
                   if top_k else dense_ffn(dim, hidden))
            self.blocks.append(Block(dim, heads, ffn, bool(top_k)))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 257))
        self.register_buffer("mask", torch.ones(max_len, max_len, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, ids):
        length = ids.size(1)
        if not 1 <= length <= self.mask.size(0):
            raise ValueError("Sequence length outside configured range")
        x = self.token(ids) + self.pos.weight[:length]
        losses, counts = [], []
        for block in self.blocks:
            x, loss, count = block(x, self.mask[:length, :length])
            losses.append(loss)
            counts.append(count)
        return self.head(x), torch.stack(losses).mean(), torch.stack(counts)
