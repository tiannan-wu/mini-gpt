"""
W2 骨架：多头自注意力（含 causal mask）

规则：不许用 nn.MultiheadAttention / F.scaled_dot_product_attention。
      只准用 nn.Linear / torch.matmul / softmax。

目标：打印出的形状全部符合注释，且 mask 之后「未来位置」的注意力权重严格为 0。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import dropout, softmax


class SingleHeadAttention(nn.Module):
    """单头注意力。先把这个写对，再推广到多头。"""

    def __init__(self, n_embd: int, head_dim: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        self.query = nn.Linear(n_embd, head_dim, bias=False)
        self.key = nn.Linear(n_embd, head_dim, bias=False)
        self.value = nn.Linear(n_embd, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        # 下三角矩阵，注册成 buffer（不参与训练，但跟着 .to(device) 走）
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.query(x)   # (B, T, D)
        k = self.key(x)     # (B, T, D)
        v = self.value(x)   # (B, T, D)

        # TODO 1: 算注意力分数 att = q @ k.transpose(-2, -1) / sqrt(D)   -> (B, T, T)
        # TODO 2: mask 未来位置。注意：要在 softmax 之前，用 -inf 而不是 0
        #         att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        # TODO 3: att = F.softmax(att, dim=-1)，再过 dropout
        # TODO 4: 返回 att @ v -> (B, T, D)
        D = self.head_dim
        att = q @ k.transpose(-2, -1) / math.sqrt(D)
        att = att.masked_fill(self.mask[:T, :T] == 0, -math.inf)
        att = self.dropout(F.softmax(att, dim=-1))
        out = att @ v
        return out

    def extra_repr(self):
        return f"head_dim={self.head_dim}"


class MultiHeadAttention(nn.Module):
    """多头注意力：把 n_head 个单头并行算，再拼起来过一个输出投影。"""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.n_embd = n_embd
        # 一次算完所有头，比循环 n_head 次要快
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # TODO 1: q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # TODO 2: 每个都 reshape 成 (B, T, n_head, head_dim) 再 transpose(1, 2) -> (B, H, T, D)
        #         这一步最容易错，先写注释把形状变化写清楚再动手
        # TODO 3: att = (q @ k.transpose(-2, -1)) / sqrt(head_dim)   -> (B, H, T, T)
        # TODO 4: mask（用 -inf）+ softmax + dropout
        # TODO 5: y = att @ v -> (B, H, T, D) -> transpose(1,2) -> (B, T, H, D) -> view(B, T, C)
        # TODO 6: return self.dropout(self.proj(y))
        # 每块 n_embd 宽；总宽 3C，所以切成 3 块，各 (B, T, C)
        q, k, v = self.qkv(x).split(self.n_embd, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1,2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T,:T] == 0, -math.inf)
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        Y = att @ v
        Y = Y.transpose(1,2)
        Y = Y.contiguous().view(B, T, C)
        Y = self.dropout(self.proj(Y))
        return Y


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, C, H = 2, 8, 32, 4
    x = torch.randn(B, T, C)

    mha = MultiHeadAttention(n_embd=C, n_head=H, block_size=16)
    y = mha(x)
    print("输入", tuple(x.shape), "-> 输出", tuple(y.shape))
    assert y.shape == x.shape, "输出形状必须和输入一致"

    # 关键断言：位置 0 只能看到自己
    # 打开这个断言前先把 forward 里的注意力权重存下来（比如 self.last_att = att）
    print("形状对了。接下来验证 mask：位置 0 对未来位置的注意力权重必须是 0。")


