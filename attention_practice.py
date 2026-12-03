"""
W2 练习：从零手写多头自注意力（完全空白版）

规则：不许用 nn.MultiheadAttention / F.scaled_dot_product_attention。
      只准用 nn.Linear / torch.matmul / torch.softmax。

目标：
  1. python attention_practice.py 跑通
  2. 和 attention_skeleton.py 里的参考实现【逐元素对拍】通过（差异 < 1e-5）
  3. mask 检查通过（位置 0 看不到未来，每行和为 1）

⚠️ 名字必须按下面的约定写，否则对拍时 load_state_dict 会失败：
      self.n_head    int
      self.head_dim  int
      self.n_embd    int
      self.qkv       nn.Linear(n_embd, 3*n_embd, bias=False)
      self.proj      nn.Linear(n_embd, n_embd, bias=False)
      self.dropout   nn.Dropout(dropout)
      self.mask      buffer，tril(ones(block_size, block_size))

写完的验收顺序（别跳过）：
      ① 先让形状对
      ② 再让数值对拍过
      ③ 最后开 self.last_att 验 mask
"""

import math
from multiprocessing.reduction import register

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import dropout


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        # ---------------------------------------------------------------
        # TODO 1: 存三个属性 + 检查 n_embd 能被 n_head 整除
        #         self.n_head / self.head_dim = n_embd // n_head / self.n_embd
        # ---------------------------------------------------------------
        self.n_embd = n_embd
        self.n_head = n_head
        self.block_size = block_size
        assert n_embd % n_head == 0, "n_embd 必须能被 n_head 整除"
        self.head_dim = n_embd // n_head
        # ---------------------------------------------------------------
        # TODO 2: 一次算出 qkv 的线性层（名字必须是 self.qkv）
        #         注意 bias 要不要
        # ---------------------------------------------------------------
        self.qkv = nn.Linear(n_embd, 3*n_embd, bias = False)
        # ---------------------------------------------------------------
        # TODO 3: 输出投影（名字必须是 self.proj）
        # ---------------------------------------------------------------
        self.proj = nn.Linear(n_embd,n_embd,bias = False)
        # ---------------------------------------------------------------
        # TODO 4: dropout（名字必须是 self.dropout）
        # ---------------------------------------------------------------
        self.dropout = nn.Dropout(dropout)
        # ---------------------------------------------------------------
        # TODO 5: causal mask —— 下三角，注册成 buffer（名字必须是 self.mask）
        #         为什么用 buffer 而不是普通属性？
        # ---------------------------------------------------------------
        self.register_buffer("mask" , torch.tril(torch.ones(block_size,block_size)))


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # ---------------------------------------------------------------
        # 第 1 步：算 qkv 再切成三块      -> 各 (B, T, C)
        # ---------------------------------------------------------------
        q, k ,v  = self.qkv(x).split(self.n_embd ,dim = -1)
        # ---------------------------------------------------------------
        # 第 2 步：拆头再换轴             -> 各 (B, H, T, D)
        #         为什么不能直接 view(B,H,T,D)？
        # ---------------------------------------------------------------
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        # ---------------------------------------------------------------
        # 第 3 步：算分数                 -> (B, H, T, T)
        # ---------------------------------------------------------------
        att  = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # ---------------------------------------------------------------
        # 第 4 步：mask + softmax + dropout
        #         为什么要 -inf 而不是 0？为什么在 softmax 之前？
        # ---------------------------------------------------------------
        att = att.masked_fill(self.mask[:T , :T] == 0, float("-inf"))
        att = torch.nn.functional.softmax(att, dim = -1)
        att = self.dropout(att)
        # ---------------------------------------------------------------
        # 第 5 步：加权求和再拼回         -> (B, T, C)
        #         中间为什么需要 contiguous()？
        # ---------------------------------------------------------------
        out = (att @ v).transpose(1,2).contiguous()
        out = out.view(B, T, C)
        # ---------------------------------------------------------------
        # 第 6 步：输出投影 + dropout
        # ---------------------------------------------------------------
        out = self.proj(out)
        out = self.dropout(out)
        # 验 mask 时把下面这行取消注释（脚本会自动读它）
        self.last_att = att

        return out   # 改成你的输出


# ============================================================== 验收
if __name__ == "__main__":
    import sys

    torch.manual_seed(0)
    B, T, C, H = 2, 8, 32, 4
    x = torch.randn(B, T, C)

    print("=" * 60)
    print("① 构造 + 前向")
    print("=" * 60)
    mha = MultiHeadAttention(n_embd=C, n_head=H, block_size=16)
    y = mha(x)
    assert y is not None, "forward 还返回 None"
    print("  输入", tuple(x.shape), "-> 输出", tuple(y.shape))
    assert y.shape == x.shape, f"输出必须是 (B,T,C)，你的是 {tuple(y.shape)}"
    print("  形状 OK")

    print()
    print("=" * 60)
    print("② 和参考实现逐元素对拍")
    print("=" * 60)
    import attention_skeleton as ref_mod

    ref = ref_mod.MultiHeadAttention(n_embd=C, n_head=H, block_size=16)
    try:
        ref.load_state_dict(mha.state_dict())
    except RuntimeError as e:
        print("  ❌ load_state_dict 失败 —— 名字或形状没对上：")
        print("  " + str(e).replace("\n", "\n  "))
        sys.exit(1)

    ref.eval()
    mha.eval()
    with torch.no_grad():
        y_ref = ref(x)
        y_new = mha(x)
    diff = (y_ref - y_new).abs().max().item()
    print(f"  最大逐元素差异: {diff:.3e}")
    assert diff < 1e-5, (
        f"数值对不上（差异 {diff:.3e}）。常见原因：\n"
        f"    mask 位置不对 / softmax 维度不对 / 拼回时忘了 contiguous"
    )
    print("  数值 OK")

    print()
    print("=" * 60)
    print("③ mask 检查")
    print("=" * 60)
    if hasattr(mha, "last_att"):
        att = mha.last_att
        assert att.shape == (B, H, T, T), f"attention 权重形状应是 (B,H,T,T)，你的是 {tuple(att.shape)}"
        future = att[:, :, 0, 1:]
        print(f"  位置 0 对未来的最大权重: {future.abs().max().item():.3e}  （应 ≈ 0）")
        assert future.abs().max() < 1e-6, "mask 没生效：位置 0 看到了未来"
        row_sums = att.sum(dim=-1)
        print(f"  每行和的范围: [{row_sums.min().item():.6f}, {row_sums.max().item():.6f}]  （应 = 1）")
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), "每行和应为 1"
        print("  mask OK")
    else:
        print("  跳过：在 forward 里加一行 self.last_att = att 就能测")

    print()
    print("=" * 60)
    print("全部通过 ✅")
    print("=" * 60)
