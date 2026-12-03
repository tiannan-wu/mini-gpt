"""
W2 练习：Block + GPT 的 forward（空白版）

目标：python block_gpt_practice.py 跑通，且和 train_gpt.py 里的参考实现逐元素对拍一致。

两个练习：
  ① Block.forward  —— 4 行：两个残差
  ② GPT.forward    —— 6 行：embed → blocks → ln → head → loss

⚠️ 名字必须按约定写，否则 load_state_dict 会失败：
      Block: self.ln1 / self.ln2 / self.attn / self.ffn
      GPT:   self.tok_emb / self.pos_emb / self.blocks / self.ln_f / self.lm_head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from fontTools.unicodedata import block
from torch.nn import LayerNorm

import train_gpt as ref_mod
from train_gpt import MultiHeadAttention, FeedForward


class Block(nn.Module):
    """pre-LN 结构：

        x = x + attn(ln1(x))
        x = x + ffn(ln2(x))

    TODO: 建 ln1 / attn / ln2 / ffn（注意顺序：norm 在 attn 之前）
    TODO: forward 按上面的公式写
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        # TODO: 四个组件
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffn = FeedForward(n_embd, dropout)


    def forward(self, x):
        # TODO: 两行残差
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    """完整模型。__init__ 已经写好，你只写 forward。"""

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # ---------------------------------------------------------------
        # 第 1 步：token embedding         (B,T) -> (B,T,C)
        # ---------------------------------------------------------------
        token = self.tok_emb(idx)
        # ---------------------------------------------------------------
        # 第 2 步：position embedding      (T,) -> (T,C)，靠广播相加
        #         注意：device 要和 idx 一致
        # ---------------------------------------------------------------
        pos = self.pos_emb(torch.arange(T, device = idx.device))
        x = token + pos
        # ---------------------------------------------------------------
        # 第 3 步：过所有 block，再过最后的 LayerNorm
        # ---------------------------------------------------------------
        x = self.ln_f(self.blocks(x))
        # ---------------------------------------------------------------
        # 第 4 步：输出投影到词表大小       -> (B,T,V)
        # ---------------------------------------------------------------
        logits = self.lm_head(x)
        # ---------------------------------------------------------------
        # 第 5 步：targets 为 None 时返回 (logits, None)
        # ---------------------------------------------------------------
        if targets is None:
            return logits, None
        # ---------------------------------------------------------------
        # 第 6 步：算交叉熵。注意 logits 和 targets 都要摊平成 B*T 行
        # ---------------------------------------------------------------
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss   # 改成你的返回值


# ============================================================== 验收
if __name__ == "__main__":
    import sys

    torch.manual_seed(0)
    B, T, C, H, L, V = 2, 8, 32, 4, 2, 20
    x = torch.randn(B, T, C)
    idx = torch.randint(0, V, (B, T))
    tgt = torch.randint(0, V, (B, T))

    # ---------------- 练习 ① Block ----------------
    print("=" * 60)
    print("① Block.forward")
    print("=" * 60)
    blk = Block(C, H, 16, 0.0)
    y = blk(x)
    assert y is not None, "Block.forward 还返回 None"
    assert y.shape == x.shape, f"Block 输出必须是 (B,T,C)，你的是 {tuple(y.shape)}"

    ref_blk = ref_mod.Block(C, H, 16, 0.0)
    ref_blk.load_state_dict(blk.state_dict())
    blk.eval(); ref_blk.eval()
    with torch.no_grad():
        d = (ref_blk(x) - blk(x)).abs().max().item()
    print(f"  形状 OK，和参考实现差异: {d:.3e}")
    assert d < 1e-6, "Block 数值不对。检查：pre-LN？两个残差都加了吗？顺序对吗？"
    print("  Block 通过")

    # ---------------- 练习 ② GPT ----------------
    print()
    print("=" * 60)
    print("② GPT.forward")
    print("=" * 60)
    gpt = GPT(V, C, H, L, T, 0.0)
    out = gpt(idx)
    assert isinstance(out, tuple) and len(out) == 2, "forward 必须返回 (logits, loss)"
    logits, loss = out
    assert logits is not None, "logits 是 None"
    assert logits.shape == (B, T, V), f"logits 应是 (B,T,V)，你的是 {tuple(logits.shape)}"
    assert loss is None, "targets 为 None 时 loss 应该是 None"
    print(f"  logits 形状 OK: {tuple(logits.shape)}")

    logits2, loss2 = gpt(idx, tgt)
    assert loss2 is not None, "给了 targets，loss 不该是 None"
    assert loss2.dim() == 0, f"loss 应该是标量，你的是 {tuple(loss2.shape)}"
    print(f"  loss = {loss2.item():.4f}（期望 ≈ {torch.log(torch.tensor(float(V))).item():.4f} = ln(V)）")

    # 对拍
    ref_gpt = ref_mod.GPT(vocab_size=V, n_embd=C, n_head=H, n_layer=L, block_size=T, dropout=0.0)
    try:
        ref_gpt.load_state_dict(gpt.state_dict())
    except RuntimeError as e:
        print("  ❌ load_state_dict 失败：")
        print("  " + str(e).replace("\n", "\n  "))
        sys.exit(1)

    gpt.eval(); ref_gpt.eval()
    with torch.no_grad():
        l_ref, loss_ref = ref_gpt(idx, tgt)
        l_new, loss_new = gpt(idx, tgt)
    dl = (l_ref - l_new).abs().max().item()
    dloss = abs(loss_ref.item() - loss_new.item())
    print(f"  logits 最大差异: {dl:.3e}")
    print(f"  loss 差异      : {dloss:.3e}")
    assert dl < 1e-5 and dloss < 1e-5, (
        "GPT 数值不对。常见原因：\n"
        "    pos_emb 忘了 device / 用了 unsqueeze / blocks 之后忘了 ln_f\n"
        "    loss 忘了 view(-1, V)"
    )
    print("  GPT 通过")

    print()
    print("=" * 60)
    print("全部通过 ✅")
    print("=" * 60)
