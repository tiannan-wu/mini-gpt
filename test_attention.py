"""
W2 验收：多头注意力「数值对拍」

跑法：
    cd D:\\DeepSeek-AI-Plan\\W02-transformer-tokenizer
    ..\\.venv\\Scripts\\python.exe test_attention.py

思路：
    用「参考实现」（照着定义直接写一遍，不调用你的类）和你的
    MultiHeadAttention 逐元素对比。形状对不算数，数值对才算。

为什么必须 eval + dropout=0：
    默认 dropout=0.1 且在 train 模式，输出是随机的，比对永远失败。
"""

import math

import torch
import torch.nn.functional as F

from attention_skeleton import MultiHeadAttention

B, T, C, H = 2, 8, 32, 4
D = C // H
ATOL = 1e-6

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}  {detail}")
    return ok


def reference(x, mha):
    """照着 attention 的定义直接写，不用 mha.forward"""
    qkv = mha.qkv(x).split(C, dim=-1)
    q, k, v = [t.view(B, T, H, D).transpose(1, 2) for t in qkv]

    att = (q @ k.transpose(-2, -1)) / math.sqrt(D)
    mask = torch.tril(torch.ones(T, T))
    att = att.masked_fill(mask == 0, -math.inf)
    att = F.softmax(att, dim=-1)

    y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
    return mha.proj(y), att


def main():
    torch.manual_seed(0)
    mha = MultiHeadAttention(n_embd=C, n_head=H, block_size=16, dropout=0.0)
    mha.eval()

    x = torch.randn(B, T, C)
    out = mha(x)
    ref, att = reference(x, mha)

    print(f"输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}")
    print()

    check("输出形状 == 输入形状", tuple(out.shape) == (B, T, C),
          f"got {tuple(out.shape)}")
    check("和参考实现逐元素相等", torch.allclose(out, ref, atol=ATOL),
          f"max|diff| = {(out - ref).abs().max().item():.2e}")
    check("没有 nan / inf", torch.isfinite(out).all().item())

    print()
    row_sum = att.sum(dim=-1)
    check("attention 每行和 == 1", torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5),
          f"max deviation = {(row_sum - 1).abs().max().item():.2e}")

    upper = torch.triu(att, diagonal=1)
    check("mask 上方（未来位置）严格为 0", (upper == 0).all().item(),
          f"max = {upper.max().item():.2e}")
    check("位置 0 只看自己", torch.allclose(att[0, 0, 0, 0], torch.tensor(1.0), atol=1e-6),
          f"att[0,0,0,0] = {att[0, 0, 0, 0].item():.4f}")

    print()
    print(f"{sum(results)}/{len(results)} 项通过")
    print("[PASS] attention 数值正确" if all(results) else "[FAIL] 回去检查 reshape / transpose / mask")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
