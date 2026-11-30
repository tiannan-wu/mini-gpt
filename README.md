# W2（12.07–12.13）手写 Transformer：注意力 + BPE + 10M GPT

## 本周目标

不调用 `nn.MultiheadAttention`、不调用 `transformers`，从零写出一个能训练的 GPT（约 10M 参数），
在 tiny-shakespeare 上把 loss 降到 1.5 以下。**判断标准只有一个：能自己推导每个张量的形状。**

## 每日安排

| 天 | 任务 | 时间 |
|---|---|---|
| 一 | 精读 Attention 论文第 3 节；手推 Q/K/V 形状；写 `SingleHeadAttention` | 6h |
| 二 | 写多头版（`reshape`+`transpose` 那一步最容易错）；加 causal mask | 6h |
| 三 | 写 BPE：训练 + encode + decode，中英文各测一遍 | 6h |
| 四 | 组装 GPT：Embedding + N×Block + LM head + weight tying | 6h |
| 五 | 训 tiny-shakespeare，调 lr / warmup，loss 降到 1.5 以下；画曲线；博客草稿 | 6h |
| 六/日 | 补落后 / 休息 | |

## 阅读清单

| 材料 | 读什么 | 花多久 |
|---|---|---|
| *Attention Is All You Need* | 3.1–3.2 节（Scaled Dot-Product / Multi-Head），公式 (1)(2) | 1h |
| Karpathy《Let's build GPT》 | 只看他讲 mask 和多头拼接的部分，**代码自己写** | 2h |
| *Neural Machine Translation of Rare Words with Subword Units*（BPE 原论文） | 第 3 节算法 | 40 min |
| Karpathy `minbpe` 仓库 | 对照自己的实现，只看 `train` 的合并循环 | 30 min |
| nanoGPT 的 `model.py` | 训练完再看，检查自己漏了什么 | 30 min |

## 验收标准

- [ ] 手推并写在 README 里：输入 `(B, T)` → embedding `(B, T, C)` → q/k/v `(B, T, H, D)` → attn `(B, H, T, T)`
- [ ] `causal mask` 用 `-inf` 而不是乘 0（说得出为什么）
- [ ] BPE：`decode(encode(s)) == s` 对中英文都成立
- [ ] GPT 参数量在 8M–15M 之间（`sum(p.numel())` 打印出来）
- [ ] tiny-shakespeare 训练 30 分钟内 loss < 1.5，wandb 有曲线
- [ ] 生成 200 个字符，看起来像莎士比亚（不用很像，别是乱码）

## 面试会问什么

- 为什么要除以 `sqrt(d_k)`？不除会发生什么？（提示：softmax 饱和 → 梯度消失）
- 多头和单头在参数量相同时，计算量差多少？表达能力差在哪？
- 为什么 mask 要在 softmax 之前加 `-inf`，而不是 softmax 之后置零？
- weight tying（embedding 和 LM head 共享权重）为什么有效？
- pre-LN 和 post-LN 的区别？为什么现在的模型都用 pre-LN？

## 常见坑

1. **多头 reshape 顺序错**：`(B, T, H*D) -> (B, T, H, D) -> transpose(1,2) -> (B, H, T, D)`。写成 `(B, H, T, D)` 直接 reshape 会串味。
2. **mask 用了 0**：乘 0 之后 softmax 仍然会给这些位置分配概率（分子是 0 但分母不是），必须用 `-inf`。
3. **忘记 scale**：loss 能降但很慢，而且长序列下会崩。
4. **lr 太大**：GPT 训练必须 warmup（前 100–500 步线性升温），否则前几步就发散。
5. **BPE 在中文上崩**：中文按 UTF-8 字节切，一个汉字 3 个 byte，词表要留足空间。

## 交付物

```
W02-transformer-tokenizer/
├─ attention_skeleton.py   ← 单头 → 多头 → mask
├─ bpe_skeleton.py         ← train / encode / decode
├─ train_gpt.py            ← 组装 + 训练（自己写）
└─ README.md               ← 形状推导 + loss 曲线截图
```
