# W2 复盘：从零写一个 GPT

> 日期：2026-11-30
> 目录：`W02-transformer-tokenizer/`

## 做了什么（四件事）

| 模块 | 文件 | 状态 |
|---|---|---|
| BPE tokenizer | `bpe_skeleton.py` | ✅ 5 个函数全手写，往返测试通过 |
| MultiHeadAttention | `attention_skeleton.py` | ✅ 与参考实现**逐元素 0 误差** |
| GPT 组装 | `train_gpt.py` | ✅ 4.88M 参数，可训练 |
| 训练 + 生成 | `train_gpt.py` / `generate.py` | ✅ 含 warmup、cosine、早停、交互生成 |

## 关键数字

| 项 | 数值 |
|---|---|
| 参数量 | **4,882,596**（C=256, L=6, H=8, T=256, V=164） |
| 语料 A | 4.4 MB，vocab 164（未过滤稀有字符） |
| 语料 B | 98 MB，vocab 159（过滤掉 5,436 个稀有字符） |
| 训练 | 10800 步（早停触发），88.5M token ≈ 0.88 epoch |
| **best val** | **1.0857 @ step 9800** |
| 初始 loss | 5.26（= ln(159) 附近，符合预期） |
| 生成 | 学到 Python 的"语法形状"，但写不对 |

## 三个教训（"我以为 vs 实际"）

### ① 我以为"数据多，val 就会低"——实际不是

```
4.4MB → val 1.53
98MB  → val 1.65     ← 反而更高
```

**根因：换语料时，val 集也换了。两个 loss 不是同一份考卷，绝对值不可比。**

### ② 我以为"gap 大就是过拟合"——实际要看 val 趋势

| | gap | val 趋势 | 真诊断 |
|---|---|---|---|
| 4.4MB | 0.156 | 2800 步后**回升** | **过拟合** |
| 98MB | 0.194 | **一路降，没见底** | **欠训练** |

**判断标准是"val 是否回升"，不是 gap 的绝对值。**

### ③ 我以为 warmup 是必须的——实际小模型上没用

```
lr=3e-4：无 warmup 反而更快（3.27 vs 3.59）
lr=3e-3：同样，无 warmup 更快（3.03 vs 3.43）
```

**pre-LN + AdamW 本身够稳。warmup 在大 batch / 深模型 / post-LN 才真正必要。**

### ④ 我以为"70% 准确率"说明模型还行——实际只有 2% 的样本能通过语法

读完花书 11.1 后才意识到：**我们从来没有一个"任务级指标"**，只有 loss。

补测之后：

| 指标 | 数值 |
|---|---|
| top-1 逐字符准确率 | **70.2 %**（随机 0.63 %，111×） |
| top-5 逐字符准确率 | **88.6 %**（随机 3.14 %，28×） |
| **语法合法率**（`ast.parse`） | **2.0 %**（n=50，95 % CI [0.4 %, 10.5 %]）|

**局部 70%，整体 2%。** 同一件事，两个指标给出"还行"和"几乎不可用"两种结论。

**这个坑还套了三层**：

1. 一开始只报 loss，以为够了
2. 补了 accuracy，以为 70% 不错
3. 加了任务级指标，才看到 2%
4. 而且这个 2% 本身还不可信——第一次测出 0%，第二次 6.7%，第三次 2%
   （无种子 + 样本太少，95% CI 宽达 10 个百分点）

**教训**：报指标必须带**样本量**和**置信区间**，否则 "0%" 和 "6.7%" 可能是同一个模型。

## 面试能讲的六个点

1. **为什么除以 `sqrt(d)`** → `q·k` 的方差 = d，不缩放会让 softmax 饱和、梯度消失
2. **为什么 fused qkv** → 一次矩阵乘代替三次，省 kernel launch（参数不变）
3. **为什么 pre-LN** → 残差路径上没有 norm，梯度可以直通到底（post-LN 会衰减）
4. **4.88M 怎么算** → 每层 ≈ 12C²，6 层 72C²，加 embedding 和 lm_head
5. **为什么模型写不对代码** → 每字符 33.7% 准确 → 20 字符全对概率 `0.337²⁰ ≈ 3e-10`
6. **局部指标为什么骗人** → top-1 70%，但 200 字符样本的语法合法率只有 2%；独立假设给出 1e-31，实测 2% 说明错误是聚集的，不是均匀分布

## 踩过的坑（值得记）

| 坑 | 症状 | 根因 |
|---|---|---|
| `block_size` 不一致 | `CUDA device-side assert (gather out of bounds)` | 模型 `block_size=64`，`get_batch` 用默认 256 → pos_emb 越界 |
| `step % EVAL_INTERVAL` 少了 `== 0` | 每步都评测，2.5 小时 | 整除时余数为 0 → falsy |
| `loss = loss.backward()` | loss 变 None | `backward()` 无返回值 |
| `out = []` 而非 `{}` | `TypeError: list indices must be integers` | 用字符串当 list 索引 |
| PowerShell 写文件带 BOM | `invalid non-printable character U+FEFF` | 用 `utf-8-sig` 读 / `utf-8` 写 |

## 还没做的（留给后面）

- [ ] BPE 接入训练（换 V=1024~2048，见 W3）
- [ ] 加深对比实验（L=6 vs L=12）
- [ ] LR=1e-3 重跑对比（记录在 `notes-2026-11-30.md` 第 4 节）
- [ ] 用同一个 val 集做真正的对照实验

## 产出物

```
bpe_skeleton.py            BPE tokenizer（手写）
attention_skeleton.py      单头 + 多头 attention（手写）
train_gpt.py               GPT + 训练循环（308 行）
generate.py                独立交互生成脚本
test_attention.py          6 项数值对拍
plot_lr.py / plot_loss.py / plot_compare.py / plot_run3.py   四张图
notes-2026-11-29.md        概念笔记（10 节）
notes-2026-11-30.md        训练记录（9 节）
gpt_ckpt.pt                训练好的模型（4.88M，21 MB）
```
