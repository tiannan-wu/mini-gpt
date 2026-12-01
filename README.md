# mini-gpt

A 4.88M-parameter GPT trained from scratch on 100 MB of Python source code,
with a hand-written byte-level BPE tokenizer and multi-head attention.

> 中文笔记 / Chinese notes:
> - [notes-2026-11-29.md](notes-2026-11-29.md) — attention 形状链、softmax、FFN、残差
> - [notes-2026-11-30.md](notes-2026-11-30.md) — 训练实验、过拟合判断、对照实验的方法论
> - [review-02.md](review-02.md) — 复盘：三个教训，五个面试点
> - [WEEK-PLAN.md](WEEK-PLAN.md) — 这一周的施工图（每日安排、验收标准）

Everything is written by hand: no `nn.MultiheadAttention`, no tokenizer
library. The attention block is verified element-wise against
`F.scaled_dot_product_attention` — **max |diff| = 0.0**.

## Results

| item | value |
|---|---|
| parameters | **4,882,596** (C=256, L=6, H=8, T=256) |
| corpus | 100 MB Python source (stdlib + site-packages), vocab 159 |
| training | **10,800 steps** (early stopped), 88.5M tokens ≈ 0.88 epoch |
| best val loss | **1.0857** @ step 9,800 |
| initial loss | 5.26 (vs `ln(159) = 5.07`, i.e. random guessing) |
| attention check | max abs diff = **0.0** vs torch SDPA |

Loss 1.0857 means the model assigns **33.7 %** probability to the correct next
character on average; uniform guessing would give 0.63 %.

### Local metrics vs task-level metrics

| metric | value | note |
|---|---|---|
| top-1 next-char accuracy | **70.2 %** | random 0.63 % → **111×** |
| top-5 next-char accuracy | **88.6 %** | random 3.14 % → 28× |
| **syntactically valid samples** | **2.0 %** | n=50, 95 % CI [0.4 %, 10.5 %], checked with `ast.parse` |

Locally the model is right **70 %** of the time. Globally **only 2 of 100 samples
parse**. Local metrics do not predict task success.

A naive independence argument makes this look impossible: 30 % per-character
error over 200 characters would give `0.7 ** 200 ≈ 1e-31`. The measured 2 % is
far higher, which tells you the errors are *not* uniform — the model is near
perfect on predictable characters (newlines, spaces, common keywords) and wrong
on the hard ones (identifiers, closing brackets). Errors cluster; they do not
spread evenly.

## What it learned (and what it didn't)

Given `prompt = "def __init__(self, "`:

```python
def __init__(self, key, level):
        if PathUnitOVERS:
            self._with_rowsubclass(key, level, self._init__):
                _is_slice(-level)
                if path_level):
                arg = {}
        else:
                raise ValueError("Check set)
```

It picked up Python *idioms* — method signatures, `self.` call chains,
`raise ValueError(...)`, `@property` / `@setter` pairs, docstring blocks,
type annotations — but no semantics: every identifier is invented.

The arithmetic explains why: at 33.7 % per-character accuracy, a 20-character
snippet has probability `0.337 ** 20 ≈ 3e-10` of being fully correct. Writing
valid code needs ~99 % per-character accuracy, which is far beyond 4.9M
parameters.

## Usage

```python
import torch
from train_gpt import GPT, DEVICE

ckpt = torch.load("gpt_ckpt.pt", map_location=DEVICE)
model = GPT(**ckpt["config"]).to(DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

start = torch.tensor([[ckpt["stoi"]["d"]]], device=DEVICE)
print("".join(ckpt["itos"][int(i)]
              for i in model.generate(start, 200)[0].tolist()))
```

Or interactively (`python generate.py`), or drop into a ready REPL
(`python -i repl_ready.py`).

## Layout

```
bpe_skeleton.py         byte-level BPE: get_stats / merge / train / encode / decode
attention_skeleton.py   single + multi-head attention, verified against torch SDPA
train_gpt.py            GPT (pre-LN blocks) + training loop (warmup, cosine, early stop)
generate.py             interactive generation -> generated/*.py
repl_ready.py           `python -i repl_ready.py` drops you into a REPL with model loaded
export_to_py.py         export weights to a standalone .py (int8 + base85, 6.3 MB)
test_attention.py       6 correctness checks against a reference implementation
eval_metrics.py         top-1 / top-5 accuracy + syntax valid rate (task-level metric)
plot_*.py               LR schedule, loss curves, run comparison
notes-*.md              Chinese notes on concepts and experiments
review-02.md            retrospective
```

## What I got stuck on

1. **Position-embedding index out of range.** I built the model with
   `block_size=64` but `get_batch` used the module default 256, so `pos_emb`
   (64 rows) was indexed at 255. It surfaced as a CUDA device-side assert
   inside `torch.embedding` — nowhere near the real bug. Lesson: a
   `device-side assert` rarely points at the line that is wrong.

2. **`if step % EVAL_INTERVAL:` instead of `== 0`.** The condition is falsy when
   the remainder is zero, so evaluation fired on *every other* step: 2,985
   evaluations instead of 15, turning an 11-minute run into 2.5 hours.

3. **`loss = loss.backward()`.** `backward()` returns `None`; this silently
   replaced the loss tensor and would have crashed on the next line.

4. **Comparing loss across corpora.** I swapped the corpus (4.4 MB → 98 MB) to
   test whether more data helps, and val loss went *up* (1.5295 → 1.6505). The
   comparison was meaningless: the validation set changed with the corpus. Only
   the *trend* is comparable — 4.4 MB saturated and started rising (overfitting),
   98 MB was still falling (under-training).

## What surprised me

**Warmup made no difference at this scale.** At both `lr=3e-4` and `lr=3e-3`,
training *without* warmup converged faster and never diverged. Pre-LN plus
AdamW's normalized update (`m̂/√v̂ ≈ ±1`) is stable enough on a 5M model.
Warmup matters for large batches, deep stacks, and post-LN architectures.

## Open questions

- Does "more data lowers generalization error" survive a change in the
  validation distribution? Only the trend was comparable here — a fair
  data-size ablation needs a fixed held-out set.
- Generation recomputes the entire prefix every step. For a 300-token sample
  that is **~147× more compute than necessary** (44,160 vs 301 token-forwards).
  KV cache is the fix; that's the next project.
- BPE with `vocab=1024` would double the effective context (256 tokens ≈ 512
  characters instead of 256) at the cost of ~11 % of parameters spent on
  embeddings. Worth measuring.

## Reference

Architecture follows GPT-2 / nanoGPT. The BPE tokenizer, the attention
implementation, the training harness, and these notes are mine.
