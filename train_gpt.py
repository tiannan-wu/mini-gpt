"""
W2: 从零写一个 GPT（字符级）

数据流（照着这个填）：
    input.txt(str) → chars(164) → stoi/itos → data(Tensor) → (x, y) → logits → loss

形状变化只发生两处：
    (B,T) --tok_emb--> (B,T,C) --N×Block--> (B,T,C) --lm_head--> (B,T,vocab)

跑法：
    python train_gpt.py
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from sympy.codegen.cnodes import sizeof

# 复用你自己写的多头注意力
from attention_skeleton import MultiHeadAttention

# ---------------------------------------------------------------- 超参
BLOCK_SIZE = 256       # 上下文长度 T
BATCH_SIZE = 32
N_EMBD = 256           # C
N_HEAD = 8             # H，所以 d = 32
N_LAYER = 6            # 层数
DROPOUT = 0.1
LR = 3e-4
WARMUP = 200           # 前 200 步线性升温
MAX_STEPS = int(os.environ.get("STEPS", "3000"))   # 默认 3000，可用 $env:STEPS 改
EVAL_INTERVAL = 400   # 200 时 60 次评测占 20 分钟；400 时 30 次占 5 分钟
EVAL_ITERS = 100   # 50 时噪声 sd≈0.007；100 时≈0.005（200 太慢，评测占一半时间）
SEED = 1337
# 语料（可用环境变量 DATA 切换）
DATA_PATH = os.environ.get("DATA", "data/train_4m.txt")
VAL_PATH = "data/val_fixed.txt"           # 固定验证集（两个实验共用）
VOCAB_PATH = "data/input_100m_clean.txt"  # 固定词表来源（保证 loss 可比）

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ 1. 数据
def load_data(path: str = DATA_PATH, val_path: str | None = None,
              vocab_path: str | None = None):
    """读语料，建字符表，返回 (stoi, itos, train_data, val_data)。

    TODO:
      1. text = open(path, encoding="utf-8").read()
      2. chars = sorted(set(text))                -> 164 个字符
      3. stoi = {ch: i for i, ch in enumerate(chars)}
         itos = {i: ch for i, ch in enumerate(chars)}
      4. ids = [stoi[c] for c in text]
         data = torch.tensor(ids, dtype=torch.long)
      5. 按 90% / 10% 切成 train_data, val_data
      6. print(f"语料 {len(text):,} 字符, 词表 {len(chars)}")
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()

    vocab_src = text
    if vocab_path:
        with open(vocab_path, encoding="utf-8") as f:
            vocab_src = f.read()

    chars = sorted(set(vocab_src))

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    ids = []
    for ch in text:
        ids.append(stoi[ch])
    data = torch.tensor(ids, dtype = torch.long)

    if val_path:
        with open(val_path, encoding="utf-8") as f:
            val_text = f.read()
        train_data = data
        val_data = torch.tensor([stoi[c] for c in val_text if c in stoi], dtype=torch.long)
    else:
        train_data = data[: len(data)*9//10]
        val_data = data[len(data)*9//10:]

    print(f"语料数据 {len(text):,} 字符，词表 {len(chars)}")
    return stoi, itos, train_data, val_data

def get_batch(data: torch.Tensor, block_size: int = BLOCK_SIZE, batch_size: int = BATCH_SIZE):
    """从 data 里随机采一个 batch，返回 (x, y)，形状都是 (B, T)，dtype=long。

    TODO:
      1. ix = torch.randint(len(data) - block_size, (batch_size,))     # 随机起点
      2. x = torch.stack([data[i : i + block_size] for i in ix])
      3. y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])   # ← 右移一位
      4. 移到 DEVICE
    验证：torch.equal(y[:, :-1], x[:, 1:]) 必须是 True
    """
    ix = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i+block_size] for i in ix])
    y = torch.stack([data[i+1 : i+1+block_size] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ================================================================ 2. 模型
class FeedForward(nn.Module):
    """GPT 的 FFN：x -> Linear(C, 4C) -> GELU -> Linear(4C, C) -> dropout

    TODO: __init__ 建两个 Linear + 一个 Dropout
    TODO: forward 走一遍（形状 (B,T,C) -> (B,T,C)）
    """

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(n_embd, 4*n_embd)
        self.linear2 = nn.Linear(4*n_embd, n_embd)
        self.out = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = F.gelu(x)
        x = self.linear2(x)
        return self.out(x)


class Block(nn.Module):
    """pre-LN 结构：
        x = x + attn(ln1(x))
        x = x + ffn(ln2(x))
    TODO: __init__ 建 ln1, attn, ln2, ffn
    TODO: forward 按上面的公式写（注意是 pre-LN，norm 在 attn 之前）
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x



class GPT(nn.Module):
    """完整模型。

    TODO __init__:
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks  = nn.Sequential(*[Block(...) for _ in range(n_layer)])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)     # 可选：正态初始化 0.02

    """


    def __init__(self, vocab_size, n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER,
                 block_size=BLOCK_SIZE, dropout=DROPOUT):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)


    """
    TODO forward(idx, targets=None):
        B, T = idx.shape
        tok = self.tok_emb(idx)                                  # (B,T,C)
        pos = self.pos_emb(torch.arange(T, device=idx.device))   # (T,C) 广播
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                 # (B,T,vocab)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    """

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device = idx.device))

        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


    """
    TODO generate(idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]        # 只保留最后 block_size 个
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]              # 只要最后一个位置
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx
    """

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


# ================================================================ 3. 训练
def get_lr(step: int) -> float:
    """warmup + 余弦衰减。

    TODO:
      step < WARMUP:        LR * (step + 1) / WARMUP
      否则:                 LR * 0.5 * (1 + cos(pi * (step - WARMUP) / (MAX_STEPS - WARMUP)))
    为什么需要：一开始就用 3e-4 会炸；最后衰减能让 loss 再降一点
    """
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    return LR * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / (MAX_STEPS - WARMUP)))

@torch.no_grad()
def estimate_loss(model, datasets):
    """在 train/val 上各跑 EVAL_ITERS 个 batch，取平均 loss。返回 dict。

    TODO:
      model.eval()
      for split, data in datasets.items():
          losses = [model(*get_batch(data))[1].item() for _ in range(EVAL_ITERS)]
          out[split] = sum(losses) / len(losses)
      model.train()            # ← 别忘了切回来
    """
    out = {}
    model.eval()
    for split, data in datasets.items():
        losses = [model(*get_batch(data))[1].item() for _ in range(EVAL_ITERS)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out



# ---------------------------------------------------------------- 备用片段：早停（默认注释）
# 逻辑：val loss 连续 PATIENCE 次 eval 都没有明显改善 → 停。
#
# 什么时候启用：
#   * 换大语料做「数据量 vs loss 曲线」对比时（那时单次训练要几十分钟）
#   * 小语料（4.4MB）跑 3000 步只要几分钟，不需要早停
#
# 用法：把下面这段粘进 train() 的 eval 分支里，去掉注释。
#
#     PATIENCE = 5
# 早停的"明显改善"门槛必须大于评测噪声，否则 patience 被噪声驱动。
# 实测：EVAL_ITERS=50 时 val 的标准差 ≈ 0.007；200 时 ≈ 0.0037。
# 取 0.02 ≈ 3 个标准差（EVAL_ITERS=200 时约 5 个）。
# 注：早停判断已改用「最近 3 次 val 的滑动平均」，不再用固定 margin。
#     margin 的问题：缓慢但真实的改善（每次 0.003）永远达不到 0.015，
#     于是 patience 一直累加，最后在 val 创新低时被误停。
#     best_val, patience = float("inf"), 0
#     ...
#     if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
#         est = estimate_loss(model, datasets)
#         print(f"step {step:5d} | lr {lr:.2e} | train {est['train']:.4f} | val {est['val']:.4f}")
#
#         # ---- 早停 ----
#         if est["val"] < best_val - 1e-4:
#             best_val, patience = est["val"], 0
#         else:
#             patience += 1
#             if patience >= PATIENCE:
#                 print(f"[early stop] val 连续 {PATIENCE} 次没降，停在第 {step} 步")
#                 break

def train(model, datasets,stoi, itos):
    """主训练循环。

    TODO 1: optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    TODO 2: for step in range(MAX_STEPS):
                lr = get_lr(step); 手动写进 param_group
                x, y = get_batch(datasets["train"])
                logits, loss = model(x, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    TODO 3: 每 EVAL_INTERVAL 步打印 estimate_loss 的结果
    TODO 4: 训练结束生成 300 个字符并打印
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    PATIENCE = 5
    SMOOTH = 3            # 用最近 3 次 val 的滑动平均判断（单次噪声 sd≈0.005）
    best_val = float("inf")     # 真实最小值，存 checkpoint 用
    best_smooth = float("inf")  # 滑动平均的最小值，判断早停用
    patience = 0
    val_hist = []
    history = []          # (step, train, val)，训练结束存盘

    for step in range(MAX_STEPS):
        lr = get_lr(step)
        for k in optimizer.param_groups:
            k['lr'] = lr

        x, y = get_batch(datasets["train"])

        logits, loss = model(x,y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS -1:
            est = estimate_loss(model, datasets)
            history.append((step, est["train"], est["val"]))

            # best_val：真实最小值（可能比平滑值低），存 checkpoint 用
            if est["val"] < best_val:
                best_val = est["val"]

            # 早停判断用【滑动平均】：
            # 单次 val 的评测噪声 sd≈0.005，直接比单次会被噪声骗；
            # 而用固定 margin（如 0.015）又会漏掉缓慢但真实的改善
            # —— 99MB 那次就是在 val 创新低（1.0304）时被误停的。
            val_hist.append(est["val"])
            win = val_hist[-SMOOTH:]
            smooth = sum(win) / len(win)

            if smooth < best_smooth:
                best_smooth = smooth
                patience = 0
                mark = ""
            else:
                patience += 1
                mark = f"  [patience {patience}/{PATIENCE}]"

            print(f"step {step:5d} | lr {lr:.2e} | train {est['train']:.4f} "
                  f"| val {est['val']:.4f} | sm {smooth:.4f}{mark}")

            if patience >= PATIENCE:
                print(f"[early stop] 平滑 val 连续 {PATIENCE} 次没降，"
                      f"停在第 {step} 步（best val {best_val:.4f}）")
                break

    tag = os.path.basename(DATA_PATH).replace(".txt", "")
    # 防呆：步数很少的试跑（如 20 步冒烟测试）绝不能覆盖正式 checkpoint
    if MAX_STEPS < 200:
        tag += f"_smoke{MAX_STEPS}"
    torch.save(history, f"loss_history_{tag}.pt")
    print(f"\n[已保存] loss_history_{tag}.pt（{len(history)} 个点）")

    # 保存 checkpoint：必须连配置和词表一起存，否则加载时不知道模型结构
    ckpt = {
        "model": model.state_dict(),
        "config": dict(
            vocab_size=len(stoi), n_embd=N_EMBD, n_head=N_HEAD,
            n_layer=N_LAYER, block_size=BLOCK_SIZE, dropout=DROPOUT,
        ),
        "stoi": stoi,
        "itos": itos,
        "step": step,
        "best_val": best_val,
    }
    torch.save(ckpt, f"gpt_ckpt_{tag}.pt")
    print(f"[已保存] gpt_ckpt_{tag}.pt（{sum(p.numel() for p in model.parameters())/1e6:.2f}M 参数，"
          f"{os.path.getsize(f'gpt_ckpt_{tag}.pt')/1e6:.1f} MB）")

    # ---------------- 交互式生成 ----------------
    print("\n" + "=" * 60)
    print("训练完成。可以反复输入 prompt 让模型续写。")
    print("  直接回车 → 用默认 prompt 'def '")
    print("  输入 q   → 退出")
    print("=" * 60)

    while True:
        try:
            prompt = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() == "q":
            break
        if not prompt:
            prompt = "def "
        bad = [c for c in prompt if c not in stoi]
        if bad:
            print(f"  [跳过] 这些字符不在词表里（159 个字符，基本只有 ASCII + 少量 Latin-1）: {bad}")
            continue
        start = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=DEVICE)
        out = model.generate(start, 300)
        print("\n" + "".join(itos[int(i)] for i in out[0].tolist()))





# ================================================================ 4. 入口
def main():
    torch.manual_seed(SEED)
    print(f"device = {DEVICE}")

    stoi, itos, train_data, val_data = load_data(DATA_PATH, VAL_PATH, VOCAB_PATH)
    datasets = {"train": train_data, "val": val_data}

    model = GPT(vocab_size=len(stoi)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params/1e6:.2f} M   初始 loss 应约为 {math.log(len(stoi)):.2f}")

    train(model, datasets,stoi, itos)


if __name__ == "__main__":
    main()
