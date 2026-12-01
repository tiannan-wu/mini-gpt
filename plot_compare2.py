"""
两次训练的 val 曲线对比（4.4MB vs 98MB）

两个横轴看同一件事：
    左：vs step      —— 计算量相同
    右：vs epoch     —— 数据看了几遍

跑法：python plot_compare2.py
输出：compare2.png
"""

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 4.4MB 那次（3000 步）----------
SMALL = [
    (0, 5.1357, 5.1403), (200, 2.4931, 2.5392), (400, 2.3397, 2.3851),
    (600, 2.1085, 2.1805), (800, 1.8892, 2.0062), (1000, 1.7596, 1.8667),
    (1200, 1.6572, 1.7697), (1400, 1.5641, 1.6821), (1600, 1.4941, 1.6517),
    (1800, 1.4561, 1.6079), (2000, 1.4326, 1.5899), (2200, 1.4057, 1.5677),
    (2400, 1.3857, 1.5551), (2600, 1.3796, 1.5488), (2800, 1.3807, 1.5278),
    (2999, 1.3738, 1.5295),
]
SMALL_TOKENS = 4_522_340        # 4.4MB 语料的 token 数

# ---------- 98MB 那次（10800 步，早停）----------
h = torch.load("loss_history.pt")
BIG = [(int(s), float(tr), float(va)) for s, tr, va in h]
BIG_TOKENS = 99_997_580

TOKENS_PER_STEP = 32 * 256

s_step = [x[0] for x in SMALL]
s_val = [x[2] for x in SMALL]
s_epoch = [x[0] * TOKENS_PER_STEP / SMALL_TOKENS for x in SMALL]

b_step = [x[0] for x in BIG]
b_val = [x[2] for x in BIG]
b_epoch = [x[0] * TOKENS_PER_STEP / BIG_TOKENS for x in BIG]


def label(tokens):
    return f"{tokens/1e6:.1f}M token"


fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

# ---------------- 左：vs step ----------------
ax = axes[0]
ax.plot(s_step, s_val, "s-", color="tab:orange", lw=2, ms=4,
        label=f"4.4MB 语料（{label(SMALL_TOKENS)}）")
ax.plot(b_step, b_val, "o-", color="tab:blue", lw=2, ms=3.5,
        label=f"98MB 语料（{label(BIG_TOKENS)}）")
ax.axhline(1.5, color="gray", ls=":", lw=1)
ax.text(300, 1.53, "W2 目标 1.5", fontsize=9, color="gray")

# 同样 3000 步的位置
ax.axvline(3000, color="gray", ls="--", lw=1.2, alpha=0.6)
ax.annotate("同样 3000 步：\n1.53 vs 1.33", xy=(3000, 1.53), xytext=(4200, 1.95),
            fontsize=9.5, color="black",
            arrowprops=dict(arrowstyle="->", lw=0.9))

ax.set_xlabel("step（计算量）")
ax.set_ylabel("val loss")
ax.set_title("左：横轴 = 步数（同样训练时间谁更好？）")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)

# ---------------- 右：vs epoch ----------------
ax = axes[1]
ax.plot(s_epoch, s_val, "s-", color="tab:orange", lw=2, ms=4,
        label=f"4.4MB（1 epoch = {SMALL_TOKENS/TOKENS_PER_STEP:.0f} 步）")
ax.plot(b_epoch, b_val, "o-", color="tab:blue", lw=2, ms=3.5,
        label=f"98MB（1 epoch = {BIG_TOKENS/TOKENS_PER_STEP:.0f} 步）")

# 标出 4.4MB 的转折点
ax.plot(s_epoch[-4], s_val[-4], "*", ms=18, color="tab:orange", zorder=5)
ax.annotate(f"4.4MB 在 {s_epoch[-4]:.2f} epoch\nval 见底后回升（过拟合）",
            xy=(s_epoch[-4], s_val[-4]), xytext=(1.6, 1.35), fontsize=9.5,
            color="tab:orange", arrowprops=dict(arrowstyle="->", color="tab:orange"))

ax.annotate(f"98MB 跑到 {b_epoch[-1]:.2f} epoch\nval 还在降（没到饱和）",
            xy=(b_epoch[-1], b_val[-1]), xytext=(1.6, 1.75), fontsize=9.5,
            color="tab:blue", arrowprops=dict(arrowstyle="->", color="tab:blue"))

ax.set_xlabel("epoch（同一份数据看了几遍）")
ax.set_ylabel("val loss")
ax.set_title("右：横轴 = epoch（看同样多遍谁更好？）")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)
ax.set_xlim(0, 6)

plt.tight_layout()
plt.savefig("compare2.png", dpi=140)
print("已保存 compare2.png\n")

print(f"{'':>10}{'语料':>10}{'1 epoch':>10}{'跑了':>8}{'= epoch':>9}{'val@末':>10}")
print("-" * 60)
print(f"{'4.4MB':>10}{SMALL_TOKENS/1e6:>9.1f}M{SMALL_TOKENS/TOKENS_PER_STEP:>10.0f}"
      f"{3000:>8}{s_epoch[-1]:>9.2f}{s_val[-1]:>10.4f}")
print(f"{'98MB':>10}{BIG_TOKENS/1e6:>9.1f}M{BIG_TOKENS/TOKENS_PER_STEP:>10.0f}"
      f"{b_step[-1]:>8}{b_epoch[-1]:>9.2f}{b_val[-1]:>10.4f}")
print()
print("同样 3000 步（同样计算量）:")
print(f"  4.4MB: epoch {s_epoch[15]:.2f}  val {s_val[15]:.4f}")
print(f"  98MB : epoch {b_epoch[15]:.2f}  val {b_val[15]:.4f}   <- 更低")
