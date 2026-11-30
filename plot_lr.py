"""
画学习率调度曲线（W2 教学用）

跑法：
    python plot_lr.py
输出：
    lr_schedule.png

依赖：matplotlib（pip install matplotlib）
"""

import math

import matplotlib
matplotlib.use("Agg")          # 不弹窗，直接存文件
import matplotlib.pyplot as plt

# Windows 中文字体（否则中文显示成方框）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LR, WARMUP, MAX_STEPS = 3e-4, 200, 3000


def warmup_cosine(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / (MAX_STEPS - WARMUP)
    return LR * 0.5 * (1 + math.cos(math.pi * progress))


def linear_decay(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    return LR * (MAX_STEPS - step) / (MAX_STEPS - WARMUP)


def wsd(step, decay_ratio=0.1):
    """Warmup-Stable-Decay：稳定段 + 最后 10% 快速衰减"""
    decay_start = int(MAX_STEPS * (1 - decay_ratio))
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    if step < decay_start:
        return LR
    return LR * (MAX_STEPS - step) / (MAX_STEPS - decay_start)


def tanh_sched(step, k=4):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / (MAX_STEPS - WARMUP)
    return LR * 0.5 * (1 - math.tanh(k * (p - 0.5)) / math.tanh(k / 2))


steps = list(range(MAX_STEPS))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：四种调度对比
ax = axes[0]
ax.plot(steps, [warmup_cosine(s) * 1e4 for s in steps], lw=2.2, label="cosine (我们用的)")
ax.plot(steps, [linear_decay(s) * 1e4 for s in steps], lw=1.6, ls="--", label="linear")
ax.plot(steps, [wsd(s) * 1e4 for s in steps], lw=1.6, ls="-.", label="WSD (可续训)")
ax.plot(steps, [tanh_sched(s) * 1e4 for s in steps], lw=1.2, ls=":", label="tanh k=4")
ax.axvline(WARMUP, color="gray", ls=":", lw=1)
ax.annotate("warmup 结束\n(step 200)", xy=(WARMUP, LR * 1e4), xytext=(500, LR * 0.9e4),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9, color="gray")
ax.set_xlabel("step")
ax.set_ylabel("learning rate  (×1e-4)")
ax.set_title("四种常见 LR 调度")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# 右图：cosine 的构成（拆成三层）
ax = axes[1]
warm = [warmup_cosine(s) * 1e4 for s in steps[:WARMUP]]
ax.plot(range(WARMUP), warm, color="tab:orange", lw=2.5, label="warmup（线性上升）")

cos_steps = steps[WARMUP:]
progress = [(s - WARMUP) / (MAX_STEPS - WARMUP) for s in cos_steps]
cos_vals = [math.cos(math.pi * p) for p in progress]
factor = [(1 + c) / 2 for c in cos_vals]
lr_vals = [f * LR * 1e4 for f in factor]

ax.plot(cos_steps, lr_vals, color="tab:blue", lw=2.5, label="cosine 段")
ax2 = ax.twinx()
ax2.plot(cos_steps, cos_vals, color="tab:green", lw=1.3, ls="--", alpha=0.8)
ax2.set_ylabel("cos(π·progress)", color="tab:green", fontsize=10)
ax2.tick_params(axis="y", labelcolor="tab:green")
ax2.axhline(0, color="tab:green", lw=0.6, alpha=0.4)

ax.set_xlabel("step")
ax.set_ylabel("learning rate  (×1e-4)", color="tab:blue")
ax.set_title("cosine 段 = LR × (1 + cos(π·p)) / 2")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig("lr_schedule.png", dpi=140)
print("已保存 lr_schedule.png")

# 顺便打印几个关键点
print(f"\n{'step':>6} {'lr':>12}  说明")
for s in [0, 100, 199, 200, 1000, 1600, 2200, 2999]:
    note = {0: "warmup 起点", 200: "峰值", 1600: "降到一半", 2999: "接近 0"}.get(s, "")
    print(f"{s:>6} {warmup_cosine(s):>12.3e}  {note}")
