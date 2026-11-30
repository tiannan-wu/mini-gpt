"""
画训练 loss 曲线（W2 小语料那一次的结果）

跑法：
    python plot_loss.py
输出：
    loss_curve.png

数据来源：2026-11-30 的那次运行（4.4MB 语料，3000 步，C=256 L=6 H=8）
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# (step, train, val)
DATA = [
    (0,    5.1357, 5.1403),
    (200,  2.4931, 2.5392),
    (400,  2.3397, 2.3851),
    (600,  2.1085, 2.1805),
    (800,  1.8892, 2.0062),
    (1000, 1.7596, 1.8667),
    (1200, 1.6572, 1.7697),
    (1400, 1.5641, 1.6821),
    (1600, 1.4941, 1.6517),
    (1800, 1.4561, 1.6079),
    (2000, 1.4326, 1.5899),
    (2200, 1.4057, 1.5677),
    (2400, 1.3857, 1.5551),
    (2600, 1.3796, 1.5488),
    (2800, 1.3807, 1.5278),
    (2999, 1.3738, 1.5295),
]

steps = [d[0] for d in DATA]
train = [d[1] for d in DATA]
val = [d[2] for d in DATA]
gap = [v - t for t, v in zip(train, val)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# ---------------- 左图：train / val ----------------
ax = axes[0]
ax.plot(steps, train, "o-", lw=2, ms=4, label="train")
ax.plot(steps, val, "s-", lw=2, ms=4, label="val")
ax.axhline(1.5, color="gray", ls=":", lw=1)
ax.text(60, 1.53, "W2 目标 1.5", fontsize=9, color="gray")
ax.axvline(200, color="orange", ls="--", lw=1, alpha=0.7)
ax.text(220, 4.6, "warmup 结束\n(step 200)", fontsize=9, color="orange")

# 标注最终值
ax.annotate(f"train {train[-1]:.3f}", xy=(steps[-1], train[-1]),
            xytext=(2300, 1.15), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="C0"))
ax.annotate(f"val {val[-1]:.3f}", xy=(steps[-1], val[-1]),
            xytext=(2300, 1.75), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="C1"))

ax.set_xlabel("step")
ax.set_ylabel("loss（交叉熵，越低越好）")
ax.set_title("4.4MB 语料 · 3000 步 · 4.88M 参数")
ax.legend()
ax.grid(alpha=0.3)

# ---------------- 右图：gap ----------------
ax = axes[1]
ax.plot(steps, gap, "^-", color="crimson", lw=2, ms=5)
ax.fill_between(steps, gap, alpha=0.15, color="crimson")
ax.set_xlabel("step")
ax.set_ylabel("gap = val - train")
ax.set_title("泛化差距：gap 越大 = 越过拟合")
ax.grid(alpha=0.3)

# 分阶段标注
ax.axvspan(0, 600, alpha=0.08, color="green")
ax.axvspan(600, 2400, alpha=0.08, color="orange")
ax.axvspan(2400, 3000, alpha=0.08, color="red")
ax.text(200, max(gap) * 0.15, "健康期\ngap<0.08", fontsize=9, ha="center", color="green")
ax.text(1500, max(gap) * 0.55, "开始背语料", fontsize=9, ha="center", color="darkorange")
ax.text(2700, max(gap) * 0.15, "已饱和", fontsize=9, ha="center", color="red")

ax.annotate(f"最终 gap = {gap[-1]:.3f}", xy=(steps[-1], gap[-1]),
            xytext=(2000, gap[-1] * 0.45), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="crimson"))

plt.tight_layout()
plt.savefig("loss_curve.png", dpi=140)
print("已保存 loss_curve.png")

# 打印关键阶段的速度
print(f"\n{'阶段':>14} {'loss 降幅':>10} {'每 200 步降幅':>14}")
print("-" * 44)
for (s1, t1, _), (s2, t2, _) in zip(DATA, DATA[1:]):
    if s1 in (0, 200, 600, 1600, 2400, 2800):
        n = (s2 - s1) / 200
        print(f"step {s1:>4}→{s2:<4} {t1-t2:>10.4f} {(t1-t2)/n:>14.4f}")
