"""
画 98MB 语料这次完整训练（早停在 10800）的曲线，并对比 3000 步时的位置。

跑法：
    python plot_run3.py
输出：
    run3_curve.png
"""

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

h = torch.load("loss_history.pt")
steps = [int(x[0]) for x in h]
train = [float(x[1]) for x in h]
val = [float(x[2]) for x in h]
gap = [v - t for t, v in zip(train, val)]

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

# ---------------- 左：train / val ----------------
ax = axes[0]
ax.plot(steps, train, "-", lw=2, label="train")
ax.plot(steps, val, "-", lw=2, label="val")

best_i = val.index(min(val))
ax.plot(steps[best_i], val[best_i], "*", ms=16, color="red", zorder=5)
ax.annotate(f"best val {val[best_i]:.4f}\n@ step {steps[best_i]}",
            xy=(steps[best_i], val[best_i]),
            xytext=(steps[best_i] - 4300, val[best_i] + 0.55), fontsize=10, color="red",
            arrowprops=dict(arrowstyle="->", color="red"))

ax.axvline(3000, color="gray", ls=":", lw=1.2)
ax.text(3100, 4.6, "3000 步时\nval 1.65", fontsize=9, color="gray")

# 早停位置
ax.axvline(10800, color="purple", ls="--", lw=1.2, alpha=0.7)
ax.text(9600, 5.0, "早停\n(10800)", fontsize=9, color="purple")

ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_title("98MB 语料 · 10800 步（0.8 epoch）· 早停触发")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)

# ---------------- 右：gap ----------------
ax = axes[1]
ax.plot(steps, gap, "-", color="crimson", lw=2)
ax.fill_between(steps, gap, alpha=0.12, color="crimson")
ax.axvline(3000, color="gray", ls=":", lw=1.2)
ax.text(3100, 0.05, "3000 步", fontsize=9, color="gray")

# 标注三个阶段
ax.set_xlabel("step")
ax.set_ylabel("gap = val - train")
ax.set_title("泛化差距：前期涨，后期在 0.25 附近震荡")
ax.grid(alpha=0.3)

ax.annotate(f"最终 gap {gap[-1]:.3f}", xy=(steps[-1], gap[-1]),
            xytext=(steps[-1] - 4200, gap[-1] - 0.09), fontsize=10, color="crimson",
            arrowprops=dict(arrowstyle="->", color="crimson"))

plt.tight_layout()
plt.savefig("run3_curve.png", dpi=140)
print("已保存 run3_curve.png")

print(f"\n参数量 4.88M，语料 100M token（20.5 : 1 = Chinchilla 最优）")
print(f"跑到 10800 步 = {10800 * 8192 / 1e6:.1f}M token = {10800 * 8192 / 99_997_580:.2f} epoch")
print(f"best val {min(val):.4f} @ step {steps[best_i]}")
