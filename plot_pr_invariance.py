"""
PR 曲线对【单调变换】不变 —— 可视化

一张图说清：
    左：同一份数据，分数做三种单调变换 -> 分布形状完全不同
    右：三者的 PR 曲线【完全重合】，AP 一模一样

结论：AP 只依赖排序，不依赖分数形状。

跑法：python plot_pr_invariance.py
输出：pr_invariance.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(0)
N_POS, N_NEG = 50, 950

y = np.r_[np.ones(N_POS), np.zeros(N_NEG)]
s = np.r_[rng.beta(5, 3, N_POS), rng.beta(2, 5, N_NEG)]
perm = rng.permutation(len(y))
y, s = y[perm], s[perm]


def pr(y, s):
    o = np.argsort(-s)
    yy = y[o]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    prec = tp / (tp + fp)
    rec = tp / tp[-1]
    return prec, rec, np.trapezoid(prec, rec)


transforms = [
    ("原始分数 $s$", s, "tab:blue"),
    ("$s^{0.5}$（开根号）", s ** 0.5, "tab:orange"),
    ("$s^{3}$（立方）", s ** 3, "tab:green"),
]

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

# -------- 左：三种变换后的分布（形状完全不同）--------
ax = axes[0]
bins = np.linspace(0, 1, 31)
for name, v, c in transforms:
    ax.hist(v, bins=bins, histtype="step", lw=2.2, color=c, label=name)
ax.set_xlabel("分数")
ax.set_ylabel("条数")
ax.set_title("同一份数据，三种单调变换\n（分布形状完全不同）")
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

# -------- 右：三条 PR 曲线完全重合 --------
ax = axes[1]
for name, v, c in transforms:
    prec, rec, ap = pr(y, v)
    ax.plot(rec, prec, lw=2.4, color=c, label=f"{name}   AP={ap:.6f}", alpha=0.85)
ax.axhline(N_POS / (N_POS + N_NEG), color="gray", ls="--", lw=1)
ax.text(0.55, 0.09, "随机猜基线 = 0.05", fontsize=9, color="gray")

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("三条 PR 曲线完全重合 → AP 一模一样\n（只关心排序，不关心分数数值）")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=9, loc="upper right")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("pr_invariance.png", dpi=140)
print("已保存 pr_invariance.png\n")

for name, v, _ in transforms:
    _, _, ap = pr(y, v)
    print(f"  {name:>22}   AP = {ap:.6f}")
