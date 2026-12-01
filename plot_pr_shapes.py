"""
三种分数分布 -> 三种 PR 曲线

回答问题：为什么不用正态分布？形状重要吗？

结论预告：
    Beta 和正态（clip 到 [0,1]）给出的 AP 几乎一样
    -> 形状不重要
    真正决定 AP 的是【两类分布的重叠程度】
    -> 重叠多 = AP 低 = 模型差

跑法：python plot_pr_shapes.py
输出：pr_shapes.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(0)
N_POS, N_NEG = 50, 950


def ap_score(y_true, scores):
    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return np.trapezoid(precision, recall), precision, recall


def build(scores_pos, scores_neg):
    y = np.r_[np.ones(N_POS), np.zeros(N_NEG)]
    s = np.r_[scores_pos, scores_neg]
    p = rng.permutation(len(y))
    return y[p], s[p]


# ---------------- 三种场景 ----------------
def beta_params(mean, sd):
    """由均值和标准差反推 Beta(a, b) 的参数（矩匹配）"""
    var = sd ** 2
    s = mean * (1 - mean) / var - 1
    return mean * s, (1 - mean) * s


# 让两组分布【均值 0.65 / 0.30，标准差 0.15 完全一致】，
# 这样唯一变量就是「分布形状」
a_p, b_p = beta_params(0.65, 0.15)
a_n, b_n = beta_params(0.30, 0.15)

scenarios = [
    (
        f"A. Beta (a={a_p:.1f},b={b_p:.1f}) / ({a_n:.1f},{b_n:.1f})",
        rng.beta(a_p, b_p, N_POS),
        rng.beta(a_n, b_n, N_NEG),
        "有界，符合概率语义",
    ),
    (
        "B. 正态 N(0.65,0.15) / N(0.30,0.15)",
        np.clip(rng.normal(0.65, 0.15, N_POS), 0, 1),
        np.clip(rng.normal(0.30, 0.15, N_NEG), 0, 1),
        "均值方差和 A 相同，只有形状不同",
    ),
    (
        "C. 高度重叠 Beta(3,3) / Beta(3,3)",
        rng.beta(3, 3, N_POS),
        rng.beta(3, 3, N_NEG),
        "两类完全重叠 -> 分不开",
    ),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))

for col, (title, sp, sn, note) in enumerate(scenarios):
    y, s = build(sp, sn)
    ap, prec, rec = ap_score(y, s)

    # 上面：分数分布
    ax = axes[0, col]
    bins = np.linspace(0, 1, 21)
    ax.hist(sn, bins=bins, alpha=0.6, color="tab:gray", label="没用")
    ax.hist(sp, bins=bins, alpha=0.75, color="tab:orange", label="有用")
    ax.set_title(f"{title}\n{note}", fontsize=10)
    ax.set_xlabel("模型打分")
    ax.set_ylabel("条数")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 下面：PR 曲线
    ax = axes[1, col]
    ax.plot(rec, prec, lw=2.2, color="tab:blue")
    ax.axhline(N_POS / (N_POS + N_NEG), color="gray", ls="--", lw=1)
    ax.fill_between(rec, prec, N_POS / (N_POS + N_NEG), alpha=0.15, color="tab:blue")
    ax.set_title(f"AP = {ap:.3f}", fontsize=11)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("pr_shapes.png", dpi=135)
print("已保存 pr_shapes.png\n")

print(f"{'场景':>26}{'AP':>10}   说明")
print("-" * 62)
for title, sp, sn, note in scenarios:
    y, s = build(sp, sn)
    ap, _, _ = ap_score(y, s)
    print(f"{title:>26}{ap:>10.3f}   {note}")
print()
print("结论：A 和 B 的 AP 接近 -> 分布形状不重要")
print("      C 的 AP 掉到基线附近 -> 重叠才是决定因素")
