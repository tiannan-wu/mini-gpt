"""
画 PR 曲线（Precision-Recall curve）

场景：新闻筛选（有用 vs 没用）—— 就是你妈那个需求的二分类版本

为什么用这个场景：
    1000 条新闻里只有 50 条"有用"（正样本只占 5%）
    这种**类别极不平衡**的数据，accuracy 会骗人（全判"没用"也有 95% 准确）
    PR 曲线才是对的指标

跑法：
    python plot_pr.py
输出：
    pr_curve.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(0)

# ---------------- 造数据 ----------------
N, N_POS = 1000, 50          # 1000 条新闻，50 条真的有用
n_neg = N - N_POS

# 模型打分：正样本分数偏高，负样本偏低（有重叠 = 不完美）
scores_pos = rng.beta(5, 3, N_POS)      # 集中在 0.6 附近
scores_neg = rng.beta(2, 5, n_neg)      # 集中在 0.3 附近

y_true = np.r_[np.ones(N_POS), np.zeros(n_neg)]
scores = np.r_[scores_pos, scores_neg]

# 打乱顺序（打分高的不一定排前面）
perm = rng.permutation(N)
y_true, scores = y_true[perm], scores[perm]


# ---------------- 算 PR 曲线 ----------------
def pr_curve(y_true, scores):
    order = np.argsort(-scores)          # 按分数降序
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / (tp + fp)
    recall = tp / tp[-1]                 # tp[-1] = 全部正样本数
    return precision, recall, order


precision, recall, order = pr_curve(y_true, scores)

# AP = PR 曲线下面积（用梯形法，注意 recall 是降序，要反一下）
ap = np.trapezoid(precision, recall)      # recall 本身是升序，不用反转

# 随机猜的基线 = 正样本比例
baseline = N_POS / N

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

# 左图：PR 曲线
ax = axes[0]
ax.plot(recall, precision, lw=2.2, label=f"模型 (AP = {ap:.3f})")
ax.axhline(baseline, color="gray", ls="--", lw=1.2,
           label=f"随机猜 (={baseline:.2f})")
ax.fill_between(recall, precision, baseline, alpha=0.15)

# 标三个工作点（对应"只看 top-K 条"）
for k in [20, 50, 100]:
    p, r = precision[k - 1], recall[k - 1]
    ax.plot(r, p, "o", ms=8, color="crimson", zorder=5)
    ax.annotate(f"top-{k}\nP={p:.2f} R={r:.2f}",
                xy=(r, p), xytext=(r - 0.02, p + 0.13),
                fontsize=8.5, color="crimson", ha="center",
                arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8))

ax.set_xlabel("Recall（召回率）= 找出了多少真正有用的")
ax.set_ylabel("Precision（精确率）= 推荐里有多少真的有用")
ax.set_title("PR 曲线：1000 条新闻，50 条有用（5%）")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
ax.legend(loc="lower left", fontsize=9)
ax.grid(alpha=0.3)

# 右图：同一个模型，分数分布
ax = axes[1]
bins = np.linspace(0, 1, 21)
ax.hist(scores_neg, bins=bins, alpha=0.6, label=f"没用 ({n_neg} 条)", color="tab:gray")
ax.hist(scores_pos, bins=bins, alpha=0.75, label=f"有用 ({N_POS} 条)", color="tab:orange")
ax.axvline(0.5, color="crimson", ls="--", lw=1.3)
ax.text(0.52, ax.get_ylim()[1] * 0.9, "阈值 0.5", color="crimson", fontsize=9)

ax.set_xlabel("模型打分")
ax.set_ylabel("条数")
ax.set_title("分数分布：两类有重叠，所以 PR 曲线不到 1.0")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("pr_curve.png", dpi=140)
print("已保存 pr_curve.png")

# ---------------- 打印数字 ----------------
print(f"\n数据：{N} 条新闻，{N_POS} 条真有用（{baseline:.1%}）")
print(f"随机猜的 AP 基线 = {baseline:.3f}")
print(f"模型的 AP        = {ap:.3f}")
print()
print(f"{'只看 top-K':>10}{'Precision':>12}{'Recall':>10}{'推荐里真有用':>14}")
print("-" * 48)
for k in [10, 20, 50, 100, 200]:
    p, r = precision[k - 1], recall[k - 1]
    print(f"{k:>10}{p:>12.3f}{r:>10.3f}{int(p*k):>14}")

print()
print('注意：')
print("  top-10  Precision 高、Recall 低 → 推荐很准，但漏掉很多")
print("  top-200 Precision 低、Recall 高 → 覆盖多，但混进很多没用的")
print("  选哪个取决于「你妈愿意翻几条」")
