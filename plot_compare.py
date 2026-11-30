"""
对比两次训练：4.4MB（过拟合）vs 98MB（欠训练）

跑法：
    python plot_compare.py
输出：
    compare_curve.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SMALL = [  # (step, train, val)  4.4MB, 3000步 = 5.4 epoch
    (0, 5.1357, 5.1403), (200, 2.4931, 2.5392), (400, 2.3397, 2.3851),
    (600, 2.1085, 2.1805), (800, 1.8892, 2.0062), (1000, 1.7596, 1.8667),
    (1200, 1.6572, 1.7697), (1400, 1.5641, 1.6821), (1600, 1.4941, 1.6517),
    (1800, 1.4561, 1.6079), (2000, 1.4326, 1.5899), (2200, 1.4057, 1.5677),
    (2400, 1.3857, 1.5551), (2600, 1.3796, 1.5488), (2800, 1.3807, 1.5278),
    (2999, 1.3738, 1.5295),
]

BIG = [    # (step, train, val)  98MB, 3000步 = 0.25 epoch
    (0, 5.2633, 5.2692), (200, 2.5905, 2.6109), (400, 2.3841, 2.4023),
    (600, 2.2044, 2.2509), (800, 2.0244, 2.0772), (1000, 1.8589, 1.9776),
    (1200, 1.7816, 1.8964), (1400, 1.6912, 1.8461), (1600, 1.5969, 1.7778),
    (1800, 1.5381, 1.7496), (2000, 1.5203, 1.7228), (2200, 1.4929, 1.6710),
    (2400, 1.4997, 1.6661), (2600, 1.4529, 1.6603), (2800, 1.4316, 1.6593),
    (2999, 1.4567, 1.6505),
]


def unpack(d):
    return [x[0] for x in d], [x[1] for x in d], [x[2] for x in d], [x[2] - x[1] for x in d]


s_step, s_tr, s_va, s_gap = unpack(SMALL)
b_step, b_tr, b_va, b_gap = unpack(BIG)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

# ---------------- 左：val 对比 ----------------
ax = axes[0]
ax.plot(s_step, s_va, "s-", color="tab:orange", lw=2, ms=4.5, label="4.4MB · 5.4 epoch · 过拟合")
ax.plot(b_step, b_va, "o-", color="tab:blue", lw=2, ms=4.5, label="98MB · 0.25 epoch · 欠训练")
ax.axhline(1.5, color="gray", ls=":", lw=1)
ax.text(100, 1.53, "W2 目标 1.5", fontsize=9, color="gray")

# 标注关键差异
ax.annotate("这里见底了\n之后回升", xy=(2800, 1.5278), xytext=(1900, 1.75),
            fontsize=9, color="tab:orange",
            arrowprops=dict(arrowstyle="->", color="tab:orange"))
ax.annotate("还在往下走\n没有见底", xy=(2999, 1.6505), xytext=(2300, 1.90),
            fontsize=9, color="tab:blue",
            arrowprops=dict(arrowstyle="->", color="tab:blue"))

ax.set_xlabel("step")
ax.set_ylabel("val loss")
ax.set_title("val loss：同样 3000 步，哪个更好？")
ax.legend(loc="upper right", fontsize=9)
ax.grid(alpha=0.3)

# ---------------- 右：gap 对比 ----------------
ax = axes[1]
ax.plot(s_step, s_gap, "s-", color="tab:orange", lw=2, ms=4.5, label="4.4MB（过拟合）")
ax.plot(b_step, b_gap, "o-", color="tab:blue", lw=2, ms=4.5, label="98MB（欠训练）")
ax.set_xlabel("step")
ax.set_ylabel("gap = val - train")
ax.set_title("泛化差距：两次的 gap 都不小，但原因完全不同")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)

ax.set_ylim(-0.01, 0.27)
ax.text(2960, 0.245, "4.4MB: 涨到 0.17 后走平", fontsize=9, color="tab:orange", ha="right", va="top")
ax.text(2960, 0.055, "98MB: 涨得更快、更高\n但 val 仍在降 → 是「没学完」不是「背完了」",
        fontsize=9, color="tab:blue", ha="right", va="bottom")

plt.tight_layout()
plt.savefig("compare_curve.png", dpi=140)
print("已保存 compare_curve.png")

print(f"\n{'':>16}{'val@3000':>12}{'gap@3000':>12}{'3000步=epoch':>14}")
print("-" * 56)
print(f"{'4.4MB':>16}{s_va[-1]:>12.4f}{s_gap[-1]:>12.4f}{'5.4':>14}")
print(f"{'98MB':>16}{b_va[-1]:>12.4f}{b_gap[-1]:>12.4f}{'0.25':>14}")
print()
print(f"4.4MB 最后 3 个 val: {[round(v,4) for v in s_va[-3:]]}  <- 2800 见底后回升")
print(f"98MB  最后 3 个 val: {[round(v,4) for v in b_va[-3:]]}  <- 一路降")
