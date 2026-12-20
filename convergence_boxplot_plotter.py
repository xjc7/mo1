import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ========== 配置区 ==========
box_order = ["HCFEPSO","MPSO-1", "PSO-ATPS", "FHPSO", "MPSO-2",
             "SAPSO", "AFMPSO", "SPSO", "NSPSO", "PSO"]

box_colors = [
    '#1f77b4', '#d62728', '#9467bd', '#8c564b', '#e377c2',
    '#bcbd22', '#2ca02c', '#7f7f7f', '#17becf', '#ff7f0e'
]

raw_data = [
    [],      # HCFEPSO
    [],      # MPSO-1
    [],      # PSO-ATPS
    [],      # FHPSO
    [],      # MPSO-2
    [],      # SAPSO
    [],      # AFMPSO
    [],      # SPSO
    [],      # NSPSO
    [],      # PSO
]
# ============================

# 过滤掉空列表
box_data = []
box_labels = []
for label, arr in zip(box_order, raw_data):
    arr = np.asarray(arr, dtype=float)
    if len(arr) > 0:
        box_data.append(arr)
        box_labels.append(label)
        print(f"✅ {label} | 均值={np.mean(arr):.6f}, 标准差={np.std(arr):.6f}")

# ========== 绘制箱型图 ==========
plt.figure(figsize=(12, 6.5), dpi=150)

bp = plt.boxplot(
    box_data,
    labels=box_labels,
    patch_artist=True,
    showmeans=True,
    meanprops={
        "marker": "D",
        "markerfacecolor": "white",
        "markeredgecolor": "black",
        "markersize": 5
    },
    medianprops={
        "color": "black",
        "linewidth": 1.5
    },
    whiskerprops={"linewidth": 1.2},
    capprops={"linewidth": 1.2},
    flierprops={
        "marker": "o",
        "markerfacecolor": "red",
        "markersize": 4,
        "alpha": 0.6
    }
)

for patch, color in zip(bp['boxes'], box_colors[:len(box_data)]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

plt.title("Final Fitness Distribution (20 Runs)", fontsize=14, pad=14)
plt.xlabel("Algorithm", fontsize=12)
plt.ylabel("Final Best Fitness", fontsize=12)
plt.grid(True, axis='y', linestyle="--", alpha=0.55)
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("final_fitness_box.png", dpi=200, bbox_inches="tight")
print("\n✅ 箱型图保存：final_fitness_box.png")
