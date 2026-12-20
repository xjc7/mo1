import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ========== 配置区 ==========
particle_num = 120

style_dict = {
    "MPSO-1":   {"c":"#1f77b4", "m":"s", "lw":1.8, "ms":7},
    "MPSO-2":   {"c":"#1f77b4", "m":"o", "lw":1.8, "ms":7},
    "PSO-ATPS": {"c":"#d62728", "m":"v", "lw":1.8, "ms":7},
    "FHPSO":    {"c":"#9467bd", "m":"<", "lw":1.8, "ms":7},
    "HCFEPSO":  {"c":"#8c564b", "m":">", "lw":1.8, "ms":7},
    "SAPSO":    {"c":"#e377c2", "m":"p", "lw":1.8, "ms":7},
    "AFMPSO":   {"c":"#bcbd22", "m":"D", "lw":1.9, "ms":7},
    "SPSO":     {"c":"#2ca02c", "m":"^", "lw":1.9, "ms":7},
    "NSPSO":    {"c":"#17becf", "m":"h", "lw":2.0, "ms":7.2},
    "PSO":      {"c":"#ff7f0e", "m":"*", "lw":2.0, "ms":8},
}

plot_order = ["HCFEPSO","MPSO-1", "MPSO-2", "PSO-ATPS", "FHPSO" ,
              "SAPSO", "AFMPSO", "SPSO", "NSPSO", "PSO"]
marker_every = 5

# 填入算法的评估次数 x 和平均适应度 y
alg_data = {
    "HCFEPSO":  {"x": np.array([]), "y": np.array([])},
    "MPSO-1":   {"x": np.array([]), "y": np.array([])},
    "MPSO-2":   {"x": np.array([]), "y": np.array([])},
    "PSO-ATPS": {"x": np.array([]), "y": np.array([])},
    "FHPSO":    {"x": np.array([]), "y": np.array([])},
    "SAPSO":    {"x": np.array([]), "y": np.array([])},
    "AFMPSO":   {"x": np.array([]), "y": np.array([])},
    "SPSO":     {"x": np.array([]), "y": np.array([])},
    "NSPSO":    {"x": np.array([]), "y": np.array([])},
    "PSO":      {"x": np.array([]), "y": np.array([])},
}
# ======================================================================

plt.figure(figsize=(12, 6.5), dpi=150)
max_eval = 0

for name in alg_data:
    x = alg_data[name]["x"]
    if len(x) > 0 and x[-1] > max_eval:
        max_eval = x[-1]

for alg_name in plot_order:
    if alg_name not in alg_data:
        print(f"⚠️ 绘图跳过：{alg_name} 无数据")
        continue
    x = alg_data[alg_name]["x"]
    y = alg_data[alg_name]["y"]
    if len(x) == 0 or len(y) == 0:
        print(f"⚠️ {alg_name} 数据为空，跳过")
        continue
    cfg = style_dict[alg_name]
    plt.plot(
        x, y,
        color=cfg["c"],
        marker=cfg["m"],
        linestyle="-",
        linewidth=cfg["lw"],
        markersize=cfg["ms"],
        markevery=marker_every,
        label=alg_name,
        alpha=0.92
    )

plt.title("Fitness Convergence vs Evaluation Times", fontsize=14, pad=14)
plt.xlabel("Evaluation Times ", fontsize=12)
plt.ylabel("Average Best Fitness", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.55)
plt.ylim(0.25, 1.15)
plt.xlim(0, max_eval)
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9.5)
plt.tight_layout()

plt.savefig("适应度收敛曲线.png", dpi=200, bbox_inches="tight")
print("✅绘图完成，保存：适应度收敛曲线.png")
