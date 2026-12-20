import numpy as np

# ========== 1. 数据区：每个算法20次实验的原始指标 ==========
raw_data = {
    "HCFEPSO":  {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "MPSO-1":   {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "MPSO-2":   {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "PSO-ATPS": {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "FHPSO":    {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "SAPSO":    {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "AFMPSO":   {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "SPSO":     {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "NSPSO":    {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
    "PSO":      {"Best_Fitness": [], "Total_Power(W)": [], "Total_Coverage(%)": [],
                 "Special_Coverage(%)": [], "General_Coverage(%)": [],
                 "Special_Uniformity(dB)": [], "General_Uniformity(dB)": [], "Runtime(s)": []},
}

table_order = ["HCFEPSO", "MPSO-1", "MPSO-2", "PSO-ATPS", "FHPSO",
               "SAPSO", "AFMPSO", "SPSO", "NSPSO", "PSO"]

metric_config = [
    {"col": "Best_Fitness",           "name": "Best fitness",     "decimals": 6},
    {"col": "Total_Power(W)",         "name": "Total power (W)",  "decimals": 2},
    {"col": "Total_Coverage(%)",      "name": "Total coverage (%)",     "decimals": 2},
    {"col": "Special_Coverage(%)",    "name": "Special coverage (%)",   "decimals": 2},
    {"col": "General_Coverage(%)",    "name": "General coverage (%)",   "decimals": 2},
    {"col": "Special_Uniformity(dB)", "name": "Special uniformity (dB)", "decimals": 3},
    {"col": "General_Uniformity(dB)", "name": "General uniformity (dB)", "decimals": 3},
    {"col": "Runtime(s)",             "name": "Runtime (s)",      "decimals": 2},
]


# ========== 2. 统计计算 ==========
def calc_stats(vals, decimals):
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return None, None
    return round(float(np.mean(arr)), decimals), round(float(np.std(arr, ddof=1)), decimals)


results = {}
for alg in table_order:
    if alg not in raw_data:
        continue
    results[alg] = {}
    for m in metric_config:
        mean_v, std_v = calc_stats(raw_data[alg][m["col"]], m["decimals"])
        if mean_v is None:
            continue
        fmt = f"{{:.{m['decimals']}f}}"
        results[alg][m["name"]] = (mean_v, std_v,
                                   f"{fmt.format(mean_v)} ± {fmt.format(std_v)}")


# ========== 3. 控制台表格 ==========
header = ["Algorithm"] + [m["name"] for m in metric_config]
print("| " + " | ".join(header) + " |")
print("|" + "---|" * len(header))
for alg in table_order:
    if alg not in results:
        continue
    cells = [alg]
    for m in metric_config:
        v = results[alg].get(m["name"])
        cells.append(v[2] if v else "-")
    print("| " + " | ".join(cells) + " |")


# ========== 4. LaTeX 三线表 ==========
def to_latex(results, table_order, metric_config):
    short = ["F", "P", "C_{tot}", "C_{sp}", "C_{gen}",
             "U_{sp}", "U_{gen}", "T"]
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Statistical comparison of the ten algorithms "
                 r"(mean $\pm$ standard deviation over 20 independent runs).}")
    lines.append(r"\label{tab:metrics}")
    lines.append(r"\begin{tabular}{l" + "c" * len(short) + "}")
    lines.append(r"\hline")
    lines.append("Algorithm & " + " & ".join(f"${s}$" for s in short) + r" \\")
    lines.append(r"\hline")
    for alg in table_order:
        if alg not in results:
            continue
        cells = [alg.replace("-", "-")]
        for m in metric_config:
            v = results[alg].get(m["name"])
            cells.append(f"${v[0]:.{m['decimals']}f} \\pm {v[1]:.{m['decimals']}f}$" if v else "-")
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


print("\n" + to_latex(results, table_order, metric_config))
