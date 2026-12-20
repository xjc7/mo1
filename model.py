import numpy as np

# ====================== 参数 ======================
def canshu():
    return {
        'size': 50,
        'num_base_stations': 30,
        'num_particles': 120,
        'max_iterations': 100,
        'h_min': 100,
        'h_max': 500,
        'theta': np.radians(65),
    }

# ====================== 初始化基站 ======================
def init_base_station(height, position, cfg):
    theta = cfg['theta']
    radius = (height / 100) * np.tan(np.abs(theta))
    return {
        'height': height,
        'position': list(position),
        'radius': radius
    }

# ====================== 信号强度 ======================
def get_signal_strength(bs, x, y):
    distance_proj = np.sqrt((x - bs['position'][0])**2 + (y - bs['position'][1])**2)
    if distance_proj > bs['radius']:
        return 0

    distance = np.sqrt(distance_proj**2 + (bs['height'] / 100)**2)
    loss = 20 * np.log10(distance * 100) + 20 * np.log10(2.4) + 32.45
    Pr_dBm = 20 - loss

    if Pr_dBm < -80:
        return 0
    else:
        return 10 ** ((Pr_dBm - 30) / 10)

# ====================== 更新覆盖 ======================
def update_coverage(grid, coverage_grid, base_stations, size):
    grid.fill(1e-10)
    coverage_grid.fill(0)
    for i in range(size):
        for j in range(size):
            xc = i + 0.5
            yc = j + 0.5
            total = 1e-10
            for bs in base_stations:
                total += get_signal_strength(bs, xc, yc)
            grid[i, j] = total
            coverage_grid[i, j] = 1 if total > 1e-10 else 0

# ====================== 目标函数 ======================
def f1(size, coverage_grid):
    return np.sum(coverage_grid == 0) / (size ** 2)

def f2(size, grid, special_area):
    def mw2dbm(v):
        v = max(v, 1e-10)
        return 10 * np.log10(v)
    vals = [mw2dbm(grid[i, j]) for i, j in special_area]
    return np.std(vals) if vals else 999

def f3(size, grid, special_area):
    def mw2dbm(v):
        v = max(v, 1e-10)
        return 10 * np.log10(v)
    sa_set = set(special_area)
    vals = []
    for i in range(size):
        for j in range(size):
            if (i, j) not in sa_set and grid[i, j] > 1e-10:
                vals.append(mw2dbm(grid[i, j]))
    return np.std(vals) if vals else 999

def f4(base_stations, k1=0.01, k2=0.05):
    total = 0.0
    for bs in base_stations:
        x, y = bs['position']
        h = bs['height']
        total += k1 * np.sqrt(x ** 2 + y ** 2) + k2 * h
    return total

# ====================== 约束距离惩罚 ======================
def penalty_dist(bs_list, min_dist=10):
    viol = 0.0
    n = len(bs_list)
    for i in range(n):
        x1, y1, h1 = bs_list[i]['position'][0], bs_list[i]['position'][1], bs_list[i]['height']
        for j in range(i + 1, n):
            x2, y2, h2 = bs_list[j]['position'][0], bs_list[j]['position'][1], bs_list[j]['height']
            d = np.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (h1 - h2)**2)
            if d < min_dist:
                viol += (min_dist - d)
    return viol

# ====================== 归一化 ======================
def normalize(val, vmin, vmax, reverse=False, eps=1e-6):
    if abs(vmax - vmin) < eps:
        return 0.0
    if reverse:
        return (vmax - val) / (vmax - vmin)
    else:
        return (val - vmin) / (vmax - vmin)

# ====================== 适应度计算 ======================
def get_all_fitness(population_bs, cfg, special_area):
    all_objs = []
    pen_list = []
    for bs_list in population_bs:
        objs, pen = get_fitness(bs_list, cfg, special_area)
        all_objs.append(objs)
        pen_list.append(pen)
    all_objs = np.array(all_objs)
    pen_list = np.array(pen_list)

    f1min, f1max = all_objs[:, 0].min(), all_objs[:, 0].max()
    f2min, f2max = all_objs[:, 1].min(), all_objs[:, 1].max()
    f3min, f3max = all_objs[:, 2].min(), all_objs[:, 2].max()
    f4min, f4max = all_objs[:, 3].min(), all_objs[:, 3].max()

    fitness = []
    for idx, objs in enumerate(all_objs):
        f1v, f2v, f3v, f4v = objs
        n1 = normalize(f1v, f1min, f1max)
        n2 = normalize(f2v, f2min, f2max)
        n3 = normalize(f3v, f3min, f3max)
        n4 = normalize(f4v, f4min, f4max)
        F = n1 + n2 + n3 + n4

        if pen_list[idx] > 1e-6:
            F = 1e9
        fitness.append(F)
    return np.array(fitness)

def get_fitness(particle_bs, cfg, special_area):
    size = cfg['size']
    grid = np.zeros((size, size))
    cov = np.zeros((size, size))
    update_coverage(grid, cov, particle_bs, size)
    f1_val = f1(size, cov)
    f2_val = f2(size, grid, special_area)
    f3_val = f3(size, grid, special_area)
    f4_val = f4(particle_bs)
    pen_val = penalty_dist(particle_bs, min_dist=10)
    return [f1_val, f2_val, f3_val, f4_val], pen_val

# ====================== 指标计算 ======================
def calculate_coverage_and_uniformity(size, grid, coverage_grid, special_area, base_stations):
    total_cov = np.mean(coverage_grid)
    special_cov = np.mean([coverage_grid[i, j] for i, j in special_area]) if special_area else 0.0

    sa_set = set(special_area)
    general_list = []
    for i in range(size):
        for j in range(size):
            if (i, j) not in sa_set:
                general_list.append(coverage_grid[i, j])
    general_cov = np.mean(general_list) if general_list else 0.0

    f2_val = f2(size, grid, special_area)
    f3_val = f3(size, grid, special_area)
    total_power = f4(base_stations)

    return total_cov, special_cov, general_cov, f2_val, f3_val, total_power

# ====================== 内置特殊区域 ======================
def load_special_area():
    return [
    ]
