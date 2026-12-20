import numpy as np
from pathlib import Path
import sys
import random

script_dir = Path(__file__).resolve().parent
root_dir = script_dir.parent.parent
sys.path.append(str(root_dir))

from model import canshu, get_all_fitness, get_fitness, load_special_area

# ====================== 超参 ======================
COMMUNICATION_ROUND_N = 20
CLIENT_PER_GROUP = 3
PARTICLE_PER_CLIENT = 40

W_START = 0.9
W_END = 0.4
C1 = 2.0
C2 = 2.0
C3 = 1.7
C4 = 0.8
V_MAX = np.array([3, 3, 15])


class MPSOClient:
    def __init__(self, cfg, client_id, sub_seed):
        self.cfg = cfg
        self.client_id = client_id
        self.num_bs = cfg['num_base_stations']
        self.num_particles = PARTICLE_PER_CLIENT
        self.size = cfg['size']
        self.h_min = cfg['h_min']
        self.h_max = cfg['h_max']
        self.special_area = [tuple(p) for p in load_special_area()]
        self.rng = np.random.default_rng(sub_seed)

        self.x = self.rng.uniform(
            [0, 0, self.h_min],
            [self.size - 1, self.size - 1, self.h_max],
            (self.num_particles, self.num_bs, 3)
        )
        self.v = np.zeros_like(self.x)

        self.pbest = self.x.copy()
        self.pbest_fit = np.full(self.num_particles, np.inf)
        self.gbest_local = None
        self.gbest_local_fit = np.inf
        self.raw_obj_pop = None
        self.guide_elite_particle = None

        self.pbest_fit = self.calc_all_fitness().copy()
        min_idx = np.argmin(self.pbest_fit)
        self.gbest_local_fit = self.pbest_fit[min_idx]
        self.gbest_local = self.pbest[min_idx].copy()

    def to_bs(self, x_arr):
        return [{"position": (x_, y_), "height": h} for x_, y_, h in x_arr]

    def calc_all_fitness(self):
        pop_bs = [self.to_bs(p) for p in self.x]
        fit = get_all_fitness(pop_bs, self.cfg, self.special_area)
        obj_list = []
        for bs in pop_bs:
            obj_vec, _ = get_fitness(bs, self.cfg, self.special_area)
            obj_list.append(obj_vec)
        self.raw_obj_pop = np.array(obj_list)
        return np.array(fit)

    def get_all_raw_objectives(self):
        raw_data = []
        if self.raw_obj_pop is None:
            return raw_data
        for idx in range(self.num_particles):
            raw_data.append({
                "particle_x": self.x[idx].copy(),
                "obj": self.raw_obj_pop[idx].copy()
            })
        return raw_data

    def matrix_pso_update(self, global_best_particle):
        w = W_START - (W_START - W_END) * (self.current_local_iter / self.max_local_iter)
        r1 = self.rng.random((self.num_particles, self.num_bs, 3))
        r2 = self.rng.random((self.num_particles, self.num_bs, 3))
        r3 = self.rng.random((self.num_particles, self.num_bs, 3))
        r4 = self.rng.random((self.num_particles, self.num_bs, 3))

        v_update = w * self.v
        v_update += C1 * r1 * (self.pbest - self.x)
        v_update += C2 * r2 * (self.gbest_local[None, :, :] - self.x)
        if global_best_particle is not None:
            v_update += C3 * r3 * (global_best_particle[None, :, :] - self.x)
        if self.guide_elite_particle is not None:
            v_update += C4 * r4 * (self.guide_elite_particle[None, :, :] - self.x)

        v_update = np.clip(v_update, -V_MAX[None, None, :], V_MAX[None, None, :])
        self.v = v_update
        self.x += self.v

        self.x[..., 0] = np.clip(self.x[..., 0], 0, self.size - 1)
        self.x[..., 1] = np.clip(self.x[..., 1], 0, self.size - 1)
        self.x[..., 2] = np.clip(self.x[..., 2], self.h_min, self.h_max)

        fit = self.calc_all_fitness()
        better_mask = fit < self.pbest_fit
        self.pbest[better_mask] = self.x[better_mask].copy()
        self.pbest_fit[better_mask] = fit[better_mask]

        min_fit_idx = np.argmin(self.pbest_fit)
        current_min_fit = self.pbest_fit[min_fit_idx]
        if current_min_fit < self.gbest_local_fit:
            self.gbest_local_fit = current_min_fit
            self.gbest_local = self.pbest[min_fit_idx].copy()
        return fit

    def run_local_iter(self, local_iters, global_best_particle):
        self.max_local_iter = local_iters
        min_idx = np.argmin(self.pbest_fit)
        self.gbest_local = self.pbest[min_idx].copy()
        self.gbest_local_fit = self.pbest_fit[min_idx]
        for self.current_local_iter in range(local_iters):
            self.matrix_pso_update(global_best_particle)
        return (self.client_id, self.gbest_local_fit,
                self.gbest_local, self.raw_obj_pop.copy(), self.x.copy(),
                self.pbest.copy(), self.pbest_fit.copy(), self.guide_elite_particle)


class HCFEPSOServer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.clients = []
        self.guide_elite_map = dict()

    def add_client(self, client: MPSOClient):
        self.clients.append(client)

    def aggregate_info(self, all_client_raw_data, global_obj_min, global_obj_max):
        self.guide_elite_map.clear()
        for cli in self.clients:
            cid = cli.client_id
            particle_list = all_client_raw_data[cid]
            best_F = float("inf")
            best_p = None
            for item in particle_list:
                obj = item["obj"]
                px = item["particle_x"]
                n1 = (obj[0] - global_obj_min[0]) / (global_obj_max[0] - global_obj_min[0] + 1e-10)
                n2 = (obj[1] - global_obj_min[1]) / (global_obj_max[1] - global_obj_min[1] + 1e-10)
                n3 = (obj[2] - global_obj_min[2]) / (global_obj_max[2] - global_obj_min[2] + 1e-10)
                n4 = (obj[3] - global_obj_min[3]) / (global_obj_max[3] - global_obj_min[3] + 1e-10)
                F = n1 + n2 + n3 + n4
                if F < best_F:
                    best_F = F
                    best_p = px.copy()
            self.guide_elite_map[cid] = best_p


def run_hcfepso(cfg, exp_seed=0):
    random.seed(exp_seed)
    main_ss = np.random.SeedSequence(exp_seed)
    total_client = CLIENT_PER_GROUP
    client_seeds = main_ss.spawn(total_client)

    max_global_iter = cfg['max_iterations']
    server0 = HCFEPSOServer(cfg)
    all_clients = []
    cid2client = {}
    for cid in range(total_client):
        cli = MPSOClient(cfg, cid, client_seeds[cid])
        server0.add_client(cli)
        all_clients.append(cli)
        cid2client[cid] = cli

    def norm(val, vmin, vmax, eps=1e-10):
        delta = vmax - vmin
        if abs(delta) < eps:
            return 0.5
        return (val - vmin) / delta

    init_all_obj = []
    for cli in all_clients:
        for item in cli.get_all_raw_objectives():
            init_all_obj.append(item["obj"])
    init_all_obj = np.array(init_all_obj)
    frozen_norm_min = np.min(init_all_obj, axis=0)
    frozen_norm_max = np.max(init_all_obj, axis=0)

    init_best_F = float("inf")
    init_best_p = None
    for cli in all_clients:
        for item in cli.get_all_raw_objectives():
            obj = item["obj"]
            px = item["particle_x"]
            n1 = norm(obj[0], frozen_norm_min[0], frozen_norm_max[0])
            n2 = norm(obj[1], frozen_norm_min[1], frozen_norm_max[1])
            n3 = norm(obj[2], frozen_norm_min[2], frozen_norm_max[2])
            n4 = norm(obj[3], frozen_norm_min[3], frozen_norm_max[3])
            F = n1 + n2 + n3 + n4
            if F < init_best_F:
                init_best_F = F
                init_best_p = px.copy()

    global_best_particle = init_best_p.copy()
    global_best_fit = init_best_F
    history = []

    for global_it in range(max_global_iter):
        feed_particle = global_best_particle
        for c in all_clients:
            _, fit, gbest_p, raw_obj_pop, pop_x, pbest_mat, pbest_fit_arr, guide_elite = c.run_local_iter(1, feed_particle)
            c.gbest_local_fit = fit
            c.gbest_local = gbest_p
            c.raw_obj_pop = raw_obj_pop
            c.x = pop_x
            c.pbest = pbest_mat
            c.pbest_fit = pbest_fit_arr

        all_obj_this_iter = []
        all_particle_this_iter = []
        client_raw_dict = dict()
        for cli in all_clients:
            raw_list = cli.get_all_raw_objectives()
            client_raw_dict[cli.client_id] = raw_list
            for item in raw_list:
                all_obj_this_iter.append(item["obj"])
                all_particle_this_iter.append(item["particle_x"])
        all_obj_this_iter = np.array(all_obj_this_iter)
        cur_global_min = np.min(all_obj_this_iter, axis=0)
        cur_global_max = np.max(all_obj_this_iter, axis=0)

        trigger_comm = (global_it % COMMUNICATION_ROUND_N == 0)
        if trigger_comm:
            frozen_norm_min = cur_global_min.copy()
            frozen_norm_max = cur_global_max.copy()
            server0.aggregate_info(client_raw_dict, cur_global_min, cur_global_max)
            for cid, guide_p in server0.guide_elite_map.items():
                cid2client[cid].guide_elite_particle = guide_p

        best_global_F = float("inf")
        best_particle = None
        for px, obj_vec in zip(all_particle_this_iter, all_obj_this_iter):
            n1 = norm(obj_vec[0], frozen_norm_min[0], frozen_norm_max[0])
            n2 = norm(obj_vec[1], frozen_norm_min[1], frozen_norm_max[1])
            n3 = norm(obj_vec[2], frozen_norm_min[2], frozen_norm_max[2])
            n4 = norm(obj_vec[3], frozen_norm_min[3], frozen_norm_max[3])
            F_global = n1 + n2 + n3 + n4
            if F_global < best_global_F:
                best_global_F = F_global
                best_particle = px.copy()

        if best_global_F < global_best_fit:
            global_best_fit = best_global_F
            global_best_particle = best_particle.copy()
        history.append(global_best_fit)

    return {
        "best_particle": global_best_particle,
        "best_fitness": global_best_fit,
        "fitness_history": history
    }


if __name__ == "__main__":
    cfg = canshu()
    res = run_hcfepso(cfg, exp_seed=88888888)
    print("Best fitness:", res["best_fitness"])
    print("Best particle shape:", res["best_particle"].shape)
