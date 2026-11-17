from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None


def regular_polygon_vertices(
    center: np.ndarray,
    r: float,
    n: int,
    rotation: float = math.pi / 6,
) -> np.ndarray:
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False) + rotation
    return np.stack(
        [
            center[0] + r * np.cos(angles),
            center[1] + r * np.sin(angles),
        ],
        axis=1,
    )


def order_link_cost(order, assign, s2p, d2p) -> float:
    k_count = len(order)
    val = float(s2p[order[0]])
    for t in range(k_count - 1):
        i_prev = order[t]
        j_next = order[t + 1]
        val += float(d2p[assign[i_prev], j_next])
    return val


def greedy_pair_order_with_start(s2p, d2p, assign, start_idx: int):
    k_count = len(assign)
    unused = set(range(k_count))
    order = [int(start_idx)]
    unused.remove(int(start_idx))
    cur = int(start_idx)
    while unused:
        best_j, best_cost = None, float("inf")
        for j in unused:
            cost = float(d2p[assign[cur], j])
            if cost < best_cost:
                best_cost, best_j = cost, j
        order.append(best_j)
        unused.remove(best_j)
        cur = best_j
    return order


def improve_order_2opt(order, assign, s2p, d2p, max_pass: int = 2):
    best = order[:]
    best_val = order_link_cost(best, assign, s2p, d2p)
    improved = True
    passes = 0
    while improved and passes < max_pass:
        improved = False
        passes += 1
        k_count = len(best)
        for a in range(k_count):
            for b in range(a + 1, k_count):
                cand = best[:a] + list(reversed(best[a : b + 1])) + best[b + 1 :]
                val = order_link_cost(cand, assign, s2p, d2p)
                if val + 1e-12 < best_val:
                    best = cand
                    best_val = val
                    improved = True
    return best


def hungarian_select_and_assign(p2d_full: np.ndarray):
    if linear_sum_assignment is None:
        return greedy_select_and_assign(p2d_full)
    row_ind, col_ind = linear_sum_assignment(p2d_full)
    chosen_idx = row_ind.tolist()
    assign_local = [int(j) for j in col_ind.tolist()]
    return chosen_idx, assign_local


def greedy_select_and_assign(p2d_full: np.ndarray):
    b_count, k_count = p2d_full.shape
    assert b_count >= k_count
    remaining_rows = set(range(b_count))
    remaining_cols = set(range(k_count))

    pairs = []
    for i in range(b_count):
        for j in range(k_count):
            pairs.append((float(p2d_full[i, j]), i, j))
    pairs.sort(key=lambda x: x[0])

    chosen_idx = []
    chosen_vertices = []
    for _cost, i, j in pairs:
        if i in remaining_rows and j in remaining_cols:
            chosen_idx.append(int(i))
            chosen_vertices.append(int(j))
            remaining_rows.remove(i)
            remaining_cols.remove(j)
            if len(chosen_idx) >= k_count:
                break

    assign_local = [int(v) for v in chosen_vertices]
    return chosen_idx, assign_local


def build_order_baseline(s2p: np.ndarray, d2p: np.ndarray, assign: List[int]):
    k_count = len(assign)
    if k_count <= 0:
        return []
    start_idx = int(np.argmin(s2p))
    return greedy_pair_order_with_start(s2p, d2p, assign, start_idx=start_idx)


def solve_fast(
    start: np.ndarray,
    boxes: np.ndarray,
    deliveries: np.ndarray,
    s2p_full: np.ndarray,
    p2d_full: np.ndarray,
    d2p_full: np.ndarray,
    two_opt_passes: int = 2,
    ls_max_iters: int = 3,
    use_hungarian: bool = True,
    use_order_opt: bool = True,
    use_swap_ls: bool = True,
) -> Dict[str, Any]:
    b_count = p2d_full.shape[0]
    k_count = deliveries.shape[0]
    assert b_count >= k_count

    if use_hungarian:
        chosen, assign = hungarian_select_and_assign(p2d_full)
    else:
        chosen, assign = greedy_select_and_assign(p2d_full)

    perm = np.argsort(np.array(chosen, dtype=int))
    chosen = [int(chosen[i]) for i in perm]
    assign = [int(assign[i]) for i in perm]

    s2p = s2p_full[chosen]
    p2d = p2d_full[chosen, :]
    d2p = d2p_full[:, chosen]

    def eval_order(order_try, assign_try):
        pd_sum = float(sum(p2d[i, assign_try[i]] for i in range(k_count)))
        link_sum = order_link_cost(order_try, assign_try, s2p, d2p)
        return pd_sum + link_sum

    if use_order_opt:
        starters = list(np.argsort(s2p))[: min(2, k_count)]
        best_order = None
        best_total = float("inf")
        for st in starters:
            order_try = greedy_pair_order_with_start(s2p, d2p, assign, start_idx=int(st))
            order_try = improve_order_2opt(order_try, assign, s2p, d2p, max_pass=two_opt_passes)
            total_try = eval_order(order_try, assign)
            if total_try < best_total:
                best_total = total_try
                best_order = order_try
    else:
        best_order = build_order_baseline(s2p, d2p, list(assign))
        best_total = eval_order(best_order, list(assign))

    assign = list(assign)
    order = list(best_order)
    cur_total = float(best_total)

    if use_swap_ls:
        iters = 0
        while iters < ls_max_iters:
            iters += 1
            best_delta, best_state = 0.0, None
            for i in range(k_count):
                for j in range(i + 1, k_count):
                    if assign[i] == assign[j]:
                        continue
                    assign_try = assign[:]
                    assign_try[i], assign_try[j] = assign_try[j], assign_try[i]
                    if use_order_opt:
                        starters = list(np.argsort(s2p))[: min(2, k_count)]
                        best_order_try = None
                        best_total_try = float("inf")
                        for st in starters:
                            ot = greedy_pair_order_with_start(s2p, d2p, assign_try, start_idx=int(st))
                            ot = improve_order_2opt(ot, assign_try, s2p, d2p, max_pass=two_opt_passes)
                            pd_sum_t = float(sum(p2d[u, assign_try[u]] for u in range(k_count)))
                            link_sum_t = order_link_cost(ot, assign_try, s2p, d2p)
                            tot_t = pd_sum_t + link_sum_t
                            if tot_t < best_total_try:
                                best_total_try = tot_t
                                best_order_try = ot
                        order_try = best_order_try
                    else:
                        order_try = build_order_baseline(s2p, d2p, assign_try)
                    pd_sum_try = float(sum(p2d[u, assign_try[u]] for u in range(k_count)))
                    link_sum_try = order_link_cost(order_try, assign_try, s2p, d2p)
                    total_try = pd_sum_try + link_sum_try
                    delta = cur_total - total_try
                    if delta > best_delta + 1e-12:
                        best_delta = delta
                        best_state = (assign_try, order_try, total_try)
            if not best_state:
                break
            assign, order, cur_total = best_state

    return {
        "total": cur_total,
        "chosen_idx": chosen,
        "order_local": order,
        "assign_local": assign,
    }


def compute_batch_sequence(
    state: Dict[str, Any],
    radius_px: Optional[float] = None,
    use_hungarian: bool = True,
    use_order_opt: bool = True,
    use_swap_ls: bool = True,
) -> List[Dict[str, Any]]:
    cells = state.get("cells", [])
    if not cells:
        print("[real.simple_hex_planner] No cells found, cannot build sequence.")
        return []

    w = float(state["width_px"])
    h = float(state["height_px"])
    hex_center = state.get("hex_center_px", (w * 0.5, h * 0.5))
    cx, cy = float(hex_center[0]), float(hex_center[1])

    center = np.array([cx, cy], dtype=float)
    k_count = 6

    if radius_px is None:
        r_cell_px = float(state.get("r_cell_px", 0.0))
        if r_cell_px > 0.0:
            # For a regular hexagon, the circumradius equals the edge length.
            # Set the adjacent-vertex spacing to three cell diameters.
            radius_px = 10.0 * r_cell_px
        else:
            radius_px = 0.06 * min(w, h)

    deliveries = regular_polygon_vertices(center, float(radius_px), k_count, rotation=math.pi / 6)

    b_count = len(cells)
    cell_indices = [int(c["idx"]) for c in cells]
    boxes = np.array([c["pos"] for c in cells], dtype=float)

    if b_count < k_count:
        cell_pos = np.array([c["pos"] for c in cells], dtype=float)
        cell_ang = np.arctan2(cell_pos[:, 1] - cy, cell_pos[:, 0] - cx)
        cell_order = np.argsort(cell_ang)

        vert_ang = np.arctan2(deliveries[:, 1] - cy, deliveries[:, 0] - cx)
        vert_order = np.argsort(vert_ang)

        sequence: List[Dict[str, Any]] = []
        for t in range(b_count):
            c = cells[int(cell_order[t])]
            idx = int(c["idx"])
            v_idx = int(vert_order[t])
            gx, gy = float(deliveries[v_idx, 0]), float(deliveries[v_idx, 1])
            sequence.append({"idx_A": idx, "goal_px": (gx, gy)})
        return sequence

    robot_info = state.get("robot", {})
    start_pos = np.array(robot_info.get("pos", (cx, cy)), dtype=float)

    s2p_full = np.linalg.norm(boxes - start_pos[None, :], axis=1)
    p2d_full = np.linalg.norm(boxes[:, None, :] - deliveries[None, :, :], axis=2)
    d2p_full = np.linalg.norm(deliveries[:, None, :] - boxes[None, :, :], axis=2)

    sol = solve_fast(
        start_pos,
        boxes,
        deliveries,
        s2p_full,
        p2d_full,
        d2p_full,
        two_opt_passes=2,
        ls_max_iters=3,
        use_hungarian=bool(use_hungarian),
        use_order_opt=bool(use_order_opt),
        use_swap_ls=bool(use_swap_ls),
    )

    chosen = sol["chosen_idx"]
    order_local = sol["order_local"]
    assign_local = sol["assign_local"]

    sequence: List[Dict[str, Any]] = []
    for k in range(len(order_local)):
        local_i = int(order_local[k])
        global_box_idx = int(chosen[local_i])
        global_cell_idx = cell_indices[global_box_idx]
        vertex_idx = int(assign_local[local_i])
        gx, gy = float(deliveries[vertex_idx, 0]), float(deliveries[vertex_idx, 1])
        sequence.append({"idx_A": global_cell_idx, "goal_px": (gx, gy)})

    return sequence
