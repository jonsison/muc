from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from classes.real_experiment_calibration import CALIBRATION
except Exception:
    CALIBRATION = None

from classes.visual_theme import PATH, ROBOT, draw_glow_point


def _vec(x):
    return np.asarray(x, dtype=float).reshape(-1)


def _norm2(v):
    try:
        x, y = float(v[0]), float(v[1])
        return math.hypot(x, y) + 1e-12
    except Exception:
        vv = np.asarray(v, dtype=float).reshape(-1)
        return float(math.hypot(float(vv[0]), float(vv[1])) + 1e-12)


class MPCController:
    """
    Self-contained MPC core for the real GUI path.

    This mirrors the training-time MPC behavior but lives in
    real/classes so the GUI deployment path stays standalone.
    """

    def __init__(self, params, world):
        self.p = params
        self.w = world

        self.dt = float(getattr(self.p, "dt", 0.05))
        self.N = int(getattr(self.p, "mpc_horizon", 10))

        q_pos = float(getattr(self.p, "mpc_q_pos", 3.0))
        r_ctl = float(getattr(self.p, "mpc_r_ctl", 0.12))
        s_smooth = float(getattr(self.p, "mpc_s_smooth", 0.05))
        qf_scale = float(getattr(self.p, "mpc_qf_scale", 6.0))

        self.Q = np.diag([q_pos, q_pos])
        self.Qf = self.Q * qf_scale
        self.R = np.diag([r_ctl, r_ctl])
        self.S = np.diag([s_smooth, s_smooth])

        self.v_per_hz_um_s = float(getattr(self.p, "v_per_hz_um_s", 2.5))
        self.um_per_px = float(getattr(self.p, "um_per_px", 1.2))
        self.hz_max_cmd = float(getattr(self.p, "mpc_hz_max_cmd", 30.0))
        self.vmax_px_s = (self.v_per_hz_um_s * self.hz_max_cmd) / max(self.um_per_px, 1e-6)
        self.dr_max = float(getattr(self.p, "mpc_dr_max", 0.8 * self.vmax_px_s))

        self.pre_gap_px = float(getattr(self.p, "mpc_pre_gap_px", 0.8))

        self.u_prev = np.zeros(2)
        self.last_u = np.zeros(2)
        self.last_du = np.zeros(2)
        self.last_ref_px = np.zeros(2)
        self.last_in_contact = False
        self.angle_prev = float(getattr(self.w.robot, "theta", 0.0))

        self.t_prev = None
        self.reacquire_ticks = 0
        self.reacquire_deg_thresh = float(getattr(self.p, "mpc_reacquire_deg_thresh", 8.0))
        self.reacquire_time_s = float(getattr(self.p, "mpc_reacquire_time_s", 0.25))
        self._reacquire_ticks_count = max(1, int(round(self.reacquire_time_s / max(self.dt, 1e-6))))

        self._build_mpc_mats()

    def _build_mpc_mats(self):
        n = self.N
        i2 = np.eye(2)

        ltri = np.tril(np.ones((n, n)))
        self.Su = np.kron(ltri, self.dt * i2)
        self.Sx = np.kron(np.ones((n, 1)), i2)

        self.Qbar = np.kron(np.eye(n), self.Q)
        self.Qbar[-2:, -2:] += self.Qf
        self.Rbar = np.kron(np.eye(n), self.R)

        self.S0 = np.zeros((2 * n, 2 * n))
        self.S0[0:2, 0:2] = self.S

        self.H = self.Su.T @ self.Qbar @ self.Su + self.Rbar + self.S0
        self.H += 1e-9 * np.eye(self.H.shape[0])

        try:
            self._H_cho = np.linalg.cholesky(self.H)
        except np.linalg.LinAlgError:
            self._H_cho = None

    def _vel_to_cmd(self, u_px_s):
        speed_px_s = _norm2(u_px_s)
        if speed_px_s < 1e-6:
            return 0.0, 0.0
        angle = math.atan2(float(u_px_s[1]), float(u_px_s[0]))
        speed_um_s = speed_px_s * self.um_per_px
        freq = speed_um_s / max(self.v_per_hz_um_s, 1e-6)
        return min(float(freq), self.hz_max_cmd), float(angle)

    def reset(self):
        self.u_prev[:] = 0.0
        self.last_u[:] = 0.0
        self.last_du[:] = 0.0
        self.last_ref_px[:] = 0.0
        self.last_in_contact = False
        self.t_prev = None
        self.reacquire_ticks = 0
        self.angle_prev = float(getattr(self.w.robot, "theta", 0.0))

    def _compute_target_point(
        self,
        robot_px,
        cell_px,
        goal_px,
        r_robot_px,
        r_cell_px,
        t_override=None,
        force_precontact=False,
        pre_gap_scale=1.0,
    ):
        cell_px = np.asarray(cell_px, dtype=float)
        robot_px = np.asarray(robot_px, dtype=float)
        goal_px = np.asarray(goal_px, dtype=float)

        if t_override is not None:
            t = np.asarray(t_override, dtype=float)
            tn = np.linalg.norm(t)
            t = np.array([1.0, 0.0]) if tn < 1e-6 else (t / tn)
        else:
            gvec = goal_px - cell_px
            gnorm = np.linalg.norm(gvec)
            t = np.array([1.0, 0.0]) if gnorm < 1e-6 else (gvec / gnorm)

        pre_offset = r_robot_px + r_cell_px + self.pre_gap_px * pre_gap_scale
        pre_point = cell_px - t * pre_offset
        keep_offset = r_robot_px + 0.1 * r_cell_px
        keep_point = cell_px - t * keep_offset

        dist_rc = _norm2(cell_px - robot_px)
        contact_enter_thresh = r_robot_px + r_cell_px + 0.5
        hold_margin = max(2.0, 0.6 * self.pre_gap_px * pre_gap_scale + 0.2 * r_robot_px)
        contact_hold_thresh = contact_enter_thresh + hold_margin
        in_contact = dist_rc <= contact_enter_thresh
        if force_precontact:
            return pre_point, False

        # Hold the close push reference through small contact flicker so the
        # robot does not backtrack to the farther pre-contact point mid-push.
        latched_contact = bool(self.last_in_contact) and dist_rc <= contact_hold_thresh
        if in_contact or latched_contact:
            return keep_point, True

        near_pre = _norm2(robot_px - pre_point) <= hold_margin
        if near_pre:
            return keep_point, False
        return pre_point, False

    def act(self, obs, goal_px=None):
        r_px = np.asarray(obs["robot_pos_px"], dtype=float)
        c_px = np.asarray(obs["cell_pos_px"], dtype=float)
        r_robot_px = float(obs["r_robot_px"])
        r_cell_px = float(obs["r_cell_px"])
        contact_now = _norm2(c_px - r_px) <= (r_robot_px + r_cell_px + 0.5)

        if goal_px is None:
            goal_px = (r_px[0] + 200.0, r_px[1])
        goal_px = np.asarray(goal_px, dtype=float)

        cd_enabled = bool(obs.get("cell_dir_control_enabled", False))
        cd_theta = float(obs.get("cell_dir_theta", 0.0))

        if cd_enabled:
            if self.t_prev is not None:
                dtheta = cd_theta - float(self.t_prev)
                dtheta = (dtheta + math.pi) % (2 * math.pi) - math.pi
                if abs(math.degrees(dtheta)) >= self.reacquire_deg_thresh and not (
                    contact_now or bool(self.last_in_contact)
                ):
                    self.reacquire_ticks = max(self.reacquire_ticks, self._reacquire_ticks_count)
            self.t_prev = cd_theta

        success_r_px = 0.35 * r_cell_px
        if (not cd_enabled) and (_norm2(c_px - goal_px) <= success_r_px):
            self.u_prev[:] = 0.0
            return 0.0, float(obs["robot_theta"])

        if cd_enabled:
            t_override = (math.cos(cd_theta), math.sin(cd_theta))
            force_pre = self.reacquire_ticks > 0
            gap_scale = 1.5 if force_pre else 1.0
            pref_px, in_contact = self._compute_target_point(
                r_px,
                c_px,
                goal_px,
                r_robot_px,
                r_cell_px,
                t_override=t_override,
                force_precontact=force_pre,
                pre_gap_scale=gap_scale,
            )
        else:
            pref_px, in_contact = self._compute_target_point(
                r_px,
                c_px,
                goal_px,
                r_robot_px,
                r_cell_px,
            )

        approach_ref_px = obs.get("approach_ref_px")
        if (not in_contact) and approach_ref_px is not None:
            pref_px = np.asarray(approach_ref_px, dtype=float)

        self.last_ref_px = np.asarray(pref_px, dtype=float)
        self.last_in_contact = bool(in_contact)

        xref = np.tile(pref_px, self.N)
        x0 = r_px.reshape(2,)

        b = np.zeros((2 * self.N,))
        b[0:2] = self.S @ self.u_prev
        rhs = self.Su.T @ (self.Qbar @ (xref - self.Sx @ x0)) + b

        try:
            if self._H_cho is not None:
                y = np.linalg.solve(self._H_cho, rhs)
                u_stack = np.linalg.solve(self._H_cho.T, y)
            else:
                u_stack = np.linalg.solve(self.H, rhs)
        except np.linalg.LinAlgError:
            h_damped = self.H + 1e-6 * np.eye(self.H.shape[0])
            u_stack = np.linalg.lstsq(h_damped, rhs, rcond=None)[0]

        u0 = u_stack[0:2].copy()
        u_prev_old = self.u_prev.copy()

        spd = _norm2(u0)
        if spd > self.vmax_px_s:
            u0 *= self.vmax_px_s / spd

        du = u0 - u_prev_old
        du_n = _norm2(du)
        if du_n > self.dr_max:
            u0 = u_prev_old + du * (self.dr_max / du_n)

        self.last_u = u0.copy()
        self.last_du = (u0 - u_prev_old).copy()
        self.u_prev = u0.copy()

        freq, angle = self._vel_to_cmd(u0)
        if freq <= 1e-6:
            angle = float(obs.get("robot_theta", self.angle_prev))
        self.angle_prev = float(angle)

        if (not cd_enabled) and in_contact and (_norm2(c_px - goal_px) <= 2.0 * success_r_px):
            freq = max(0.0, min(freq, 0.8 * self.hz_max_cmd))

        if self.reacquire_ticks > 0:
            self.reacquire_ticks -= 1
        return float(freq), float(angle)


class OrientMPCPushController:
    """
    Real-side wrapper that runs the MPC pushing controller from the GUI.
    """

    def __init__(self, project_root):
        self.project_root = Path(project_root)
        self.calibration = self._load_calibration()
        self.lookahead_px = max(12.0, float(self.calibration["lookahead_px"]))
        self.params = SimpleNamespace(
            dt=float(self.calibration["dt_s"]),
            v_per_hz_um_s=float(self.calibration["v_per_hz_um_s"]),
            um_per_px=float(self.calibration["pixel2um"]),
            mpc_hz_max_cmd=float(self.calibration["nominal_frequency_hz"]),
            mpc_pre_gap_px=max(1.0, 0.35 * float(self.calibration["contact_pad_px"])),
            mpc_horizon=10,
            mpc_q_pos=3.0,
            mpc_r_ctl=0.12,
            mpc_s_smooth=0.05,
            mpc_qf_scale=6.0,
            mpc_reacquire_deg_thresh=8.0,
            mpc_reacquire_time_s=0.25,
        )
        self.world = SimpleNamespace(robot=SimpleNamespace(theta=0.0))
        self.controller = MPCController(self.params, self.world)
        self.reset()

    def _load_calibration(self):
        default_pixel2um = float(getattr(CALIBRATION, "pixel2um", 0.345)) if CALIBRATION is not None else 0.345
        default_dt = float(getattr(CALIBRATION, "dt_s", 1.0 / 24.0)) if CALIBRATION is not None else (1.0 / 24.0)
        default_robot_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        default_cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        default_lookahead_px = (
            float(getattr(CALIBRATION, "lookahead_screen_px", 12.0))
            / max(float(getattr(CALIBRATION, "view_scale", 1.0)), 1e-6)
            if CALIBRATION is not None
            else 24.0
        )
        calibration = {
            "pixel2um": default_pixel2um,
            "dt_s": default_dt,
            "v_per_hz_um_s": float(getattr(CALIBRATION, "v_per_hz_um_s", 5.3)) if CALIBRATION is not None else 5.3,
            "robot_radius_um": default_robot_radius_um,
            "cell_radius_um": default_cell_radius_um,
            "contact_pad_um": 7.5 * default_pixel2um,
            "contact_pad_px": 7.5,
            "nominal_frequency_hz": 10.0,
            "lookahead_px": default_lookahead_px,
            "source_files": [],
        }

        push_files = sorted(self.project_root.glob("pushdata*.xlsx"))
        rows = []
        for push_file in push_files:
            try:
                mag = pd.read_excel(push_file, sheet_name="Magnetic Field Actions")
                bot = pd.read_excel(push_file, sheet_name="Robot 1")
                cell = pd.read_excel(push_file, sheet_name="Cell 1")
                n_rows = min(len(mag), len(bot), len(cell))
                if n_rows == 0:
                    continue

                mag = mag.iloc[:n_rows].copy()
                bot = bot.iloc[:n_rows].copy()
                cell = cell.iloc[:n_rows].copy()

                order = np.argsort(bot["Time(s)"].to_numpy(dtype=float))
                mag = mag.iloc[order].reset_index(drop=True)
                bot = bot.iloc[order].reset_index(drop=True)
                cell = cell.iloc[order].reset_index(drop=True)

                active = mag["Rolling Frequency (Hz)"].fillna(0).to_numpy(dtype=float) > 0.5
                if not np.any(active):
                    continue

                pixel2um = (
                    float(bot["pixel2um"].dropna().median())
                    if bot["pixel2um"].notna().any()
                    else default_pixel2um
                )
                bot_area = bot["Area (um^2)"].dropna().to_numpy(dtype=float)
                cell_area = cell["Area (um^2)"].dropna().to_numpy(dtype=float)
                if bot_area.size == 0 or cell_area.size == 0:
                    continue

                bot_r_um = math.sqrt(float(np.median(bot_area)) / math.pi)
                cell_r_um = math.sqrt(float(np.median(cell_area)) / math.pi)
                dist_um = np.hypot(
                    bot["Pos X (um)"].to_numpy(dtype=float) - cell["Pos X (um)"].to_numpy(dtype=float),
                    bot["Pos Y (um)"].to_numpy(dtype=float) - cell["Pos Y (um)"].to_numpy(dtype=float),
                )
                active_freq = mag["Rolling Frequency (Hz)"].to_numpy(dtype=float)[active]
                robot_speed = bot["Vel Mag (um/s)"].to_numpy(dtype=float)[active]
                dt = np.diff(bot["Time(s)"].to_numpy(dtype=float))
                dt = dt[np.isfinite(dt) & (dt > 0)]

                rows.append(
                    {
                        "file": push_file.name,
                        "pixel2um": pixel2um,
                        "dt_s": float(np.median(dt)) if dt.size else default_dt,
                        "v_per_hz_um_s": float(np.median(robot_speed / np.maximum(active_freq, 1e-6))),
                        "robot_radius_um": bot_r_um,
                        "cell_radius_um": cell_r_um,
                        "contact_pad_um": float(np.median(dist_um[active])) - bot_r_um - cell_r_um,
                        "nominal_frequency_hz": float(np.median(active_freq)),
                    }
                )
            except Exception:
                continue

        if rows:
            summary = pd.DataFrame(rows)
            calibration.update(
                {
                    "pixel2um": float(summary["pixel2um"].median()),
                    "dt_s": float(summary["dt_s"].median()),
                    "v_per_hz_um_s": float(summary["v_per_hz_um_s"].median()),
                    "robot_radius_um": float(summary["robot_radius_um"].median()),
                    "cell_radius_um": float(summary["cell_radius_um"].median()),
                    "contact_pad_um": max(0.0, float(summary["contact_pad_um"].median())),
                    "contact_pad_px": max(
                        0.0,
                        float(summary["contact_pad_um"].median()) / max(float(summary["pixel2um"].median()), 1e-6),
                    ),
                    "nominal_frequency_hz": float(summary["nominal_frequency_hz"].median()),
                    "source_files": summary["file"].tolist(),
                }
            )

        return calibration

    def describe(self):
        source_count = len(self.calibration["source_files"])
        source_label = f"{source_count} pushdata files" if source_count else "default calibration"
        return (
            "MPC pushing calibrated from {}: pixel2um={:.3f}, v_per_hz={:.2f}, contact_pad={:.1f}px".format(
                source_label,
                self.calibration["pixel2um"],
                self.calibration["v_per_hz_um_s"],
                self.calibration["contact_pad_px"],
            )
        )

    def reset(self):
        self.node = 0
        self.finished = False
        self.last_goal_px = None
        self.last_ref_px = None
        self.last_in_contact = False
        self.last_heading_rad = 0.0
        self.active_trajectory = []
        self.controller.reset()
        self.world.robot.theta = 0.0

    def _estimate_dt(self, robot):
        if len(robot.times) >= 2:
            dt = float(robot.times[-1]) - float(robot.times[-2])
            if np.isfinite(dt) and 1e-3 <= dt <= 1.0:
                return dt
        return float(self.calibration["dt_s"])

    def _estimate_radius_px(self, tracked_object, fallback_radius_um, pixel2um):
        area_px2 = 0.0
        if getattr(tracked_object, "avg_area", 0) > 0:
            area_px2 = float(tracked_object.avg_area)
        elif getattr(tracked_object, "area_list", None):
            recent_areas = tracked_object.area_list[-10:]
            if recent_areas:
                area_px2 = float(np.median(recent_areas))

        if area_px2 > 0:
            return max(1.0, math.sqrt(area_px2 / math.pi))
        return max(1.0, float(fallback_radius_um) / max(float(pixel2um), 1e-6))

    def _select_path_target(self, trajectory, cell_pos_px, reach_px):
        if not trajectory:
            return None, None

        points = [np.asarray(point, dtype=float) for point in trajectory]
        reach_px = max(2.0, float(reach_px))
        self.node = min(max(int(self.node), 0), len(points) - 1)

        remaining_points = np.asarray(points[self.node :], dtype=float)
        if remaining_points.size > 0:
            dists = np.linalg.norm(remaining_points - np.asarray(cell_pos_px, dtype=float), axis=1)
            nearest_rel_idx = int(np.argmin(dists))
            self.node += nearest_rel_idx

        while self.node < len(points) - 1 and np.linalg.norm(points[self.node] - cell_pos_px) <= reach_px:
            self.node += 1

        if self.node >= len(points):
            self.finished = True
            return None, None

        target_idx = self.node
        traveled = 0.0
        while target_idx < len(points) - 1 and traveled < self.lookahead_px:
            traveled += float(np.linalg.norm(points[target_idx + 1] - points[target_idx]))
            target_idx += 1

        return target_idx, points[target_idx]

    def _draw_debug(self, frame, robot_pos_px, cell_pos_px, target_px):
        target_xy = tuple(np.round(target_px).astype(int))

        draw_glow_point(frame, target_xy, PATH, radius=4, glow_radius=10, glow_alpha=0.16)

        if self.last_ref_px is not None:
            ref_xy = tuple(np.round(self.last_ref_px).astype(int))
            draw_glow_point(frame, ref_xy, ROBOT, radius=4, glow_radius=10, glow_alpha=0.16)

    def run(self, frame, robot_list, cell_list, trajectory, arrivalthresh, freq_cap_hz, gamma_rad, psi_rad, pixel2um, approach_ref_px=None):
        zero_actions = [0, 0, 0, 0, gamma_rad, 0, psi_rad, 0]

        if not robot_list or not cell_list or not trajectory:
            self.finished = True
            return frame, zero_actions, True

        robot = robot_list[-1]
        cell = cell_list[-1]
        if not robot.position_list or not cell.position_list:
            self.finished = True
            return frame, zero_actions, True

        pixel2um = float(pixel2um) if pixel2um is not None else float(self.calibration["pixel2um"])
        self.active_trajectory = list(trajectory)
        robot_pos_px = np.asarray(robot.position_list[-1], dtype=float)
        cell_pos_px = np.asarray(cell.position_list[-1], dtype=float)
        target_idx, target_px = self._select_path_target(self.active_trajectory, cell_pos_px, arrivalthresh)

        if target_px is None:
            self.finished = True
            return frame, zero_actions, True

        dt_s = self._estimate_dt(robot)
        hz_cap = float(freq_cap_hz) if float(freq_cap_hz) > 0 else float(self.calibration["nominal_frequency_hz"])
        hz_cap = min(30.0, max(1.0, hz_cap))

        self.controller.dt = dt_s
        self.controller.um_per_px = pixel2um
        self.controller.v_per_hz_um_s = float(self.calibration["v_per_hz_um_s"])
        self.controller.hz_max_cmd = hz_cap
        self.controller.vmax_px_s = (self.controller.v_per_hz_um_s * hz_cap) / max(pixel2um, 1e-6)
        self.controller.dr_max = 0.8 * self.controller.vmax_px_s

        robot_radius_px = self._estimate_radius_px(robot, self.calibration["robot_radius_um"], pixel2um)
        cell_radius_px = self._estimate_radius_px(cell, self.calibration["cell_radius_um"], pixel2um)
        contact_pad_px = float(self.calibration.get("contact_pad_um", 0.0)) / max(pixel2um, 1e-6)
        self.controller.pre_gap_px = max(1.0, 0.35 * contact_pad_px)

        target_vec = target_px - cell_pos_px
        target_theta = (
            math.atan2(float(target_vec[1]), float(target_vec[0]))
            if np.linalg.norm(target_vec) > 1e-6
            else self.last_heading_rad
        )

        obs = {
            "robot_pos_px": tuple(robot_pos_px),
            "cell_pos_px": tuple(cell_pos_px),
            "r_robot_px": robot_radius_px + 0.5 * contact_pad_px,
            "r_cell_px": cell_radius_px + 0.5 * contact_pad_px,
            "robot_theta": float(self.world.robot.theta),
            "cell_dir_control_enabled": True,
            "cell_dir_theta": float(target_theta),
        }
        if approach_ref_px is not None:
            obs["approach_ref_px"] = tuple(np.asarray(approach_ref_px, dtype=float))

        freq_hz, heading_rad = self.controller.act(obs, goal_px=tuple(target_px))
        self.world.robot.theta = float(heading_rad)
        self.last_heading_rad = float(heading_rad)
        self.last_ref_px = np.asarray(getattr(self.controller, "last_ref_px", target_px), dtype=float)
        self.last_goal_px = np.asarray(target_px, dtype=float)
        self.last_in_contact = bool(getattr(self.controller, "last_in_contact", False))
        if approach_ref_px is not None and not self.last_in_contact:
            freq_hz = float(hz_cap)

        alpha_rad = math.atan2(-math.sin(float(heading_rad)), math.cos(float(heading_rad))) + math.pi/2
        self._draw_debug(frame, robot_pos_px, cell_pos_px, target_px)

        if target_idx == len(self.active_trajectory) - 1 and np.linalg.norm(cell_pos_px - target_px) <= max(2.0, float(arrivalthresh)):
            self.node = len(self.active_trajectory)
            self.finished = True
            return frame, zero_actions, True

        actions = [0, 0, 0, alpha_rad, gamma_rad, float(freq_hz), psi_rad, 0]
        return frame, actions, False
