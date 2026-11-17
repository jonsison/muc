from __future__ import annotations

import importlib.util
import math
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd

torch_spec = importlib.util.find_spec("torch")
if torch_spec and hasattr(os, "add_dll_directory"):
    torch_lib = os.path.join(os.path.dirname(torch_spec.origin), "lib")
    os.add_dll_directory(torch_lib)

try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore
except Exception:
    gym = None
    spaces = None

try:
    from stable_baselines3 import SAC  # type: ignore
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # type: ignore
except Exception:
    SAC = None
    DummyVecEnv = None
    VecNormalize = None

REAL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(REAL_ROOT) not in sys.path:
    sys.path.insert(0, str(REAL_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from classes.real_experiment_calibration import CALIBRATION
except Exception:
    CALIBRATION = None

from classes.orient_mpc_controller import MPCController
from classes.visual_theme import PATH, ROBOT, draw_glow_point

# Fill in these two absolute paths directly before running the real GUI.
# Example:
# RESIDUAL_RL_MPC_MODEL_PATH = r"/Users/your_name/path/to/final_model.zip"
# RESIDUAL_RL_MPC_VECNORM_PATH = r"/Users/your_name/path/to/vecnormalize.pkl"
# If your model does not use VecNormalize, keep the pkl path as None.
RESIDUAL_RL_MPC_MODEL_PATH: Optional[str] = "D:/Repositories for Windows/Yanda-magnetoacoustic-microrobotic-system/model/RMPC_best_model.zip"
RESIDUAL_RL_MPC_VECNORM_PATH: Optional[str] = "D:/Repositories for Windows/Yanda-magnetoacoustic-microrobotic-system/model/RMPC_vecnormalize.pkl"


def _install_numpy_pickle_compat():
    """Load artifacts written with NumPy 2 using the NumPy 1.x runtime."""
    import numpy.core as numpy_core
    import numpy.core.numeric as numpy_numeric

    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core.numeric", numpy_numeric)

    try:
        import numpy.random._pickle as numpy_pickle
    except Exception:
        return

    original_bit_generator_ctor = numpy_pickle.__bit_generator_ctor

    def compatible_bit_generator_ctor(bit_generator_name="MT19937"):
        if isinstance(bit_generator_name, np.random.BitGenerator):
            return bit_generator_name
        if isinstance(bit_generator_name, type) and issubclass(bit_generator_name, np.random.BitGenerator):
            return bit_generator_name()
        return original_bit_generator_ctor(bit_generator_name)

    def compatible_generator_ctor(
        bit_generator_name="MT19937", bit_generator_ctor=compatible_bit_generator_ctor
    ):
        return np.random.Generator(bit_generator_ctor(bit_generator_name))

    def compatible_randomstate_ctor(
        bit_generator_name="MT19937", bit_generator_ctor=compatible_bit_generator_ctor
    ):
        return np.random.RandomState(bit_generator_ctor(bit_generator_name))

    numpy_pickle.__bit_generator_ctor = compatible_bit_generator_ctor
    numpy_pickle.__generator_ctor = compatible_generator_ctor
    numpy_pickle.__randomstate_ctor = compatible_randomstate_ctor


def _load_vecnormalize_compat(path, venv):
    class CompatiblePCG64(np.random.PCG64):
        def __setstate__(self, state):
            if isinstance(state, tuple) and state and isinstance(state[0], dict):
                state = state[0].copy()
                state["bit_generator"] = type(self).__name__
            super().__setstate__(state)

    class CompatibleUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "numpy.random._pcg64" and name == "PCG64":
                return CompatiblePCG64
            return super().find_class(module, name)

    with open(path, "rb") as file_handle:
        vec_normalize = CompatibleUnpickler(file_handle).load()
    vec_normalize.set_venv(venv)
    return vec_normalize


def _norm2(v):
    vv = np.asarray(v, dtype=float).reshape(-1)
    if vv.size < 2:
        return 0.0
    return float(math.hypot(float(vv[0]), float(vv[1])) + 1e-12)


def _tracked_velocity_xy(tracked_object):
    try:
        vel = tracked_object.velocity_list[-1]
        vx = float(vel[0]) if len(vel) > 0 else 0.0
        vy = float(vel[1]) if len(vel) > 1 else 0.0
        if np.isfinite(vx) and np.isfinite(vy):
            return np.array([vx, vy], dtype=float)
    except Exception:
        pass
    return np.zeros(2, dtype=float)


class _InferenceEnv(gym.Env if gym is not None else object):
    metadata = {}

    def __init__(self, obs_dim: int, act_dim: int):
        if spaces is None:
            raise RuntimeError("gymnasium is required to use VecNormalize inference")
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(int(obs_dim),),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(int(max(1, act_dim)),),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, False, False, {}


class ResidualRLMPCPushController:
    """
    Real-side Residual RL + MPC pushing controller.

    This keeps the deployment path fully under real/classes and mirrors the
    training-time rl_env composition:
    1. compute a base MPC command
    2. build the 16-D residual observation
    3. run SAC inference
    4. compose residual with MPC in velocity space
    5. map back to GUI frequency + heading commands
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

        self.world = SimpleNamespace(
            robot=SimpleNamespace(theta=0.0),
            cells=[SimpleNamespace(vel=(0.0, 0.0))],
        )
        self.controller = MPCController(self.params, self.world)

        self.obs_dim = 16
        self.residual_heading_deg_max = 20.0
        self.residual_vel_frac_of_vmax = 0.3
        self.min_push_freq_hz = 8.0
        self.traj_reach_wp_r_px = 2.0
        self.residual_contact_gating = True

        self.model_path, self.vecnorm_path = self._resolve_model_assets()
        self.model = None
        self.vecnorm = None
        self.model_error = None
        self.residual_mode = "vel2d"
        self.act_dim = 2
        self._load_model()
        self.reset()

    @property
    def ready(self):
        return self.controller is not None and self.model is not None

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

    def _manual_asset_path(self, raw_path):
        if raw_path is None:
            return None
        path_text = str(raw_path).strip()
        if not path_text:
            return None
        return str(Path(path_text).expanduser())

    def _resolve_model_assets(self):
        model_path = self._manual_asset_path(RESIDUAL_RL_MPC_MODEL_PATH)
        vecnorm_path = self._manual_asset_path(RESIDUAL_RL_MPC_VECNORM_PATH)

        if model_path is not None and vecnorm_path is None:
            sibling_vecnorm = Path(model_path).with_name("vecnormalize.pkl")
            if sibling_vecnorm.is_file():
                vecnorm_path = str(sibling_vecnorm)

        return model_path, vecnorm_path

    def _load_model(self):
        if self.model_path is None:
            self.model_error = (
                "Residual RL model path is empty. Open residual_rl_mpc_controller.py and set "
                "RESIDUAL_RL_MPC_MODEL_PATH near the top of the file."
            )
            return
        if not Path(self.model_path).is_file():
            self.model_error = f"Residual RL model file does not exist: {self.model_path}"
            return
        if self.vecnorm_path is not None and not Path(self.vecnorm_path).is_file():
            self.model_error = f"VecNormalize stats file does not exist: {self.vecnorm_path}"
            return
        if SAC is None or DummyVecEnv is None or VecNormalize is None or gym is None or spaces is None:
            self.model_error = "stable-baselines3/gymnasium is unavailable in this Python environment."
            return

        load_stage = "NumPy compatibility setup"
        try:
            _install_numpy_pickle_compat()
            model_observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.obs_dim,),
                dtype=np.float32,
            )
            model_action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self.act_dim,),
                dtype=np.float32,
            )
            load_stage = "SAC model"
            self.model = SAC.load(
                str(self.model_path),
                device="cpu",
                custom_objects={
                    "observation_space": model_observation_space,
                    "action_space": model_action_space,
                },
            )
            action_space = getattr(self.model, "action_space", None)
            action_shape = getattr(action_space, "shape", None) if action_space is not None else None
            if action_shape and len(action_shape) > 0:
                self.act_dim = max(1, int(action_shape[0]))
            else:
                self.act_dim = 2
            self.residual_mode = "heading" if self.act_dim == 1 else "vel2d"

            if self.vecnorm_path is not None:
                dummy_env = DummyVecEnv([lambda: _InferenceEnv(self.obs_dim, self.act_dim)])
                load_stage = "VecNormalize statistics"
                self.vecnorm = _load_vecnormalize_compat(str(self.vecnorm_path), dummy_env)
                self.vecnorm.training = False
                self.vecnorm.norm_reward = False
        except Exception as exc:
            self.model = None
            self.vecnorm = None
            self.model_error = f"Failed to load {load_stage}: {exc}"

    def describe(self):
        source_count = len(self.calibration["source_files"])
        source_label = f"{source_count} pushdata files" if source_count else "default calibration"
        if self.ready:
            return (
                "Residual RL + MPC ready from {}: pixel2um={:.3f}, v_per_hz={:.2f}, residual={}, model={}".format(
                    source_label,
                    self.calibration["pixel2um"],
                    self.calibration["v_per_hz_um_s"],
                    self.residual_mode,
                    Path(self.model_path).name if self.model_path is not None else "unknown",
                )
            )
        return (
            "Residual RL + MPC unavailable from {}: {}".format(
                source_label,
                self.model_error or "unknown load error",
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
        self.last_u_mpc = np.zeros(2, dtype=float)
        self.last_u_cmd = np.zeros(2, dtype=float)
        self.last_residual_action_raw = np.zeros(2, dtype=float)
        self.last_residual_heading_delta = 0.0
        self.last_residual_gated_off = False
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

    def _traj_tangent_unit(self, trajectory):
        if not trajectory or len(trajectory) < 2:
            return np.array([1.0, 0.0], dtype=float)
        points = [np.asarray(point, dtype=float) for point in trajectory]
        idx = min(max(int(self.node), 0), len(points) - 2)
        direction = points[idx + 1] - points[idx]
        direction_norm = np.linalg.norm(direction)
        if direction_norm < 1e-9:
            return np.array([1.0, 0.0], dtype=float)
        return direction / direction_norm

    def _traj_cross_track_error_signed(self, cell_xy, trajectory):
        if not trajectory:
            return 0.0
        points = [np.asarray(point, dtype=float) for point in trajectory]
        idx = min(max(int(self.node), 0), len(points) - 1)
        wp = points[idx]
        tangent = self._traj_tangent_unit(trajectory)
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        return float(np.dot(np.asarray(cell_xy, dtype=float) - wp, normal))

    def _normalize_obs_vector(self, vec, frame_shape):
        v = np.asarray(vec, dtype=float).copy()
        height_px = float(frame_shape[0]) if len(frame_shape) > 0 else 1024.0
        width_px = float(frame_shape[1]) if len(frame_shape) > 1 else 1224.0
        pos_scale = max(width_px, height_px, 1.0)
        vel_scale = max(float(getattr(self.controller, "vmax_px_s", 50.0)), 1.0)

        v[0:4] /= pos_scale
        v[4:10] /= vel_scale
        v[10:12] = np.clip(v[10:12], -1.0, 1.0)
        v[12] = 1.0 if v[12] > 0.5 else 0.0
        v[13:15] = np.clip(v[13:15], -1.0, 1.0)
        v[15] /= pos_scale
        v = np.clip(v, -10.0, 10.0)
        return v.astype(np.float32)

    def _build_obs_vector(
        self,
        frame_shape,
        robot_pos_px,
        cell_pos_px,
        target_px,
        robot_vel_px,
        cell_vel_px,
        robot_theta,
        u_mpc_px_s,
        contact_flag,
        trajectory,
    ):
        tangent = self._traj_tangent_unit(trajectory)
        cte_signed = self._traj_cross_track_error_signed(cell_pos_px, trajectory)
        vec = np.concatenate(
            [
                np.asarray(cell_pos_px, dtype=float) - np.asarray(robot_pos_px, dtype=float),
                np.asarray(target_px, dtype=float) - np.asarray(cell_pos_px, dtype=float),
                np.asarray(robot_vel_px, dtype=float),
                np.asarray(cell_vel_px, dtype=float),
                np.array([math.cos(float(robot_theta)), math.sin(float(robot_theta))], dtype=float),
                np.asarray(u_mpc_px_s, dtype=float),
                np.array([float(contact_flag)], dtype=float),
                np.array([tangent[0], tangent[1]], dtype=float),
                np.array([cte_signed], dtype=float),
            ],
            axis=0,
        )
        return self._normalize_obs_vector(vec, frame_shape)

    def _predict_residual(self, observation):
        if self.model is None:
            return None

        obs_to_use = np.asarray(observation, dtype=np.float32)
        if self.vecnorm is not None:
            obs_to_use = self.vecnorm.normalize_obs(obs_to_use.reshape(1, -1))[0]  # type: ignore[attr-defined]

        action, _ = self.model.predict(obs_to_use, deterministic=True)  # type: ignore[operator]
        return np.asarray(action, dtype=float).reshape(-1)

    def _compose_with_residual(self, u_mpc, residual_action, contact_flag):
        vmax_px_s = float(getattr(self.controller, "vmax_px_s", 50.0))
        act_dim = 1 if self.residual_mode == "heading" else 2

        if residual_action is None:
            a = np.zeros(act_dim, dtype=float)
        else:
            a = np.asarray(residual_action, dtype=float).reshape(-1)
            if a.size < act_dim:
                a = np.pad(a, (0, act_dim - a.size), constant_values=0.0)
            a = np.clip(a[:act_dim], -1.0, 1.0)

        gated_off = bool(self.residual_contact_gating and float(contact_flag) <= 0.5)
        delta_u = np.zeros(2, dtype=float)
        heading_delta = 0.0
        if not gated_off:
            if self.residual_mode == "heading":
                heading_delta = math.radians(float(self.residual_heading_deg_max)) * float(a[0])
                c_val = math.cos(heading_delta)
                s_val = math.sin(heading_delta)
                rotation = np.array([[c_val, -s_val], [s_val, c_val]], dtype=float)
                u_cmd = rotation @ np.asarray(u_mpc, dtype=float).reshape(2,)
                delta_u = u_cmd - np.asarray(u_mpc, dtype=float)
            else:
                residual_vmax = float(self.residual_vel_frac_of_vmax) * vmax_px_s
                delta_u = residual_vmax * a.astype(float)

        u_cmd = np.asarray(u_mpc, dtype=float) + delta_u
        speed = float(np.linalg.norm(u_cmd) + 1e-12)
        if speed > vmax_px_s:
            u_cmd = u_cmd * (vmax_px_s / speed)

        freq_cmd, angle_cmd = self.controller._vel_to_cmd(u_cmd)

        self.last_u_mpc = np.asarray(u_mpc, dtype=float).copy()
        self.last_u_cmd = np.asarray(u_cmd, dtype=float).copy()
        self.last_residual_action_raw = np.zeros(2, dtype=float)
        self.last_residual_action_raw[: min(2, a.size)] = a[: min(2, a.size)]
        self.last_residual_heading_delta = float(heading_delta)
        self.last_residual_gated_off = gated_off
        return u_cmd, float(freq_cmd), float(angle_cmd)

    def _apply_gui_like_push_freq_logic(self, freq_cmd, cell_pos_px, target_px):
        dist_to_goal = float(np.linalg.norm(np.asarray(cell_pos_px, dtype=float) - np.asarray(target_px, dtype=float)))
        if dist_to_goal > float(self.traj_reach_wp_r_px):
            freq_cmd = max(float(freq_cmd), float(self.min_push_freq_hz))
        return float(freq_cmd)

    def _draw_debug(self, frame, robot_pos_px, cell_pos_px, target_px):
        target_xy = tuple(np.round(target_px).astype(int))

        draw_glow_point(frame, target_xy, PATH, radius=4, glow_radius=10, glow_alpha=0.16)

        if self.last_ref_px is not None:
            ref_xy = tuple(np.round(self.last_ref_px).astype(int))
            draw_glow_point(frame, ref_xy, ROBOT, radius=4, glow_radius=10, glow_alpha=0.16)

    def run(self, frame, robot_list, cell_list, trajectory, arrivalthresh, freq_cap_hz, gamma_rad, psi_rad, pixel2um, approach_ref_px=None):
        zero_actions = [0, 0, 0, 0, gamma_rad, 0, psi_rad, 0]

        if not self.ready:
            self.finished = True
            return frame, zero_actions, True
        if not robot_list or not cell_list or not trajectory:
            self.finished = True
            return frame, zero_actions, True

        robot = robot_list[-1]
        cell = cell_list[-1]
        if not robot.position_list or not cell.position_list:
            self.finished = True
            return frame, zero_actions, True

        pixel2um = float(pixel2um) if pixel2um is not None else float(self.calibration["pixel2um"])
        self.active_trajectory = trajectory if isinstance(trajectory, list) else list(trajectory)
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

        robot_theta_for_obs = float(self.world.robot.theta)
        obs = {
            "robot_pos_px": tuple(robot_pos_px),
            "cell_pos_px": tuple(cell_pos_px),
            "r_robot_px": robot_radius_px + 0.5 * contact_pad_px,
            "r_cell_px": cell_radius_px + 0.5 * contact_pad_px,
            "robot_theta": robot_theta_for_obs,
            "cell_dir_control_enabled": True,
            "cell_dir_theta": float(target_theta),
        }
        if approach_ref_px is not None:
            obs["approach_ref_px"] = tuple(np.asarray(approach_ref_px, dtype=float))

        self.world.cells[0].vel = _tracked_velocity_xy(cell)
        freq_mpc, heading_mpc = self.controller.act(obs, goal_px=tuple(target_px))
        u_mpc = np.asarray(getattr(self.controller, "last_u", np.zeros(2, dtype=float)), dtype=float).reshape(2,)

        contact_flag = 1.0 if bool(getattr(self.controller, "last_in_contact", False)) else 0.0
        residual_action = None
        # When the residual is contact-gated, queue/hex approach phases can
        # spend many frames out of contact. Skip the RL inference entirely in
        # that case because the composed command ignores it anyway.
        if not (self.residual_contact_gating and float(contact_flag) <= 0.5):
            robot_vel_px = _tracked_velocity_xy(robot)
            cell_vel_px = _tracked_velocity_xy(cell)
            obs_vec = self._build_obs_vector(
                frame.shape,
                robot_pos_px,
                cell_pos_px,
                target_px,
                robot_vel_px,
                cell_vel_px,
                robot_theta_for_obs,
                u_mpc,
                contact_flag,
                self.active_trajectory,
            )
            residual_action = self._predict_residual(obs_vec)
        _, freq_hz, heading_rad = self._compose_with_residual(u_mpc, residual_action, contact_flag)
        freq_hz = self._apply_gui_like_push_freq_logic(freq_hz, cell_pos_px, target_px)

        self.world.robot.theta = float(heading_rad)
        self.last_heading_rad = float(heading_rad)
        self.last_ref_px = np.asarray(getattr(self.controller, "last_ref_px", target_px), dtype=float)
        self.last_goal_px = np.asarray(target_px, dtype=float)
        self.last_in_contact = bool(getattr(self.controller, "last_in_contact", False))
        if approach_ref_px is not None and not self.last_in_contact:
            freq_hz = float(hz_cap)

        alpha_rad = math.atan2(-math.sin(float(heading_rad)), math.cos(float(heading_rad))) + math.pi / 2
        self._draw_debug(frame, robot_pos_px, cell_pos_px, target_px)

        if target_idx == len(self.active_trajectory) - 1 and np.linalg.norm(cell_pos_px - target_px) <= max(2.0, float(arrivalthresh)):
            self.node = len(self.active_trajectory)
            self.finished = True
            return frame, zero_actions, True

        actions = [0, 0, 0, alpha_rad, gamma_rad, float(freq_hz), psi_rad, 0]
        return frame, actions, False
