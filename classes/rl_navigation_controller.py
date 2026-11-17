"""
This module integrates a trained RL residual navigation policy into the
magnetic control GUI. It supports:

1. Mouse-selected robot and goal
2. Synthetic moving circular obstacles
3. AGP global planning on a raster obstacle image
4. Nominal waypoint tracking aligned with the training environment
5. Optional SAC residual policy inference with VecNormalize
6. Output mapping to GUI control tuple:
   (Bx, By, Bz, alpha, gamma, freq, psi, acoustic_frequency)

Current assumptions:
- Goal is provided directly in GUI pixel coordinates
- Robot state comes from robot_list
- Synthetic obstacles are intentionally used for current sim-to-real tests
- Time-varying flow is ignored for now
- AGP path features are populated from the planned path
- Robot velocities from tracking are in px/s

If the RL model cannot be loaded, the controller falls back to nominal
AGP waypoint tracking cleanly.
"""

from __future__ import annotations

import os
import sys
import importlib.util
torch_spec = importlib.util.find_spec("torch")
if torch_spec and hasattr(os, "add_dll_directory"):
    torch_lib = os.path.join(os.path.dirname(torch_spec.origin), "lib")
    os.add_dll_directory(torch_lib)

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np  # type: ignore

import gymnasium as gym  # type: ignore
from gymnasium import spaces  # type: ignore

from stable_baselines3 import SAC  # type: ignore
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # type: ignore

import cv2  # type: ignore

from classes.AGP import plan_path  # type: ignore
from classes.visual_theme import OBSTACLE, PATH, draw_glow_point, draw_soft_polyline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from classes.real_experiment_calibration import CALIBRATION
except Exception:
    CALIBRATION = None

DEFAULT_VIEW_SCALE = float(getattr(CALIBRATION, "view_scale", 1.0)) if CALIBRATION is not None else 1.0
DEFAULT_PIX2METRIC = float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0
DEFAULT_ROBOT_RADIUS_UM = float(getattr(CALIBRATION, "robot_radius_um", 5.0)) if CALIBRATION is not None else 5.0
DEFAULT_OBSTACLE_RADIUS_UM = float(getattr(CALIBRATION, "cell_radius_um", 5.0)) if CALIBRATION is not None else 5.0
DEFAULT_BASE_SPEED_UM_S = float(getattr(CALIBRATION, "base_speed_um_s", 36.0)) if CALIBRATION is not None else 36.0
DEFAULT_V_PER_HZ_UM_S = float(getattr(CALIBRATION, "v_per_hz_um_s", 2.3)) if CALIBRATION is not None else 2.3
DEFAULT_CELL_SPEED_MAX_UM_S = float(getattr(CALIBRATION, "cell_speed_max_um_s", 36.0)) if CALIBRATION is not None else 36.0
DEFAULT_REACH_THRESH_PX = float(getattr(CALIBRATION, "reach_thresh_px", 2.0)) if CALIBRATION is not None else 2.0
DEFAULT_RL_SAFE_CLEARANCE_PX = float(getattr(CALIBRATION, "rl_safe_clearance_px", 4.0)) if CALIBRATION is not None else 4.0
DEFAULT_SLOWDOWN_CLEARANCE_PX = float(getattr(CALIBRATION, "slowdown_clearance_px", 6.0)) if CALIBRATION is not None else 6.0
DEFAULT_FLOW_MIN_UM_S = float(getattr(CALIBRATION, "flow_min", -36.0)) if CALIBRATION is not None else -36.0
DEFAULT_FLOW_MAX_UM_S = float(getattr(CALIBRATION, "flow_max", 36.0)) if CALIBRATION is not None else 36.0
DEFAULT_FLOW_CENTER_UM_S = float(getattr(CALIBRATION, "poiseuille_um_s_center", 0.0)) if CALIBRATION is not None else 0.0
DEFAULT_AGP_LOOKAHEAD_PX = (
    float(getattr(CALIBRATION, "lookahead_screen_px", 16.0)) / max(DEFAULT_VIEW_SCALE, 1e-6)
    if CALIBRATION is not None
    else 16.0
)

# Fill in these two absolute paths directly before running the real GUI.
# Example:
# RL_NAV_MODEL_PATH = r"/Users/your_name/path/to/final_model.zip"
# RL_NAV_VECNORM_PATH = r"/Users/your_name/path/to/vecnormalize.pkl"
# If your navigation policy does not use VecNormalize, keep the pkl path as None.
RL_NAV_MODEL_PATH: Optional[str] = "C:/Users/Das_Lab_Admin/Desktop/REPOS/Yanda_project/model/RAGP_best_model.zip"
RL_NAV_VECNORM_PATH: Optional[str] = "C:/Users/Das_Lab_Admin/Desktop/REPOS/Yanda_project/model/RAGP_vecnormalize.pkl"


def _manual_asset_path(raw_path: Optional[str]) -> Optional[str]:
    if raw_path is None:
        return None
    path_text = str(raw_path).strip()
    if not path_text:
        return None
    return str(Path(path_text).expanduser())


@dataclass
class SyntheticObstacle:
    """State for a synthetic circular moving obstacle."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float = 10.0

    def update(self, frame_width: int, frame_height: int, dt: float) -> None:
        """Update obstacle position with simple boundary reflection using px/s velocities."""
        dt_s = max(0.0, float(dt))
        self.x += self.vx * dt_s
        self.y += self.vy * dt_s

        if self.x - self.radius <= 0 and self.vx < 0:
            self.x = self.radius
            self.vx = -self.vx
        elif self.x + self.radius >= frame_width and self.vx > 0:
            self.x = frame_width - self.radius
            self.vx = -self.vx

        if self.y - self.radius <= 0 and self.vy < 0:
            self.y = self.radius
            self.vy = -self.vy
        elif self.y + self.radius >= frame_height and self.vy > 0:
            self.y = frame_height - self.radius
            self.vy = -self.vy

    def clamp_inside_frame(self, frame_width: int, frame_height: int) -> None:
        """Clamp obstacle center to remain inside frame bounds."""
        self.x = min(max(self.radius, self.x), frame_width - self.radius)
        self.y = min(max(self.radius, self.y), frame_height - self.radius)


@dataclass
class ObstacleState:
    """Compact obstacle state used by AGP planning and RL observation building."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    source: str = "tracked"


class _InferenceEnv(gym.Env if gym is not None else object):
    """Minimal gym env used only for loading VecNormalize statistics."""

    metadata = {}

    def __init__(self, obs_dim: int):
        if spaces is None:
            raise RuntimeError("gymnasium is required to use VecNormalize inference")
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(int(obs_dim),),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, 0.0, False, False, {}


class RLNavigationController:
    """High-level controller for AGP + residual RL navigation."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        vecnorm_path: Optional[str] = None,
        pix2metric: float = DEFAULT_PIX2METRIC,
        max_freq: float = 30.0,
        obstacle_count: int = 0,
        obstacle_radius_px: Optional[float] = None,
        robot_radius_px: Optional[float] = None,
        obstacle_radius_um: float = DEFAULT_OBSTACLE_RADIUS_UM,
        robot_radius_um: float = DEFAULT_ROBOT_RADIUS_UM,
        n_path_points: int = 3,
        n_obstacles: int = 8,
        base_speed_um_s: float = DEFAULT_BASE_SPEED_UM_S,
        v_per_hz_um_s: float = DEFAULT_V_PER_HZ_UM_S,
        cell_speed_max_um_s: float = DEFAULT_CELL_SPEED_MAX_UM_S,
        reach_thresh_px: float = DEFAULT_REACH_THRESH_PX,
        rl_heading_delta_max_rad: float = math.radians(60.0),
        rl_min_speed_scale: float = 0.0,
        rl_max_speed_scale: float = 2.0,
        rl_safe_clearance_px: float = DEFAULT_RL_SAFE_CLEARANCE_PX,
        slowdown_clearance_px: float = DEFAULT_SLOWDOWN_CLEARANCE_PX,
        ttc_horizon_s: float = 0.75,
        draw_obstacle_overlay: bool = True,
        draw_path_overlay: bool = True,
        draw_goal_overlay: bool = True,
        flow_min_um_s: float = DEFAULT_FLOW_MIN_UM_S,
        flow_max_um_s: float = DEFAULT_FLOW_MAX_UM_S,
        flow_center_um_s: float = DEFAULT_FLOW_CENTER_UM_S,
        use_agp: bool = True,
        agp_alpha: float = 3.0,
        agp_move_radius_px: Optional[int] = None,
        agp_pad_radius_px: int = 4,
        agp_replan_every: int = 1,
        agp_lookahead_px: float = DEFAULT_AGP_LOOKAHEAD_PX,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.pix2metric = float(pix2metric)
        self.max_freq = float(max_freq)
        self.v_per_hz_um_s = float(v_per_hz_um_s)
        self.rng = rng or random.Random()

        self.robot_radius_px_override = float(robot_radius_px) if robot_radius_px is not None else None
        self.obstacle_radius_px_override = float(obstacle_radius_px) if obstacle_radius_px is not None else None
        self.robot_radius_um = float(robot_radius_um)
        self.obstacle_radius_um = float(obstacle_radius_um)
        self.obstacle_count = int(obstacle_count)

        self.n_path_points = int(n_path_points)
        self.n_obstacles = int(n_obstacles)
        self.base_speed_um_s = float(base_speed_um_s)
        self.cell_speed_max_um_s = float(cell_speed_max_um_s)
        self.reach_thresh_px = float(reach_thresh_px)
        self.rl_heading_delta_max_rad = float(rl_heading_delta_max_rad)
        self.rl_min_speed_scale = float(rl_min_speed_scale)
        self.rl_max_speed_scale = float(rl_max_speed_scale)
        self.rl_safe_clearance_px = float(rl_safe_clearance_px)
        self.slowdown_clearance_px = float(slowdown_clearance_px)
        self.ttc_horizon_s = float(ttc_horizon_s)
        self.draw_obstacle_overlay = bool(draw_obstacle_overlay)
        self.draw_path_overlay = bool(draw_path_overlay)
        self.draw_goal_overlay = bool(draw_goal_overlay)
        self.flow_min_um_s = float(flow_min_um_s)
        self.flow_max_um_s = float(flow_max_um_s)
        self.flow_center_um_s = float(flow_center_um_s)

        self.use_agp = bool(use_agp)
        self.agp_alpha = float(agp_alpha)
        self.agp_move_radius_override = int(agp_move_radius_px) if agp_move_radius_px is not None else None
        self.agp_pad_radius = int(agp_pad_radius_px)
        self.agp_replan_every = max(1, int(agp_replan_every))
        self.agp_lookahead_px = float(agp_lookahead_px)

        # Matches the training-time RL observation layout:
        # 3 robot_feat + 2 goal_rel + n_path_points*2 + n_obstacles*4 + 2 risk_feat
        self.obs_dim = 3 + 2 + self.n_path_points * 2 + self.n_obstacles * 4 + 2

        self.model = None  # type: Optional[object]
        self.vecnorm = None  # type: Optional[VecNormalize]
        self.model_error = None  # type: Optional[str]
        self.model_path = _manual_asset_path(model_path if model_path is not None else RL_NAV_MODEL_PATH)
        self.vecnorm_path = _manual_asset_path(vecnorm_path if vecnorm_path is not None else RL_NAV_VECNORM_PATH)

        if self.model_path is not None and self.vecnorm_path is None:
            sibling_vecnorm = Path(self.model_path).with_name("vecnormalize.pkl")
            if sibling_vecnorm.is_file():
                self.vecnorm_path = str(sibling_vecnorm)

        if self.model_path is None:
            self.model_error = (
                "RL navigation model path is empty. Open rl_navigation_controller.py and set "
                "RL_NAV_MODEL_PATH near the top of the file."
            )
        elif not Path(self.model_path).is_file():
            self.model_error = f"RL navigation model file does not exist: {self.model_path}"
        elif self.vecnorm_path is not None and not Path(self.vecnorm_path).is_file():
            self.model_error = f"RL navigation VecNormalize file does not exist: {self.vecnorm_path}"
        else:
            try:
                model_path_abs = Path(self.model_path)
                print("Loading model from:", model_path_abs)
                print("Model file exists:", model_path_abs.is_file())

                self.model = SAC.load(str(model_path_abs), device="cpu")  # type: ignore[attr-defined]
                print("Model loaded successfully.")

                if self.vecnorm_path is not None:
                    vecnorm_path_abs = Path(self.vecnorm_path)
                    print("Loading VecNormalize from:", vecnorm_path_abs)
                    print("VecNormalize file exists:", vecnorm_path_abs.is_file())

                    dummy_env = DummyVecEnv([lambda: _InferenceEnv(self.obs_dim)])
                    self.vecnorm = VecNormalize.load(str(vecnorm_path_abs), dummy_env)
                    self.vecnorm.training = False
                    self.vecnorm.norm_reward = False
                    print("VecNormalize loaded successfully.")
            except Exception as exc:
                self.model = None
                self.vecnorm = None
                self.model_error = f"Failed to load RL navigation model: {exc}"

        self.selected_robot_idx: Optional[int] = None
        self.goal_px: Optional[Tuple[float, float]] = None

        self.obstacles: List[SyntheticObstacle] = []
        self.current_path_px: List[Tuple[float, float]] = []
        self.current_waypoint_px: Optional[Tuple[float, float]] = None
        self.last_dt: float = 0.0
        self._last_time_s: Optional[float] = None
        self._frame_counter = 0

        self.prev_action: np.ndarray = np.zeros((2,), dtype=np.float32)
        self.last_heading_rad: float = 0.0
        self.last_cmd_speed_um_s: float = self.base_speed_um_s
        self.last_robot_speed_um_s: float = 0.0

    def reset(self) -> None:
        """Reset controller task state but keep loaded model."""
        self.selected_robot_idx = None
        self.goal_px = None
        self.obstacles.clear()
        self.current_path_px = []
        self.current_waypoint_px = None
        self.last_dt = 0.0
        self._last_time_s = None
        self._frame_counter = 0
        self.prev_action = np.zeros_like(self.prev_action)
        self.last_heading_rad = 0.0
        self.last_cmd_speed_um_s = self.base_speed_um_s
        self.last_robot_speed_um_s = 0.0

    def describe(self) -> str:
        if self.model is None:
            return "RL navigation fallback to nominal AGP: {}".format(
                self.model_error or "model unavailable"
            )
        if self.vecnorm is None:
            return "RL navigation ready: model={}, VecNormalize=off".format(
                Path(self.model_path).name if self.model_path is not None else "unknown"
            )
        return "RL navigation ready: model={}, vecnorm={}".format(
            Path(self.model_path).name if self.model_path is not None else "unknown",
            Path(self.vecnorm_path).name if self.vecnorm_path is not None else "unknown",
        )

    def set_robot(self, robot_idx: int) -> None:
        """Select robot index from robot_list."""
        self.selected_robot_idx = int(robot_idx)

    def set_goal(self, goal_px: Tuple[float, float]) -> None:
        """Set target goal in pixel coordinates."""
        self.goal_px = (float(goal_px[0]), float(goal_px[1]))
        self.current_path_px = []
        self.current_waypoint_px = None
        self._frame_counter = 0
        self.prev_action = np.zeros_like(self.prev_action)
        self.last_cmd_speed_um_s = self.base_speed_um_s

    def _wrap_angle(self, angle_rad: float) -> float:
        """Wrap angle to [-pi, pi] for stable heading deltas."""
        return math.atan2(math.sin(angle_rad), math.cos(angle_rad))

    def _resolve_radius_px(self, radius_px_override: Optional[float], radius_um: float) -> float:
        if radius_px_override is not None:
            return max(1.0, float(radius_px_override))
        return max(1.0, float(radius_um) / max(self.pix2metric, 1e-6))

    def _robot_radius_px(self) -> float:
        return self._resolve_radius_px(self.robot_radius_px_override, self.robot_radius_um)

    def _obstacle_radius_px(self) -> float:
        return self._resolve_radius_px(self.obstacle_radius_px_override, self.obstacle_radius_um)

    def _agp_move_radius_px(self) -> int:
        if self.agp_move_radius_override is not None:
            return max(1, int(self.agp_move_radius_override))
        return max(1, int(round(self._robot_radius_px())))

    def _path_sample_spacing_px(self) -> float:
        raw_min_spacing_px = 2.0 / max(DEFAULT_VIEW_SCALE, 1e-6)
        return max(raw_min_spacing_px, 0.4 * self._robot_radius_px())

    def _resample_polyline(self, points: List[Tuple[float, float]], step_px: float) -> List[Tuple[float, float]]:
        """Resample a polyline at fixed arc-length spacing in raw-frame pixels."""
        if not points:
            return []
        if len(points) == 1:
            return [points[0]]

        step_px = float(step_px)
        if step_px <= 0.0:
            return list(points)

        cumulative = [0.0]
        for idx in range(1, len(points)):
            x0, y0 = points[idx - 1]
            x1, y1 = points[idx]
            cumulative.append(cumulative[-1] + math.hypot(float(x1) - float(x0), float(y1) - float(y0)))

        total = cumulative[-1]
        if total <= 1e-9:
            return [points[0]]

        resampled = [points[0]]
        arc = step_px
        seg_idx = 1
        while arc < total and seg_idx < len(points):
            while seg_idx < len(points) and cumulative[seg_idx] < arc:
                seg_idx += 1
            if seg_idx >= len(points):
                break

            x0, y0 = points[seg_idx - 1]
            x1, y1 = points[seg_idx]
            seg_len = cumulative[seg_idx] - cumulative[seg_idx - 1]
            if seg_len <= 1e-9:
                arc += step_px
                continue

            t = (arc - cumulative[seg_idx - 1]) / seg_len
            sample = (
                float(x0 + t * (float(x1) - float(x0))),
                float(y0 + t * (float(y1) - float(y0))),
            )
            if math.hypot(sample[0] - resampled[-1][0], sample[1] - resampled[-1][1]) > 1e-6:
                resampled.append(sample)
            arc += step_px

        if math.hypot(points[-1][0] - resampled[-1][0], points[-1][1] - resampled[-1][1]) > 1e-6:
            resampled.append(points[-1])
        return resampled

    def _sync_obstacle_radii(self, frame_width: int, frame_height: int) -> None:
        """Keep synthetic obstacle radii aligned with the current microscope scale."""
        obstacle_radius_px = self._obstacle_radius_px()
        for obs in self.obstacles:
            obs.radius = obstacle_radius_px
            obs.clamp_inside_frame(frame_width, frame_height)

    def _sim_heading_from_screen_delta(self, dx: float, dy: float) -> float:
        """
        Match the simulator's internal heading convention.

        The simulation uses screen/world coordinates directly, so +y points down.
        """
        return math.atan2(dy, dx)

    def _field_alpha_from_sim_heading(self, heading_sim_rad: float) -> float:
        """
        Convert simulator-aligned heading to the real controller alpha convention.

        The real magnetic controller uses a math-style +y-up alpha, while the
        simulator uses screen coordinates (+y-down). Negating the angle bridges
        that gap without changing the policy's internal geometry.
        """
        return self._wrap_angle(-heading_sim_rad)

    def spawn_obstacles(
        self,
        frame_width: int,
        frame_height: int,
        avoid_states: Optional[List[ObstacleState]] = None,
    ) -> None:
        """Spawn synthetic moving obstacles with non-overlapping positions aligned to sim scale."""
        self.obstacles.clear()
        pix2metric = max(1e-6, self.pix2metric)
        obstacle_radius_px = self._obstacle_radius_px()

        occupied = list(avoid_states or [])
        if self.goal_px is not None:
            occupied.append(
                ObstacleState(
                    x=float(self.goal_px[0]),
                    y=float(self.goal_px[1]),
                    vx=0.0,
                    vy=0.0,
                    radius=self._robot_radius_px(),
                    source="goal",
                )
            )

        for _ in range(max(0, self.obstacle_count)):
            x = self.rng.uniform(obstacle_radius_px, frame_width - obstacle_radius_px)
            y = self.rng.uniform(obstacle_radius_px, frame_height - obstacle_radius_px)
            for _attempt in range(200):
                trial_x = self.rng.uniform(obstacle_radius_px, frame_width - obstacle_radius_px)
                trial_y = self.rng.uniform(obstacle_radius_px, frame_height - obstacle_radius_px)
                valid = True
                for occ in occupied:
                    min_dist = obstacle_radius_px + float(occ.radius) + 2.0
                    if math.hypot(trial_x - float(occ.x), trial_y - float(occ.y)) < min_dist:
                        valid = False
                        break
                if valid:
                    x, y = trial_x, trial_y
                    break
            angle = self.rng.uniform(0.0, 2.0 * math.pi)

            speed_um_s = self.rng.uniform(0.0, self.cell_speed_max_um_s)
            speed_px_per_s = speed_um_s / pix2metric

            vx = speed_px_per_s * math.cos(angle)
            vy = speed_px_per_s * math.sin(angle)
            self.obstacles.append(SyntheticObstacle(x, y, vx, vy, obstacle_radius_px))
            occupied.append(ObstacleState(x=x, y=y, vx=0.0, vy=0.0, radius=obstacle_radius_px, source="synthetic"))

    def update_obstacles(self, frame_width: int, frame_height: int, dt: float) -> None:
        """Advance synthetic obstacles by one GUI step using real dt, then resolve elastic collisions."""
        for obs in self.obstacles:
            obs.update(frame_width, frame_height, dt)
        self._resolve_pairwise_elastic_collisions(frame_width, frame_height)

    def _resolve_pairwise_elastic_collisions(self, frame_width: int, frame_height: int) -> None:
        """Resolve pairwise equal-mass elastic collisions among synthetic circular obstacles."""
        n_obs = len(self.obstacles)
        if n_obs < 2:
            return

        for i in range(n_obs):
            for j in range(i + 1, n_obs):
                oi = self.obstacles[i]
                oj = self.obstacles[j]

                dx = float(oj.x - oi.x)
                dy = float(oj.y - oi.y)
                min_dist = float(oi.radius + oj.radius)
                dist_sq = dx * dx + dy * dy

                if dist_sq >= min_dist * min_dist:
                    continue

                dist = math.sqrt(dist_sq) if dist_sq > 1e-12 else 0.0
                if dist > 1e-6:
                    nx = dx / dist
                    ny = dy / dist
                else:
                    rvx = float(oi.vx - oj.vx)
                    rvy = float(oi.vy - oj.vy)
                    rv_norm = math.hypot(rvx, rvy)
                    if rv_norm > 1e-6:
                        nx = rvx / rv_norm
                        ny = rvy / rv_norm
                    else:
                        nx, ny = 1.0, 0.0

                overlap = max(0.0, min_dist - dist)
                if overlap > 0.0:
                    correction = 0.5 * overlap
                    oi.x -= correction * nx
                    oi.y -= correction * ny
                    oj.x += correction * nx
                    oj.y += correction * ny

                rel_vn = (oi.vx - oj.vx) * nx + (oi.vy - oj.vy) * ny
                if rel_vn > 0.0:
                    oi.vx -= rel_vn * nx
                    oi.vy -= rel_vn * ny
                    oj.vx += rel_vn * nx
                    oj.vy += rel_vn * ny

                oi.clamp_inside_frame(frame_width, frame_height)
                oj.clamp_inside_frame(frame_width, frame_height)

    def _compute_dt(self) -> float:
        """Measure real GUI loop dt in seconds."""
        now = time.monotonic()
        if self._last_time_s is None:
            self._last_time_s = now
            self.last_dt = 0.0
            return 0.0

        dt = now - self._last_time_s
        self._last_time_s = now
        dt = max(1e-4, min(0.25, float(dt)))
        self.last_dt = dt
        return dt

    def _draw_obstacles(self, frame: np.ndarray) -> None:
        """Draw synthetic obstacles on frame."""
        if cv2 is None or not self.draw_obstacle_overlay:
            return
        for obs in self.obstacles:
            cv2.circle(
                frame,
                (int(obs.x), int(obs.y)),
                int(obs.radius),
                OBSTACLE,
                thickness=-1,
            )

    def _draw_path_and_goal(self, frame: np.ndarray) -> None:
        """Draw AGP path, waypoint, and goal for debugging."""
        if cv2 is None:
            return

        if self.draw_path_overlay and self.current_path_px and len(self.current_path_px) >= 2:
            draw_soft_polyline(frame, self.current_path_px, PATH, thickness=2, alpha=0.42)

        '''if self.current_waypoint_px is not None:
            cv2.circle(
                frame,
                (int(self.current_waypoint_px[0]), int(self.current_waypoint_px[1])),
                6,
                (0, 0, 255),
                thickness=-1,
            )'''

        if self.draw_goal_overlay and self.goal_px is not None:
            draw_glow_point(frame, self.goal_px, PATH, radius=4, glow_radius=11, glow_alpha=0.16)

    def _compute_nominal_command(
        self,
        robot_pos: Tuple[float, float],
        target_pos: Tuple[float, float],
    ) -> Tuple[float, float, float]:
        """Nominal controller aligned with the simulator's internal heading convention."""
        dx = target_pos[0] - robot_pos[0]
        dy = target_pos[1] - robot_pos[1]

        heading_sim = self._sim_heading_from_screen_delta(dx, dy)
        nominal_speed_um_s = max(0.0, min(self.base_speed_um_s, self.max_freq * self.v_per_hz_um_s))
        freq = max(0.0, min(self.max_freq, nominal_speed_um_s / max(self.v_per_hz_um_s, 1e-6)))
        return heading_sim, freq, nominal_speed_um_s

    def get_debug_state(self) -> dict:
        """Return a compact debug summary of the active controller parameters."""
        return {
            "pix2metric": self.pix2metric,
            "max_freq": self.max_freq,
            "base_speed_um_s": self.base_speed_um_s,
            "v_per_hz_um_s": self.v_per_hz_um_s,
            "cell_speed_max_um_s": self.cell_speed_max_um_s,
            "reach_thresh_px": self.reach_thresh_px,
            "robot_radius_px": self._robot_radius_px(),
            "obstacle_radius_px": self._obstacle_radius_px(),
            "robot_radius_um": self.robot_radius_um,
            "obstacle_radius_um": self.obstacle_radius_um,
            "synthetic_obstacles_use_elastic_collision": True,
            "obstacle_count": self.obstacle_count,
            "n_path_points": self.n_path_points,
            "n_obstacles": self.n_obstacles,
            "agp_alpha": self.agp_alpha,
            "agp_move_radius_px": self._agp_move_radius_px(),
            "agp_pad_radius_px": self.agp_pad_radius,
            "agp_lookahead_px": self.agp_lookahead_px,
            "agp_path_sample_spacing_px": self._path_sample_spacing_px(),
            "rl_heading_delta_max_rad": self.rl_heading_delta_max_rad,
            "rl_min_speed_scale": self.rl_min_speed_scale,
            "rl_max_speed_scale": self.rl_max_speed_scale,
            "robot_heading_source": "last_commanded_heading",
            "tracked_obstacle_radius_mode": "fixed_calibrated",
            "flow_min_um_s": self.flow_min_um_s,
            "flow_max_um_s": self.flow_max_um_s,
            "flow_center_um_s": self.flow_center_um_s,
            "internal_heading_convention": "simulation_screen_y_down",
            "output_alpha_convention": "hardware_math_y_up",
        }

    def _build_agp_obstacle_image(
        self,
        frame_width: int,
        frame_height: int,
        obstacles_px: List[ObstacleState],
    ) -> np.ndarray:
        """Build black/white obstacle image for AGP."""
        img = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

        if cv2 is not None:
            for obs in obstacles_px:
                cv2.circle(
                    img,
                    (int(obs.x), int(obs.y)),
                    int(obs.radius),
                    (255, 255, 255),
                    thickness=-1,
                )

        return img

    def _plan_global_path(
        self,
        frame_width: int,
        frame_height: int,
        robot_pos_px: Tuple[float, float],
        goal_pos_px: Tuple[float, float],
        obstacles_px: List[ObstacleState],
    ) -> List[Tuple[float, float]]:
        """Plan AGP path on the current synthetic obstacle image."""
        if not self.use_agp or plan_path is None:
            return []

        try:
            start_pt = (int(robot_pos_px[0]), int(robot_pos_px[1]))
            goal_pt = (int(goal_pos_px[0]), int(goal_pos_px[1]))

            obstacle_img = self._build_agp_obstacle_image(
                frame_width,
                frame_height,
                obstacles_px,
            )

            path = plan_path(
                obstacle_img,
                start_point=start_pt,
                end_point=goal_pt,
                alpha_agp=self.agp_alpha,
                move_radius=self._agp_move_radius_px(),
                pad_radius=self.agp_pad_radius,
                visualize=False,
                debug=False,
                return_overlay=False,
                output_path=None,
            )

            if path is None:
                return []

            dense_path = [(float(p[0]), float(p[1])) for p in path]
            return self._resample_polyline(dense_path, self._path_sample_spacing_px())
        except Exception:
            return []

    def _pick_waypoint_from_path(
        self,
        robot_pos_px: Tuple[float, float],
        path_px: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Pick a lookahead waypoint from AGP path."""
        if not path_px:
            return self.goal_px if self.goal_px is not None else robot_pos_px

        rx, ry = robot_pos_px
        for px, py in path_px:
            d = math.hypot(px - rx, py - ry)
            if d >= self.agp_lookahead_px:
                return (px, py)

        return path_px[-1]

    def _resample_path_for_obs(self, path_px: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Return the first n_path_points path samples in-order, matching the training env."""
        if not path_px:
            return []
        return list(path_px[: self.n_path_points])

    def _make_synthetic_cell_proxies(self) -> List[object]:
        """Represent synthetic obstacles in cell_list-compatible form without mutating tracker state."""
        proxies: List[object] = []
        for obs in self.obstacles:
            crop_d = max(1, int(round(obs.radius * 2.0)))
            speed = math.hypot(obs.vx, obs.vy)
            proxies.append(
                SimpleNamespace(
                    position_list=[[float(obs.x), float(obs.y)]],
                    velocity_list=[[float(obs.vx), float(obs.vy), float(speed)]],
                    cropped_frame=[[
                        int(round(obs.x - obs.radius)),
                        int(round(obs.y - obs.radius)),
                        crop_d,
                        crop_d,
                    ]],
                    radius_px=float(obs.radius),
                    source="synthetic",
                )
            )
        return proxies

    def _extract_obstacle_states(self, cell_list: List[object]) -> List[ObstacleState]:
        """Convert tracker-style cell objects into sim-aligned obstacle states."""
        states: List[ObstacleState] = []
        default_radius = self._obstacle_radius_px()

        for cell in cell_list:
            try:
                pos = cell.position_list[-1]
            except Exception:
                continue

            try:
                vel = cell.velocity_list[-1]
            except Exception:
                vel = [0.0, 0.0, 0.0]

            try:
                source = str(getattr(cell, "source", "tracked"))
            except Exception:
                source = "tracked"

            if source == "synthetic":
                try:
                    radius_px = float(getattr(cell, "radius_px"))
                except Exception:
                    radius_px = default_radius
            else:
                radius_px = default_radius

            vx = float(vel[0]) if len(vel) > 0 else 0.0
            vy = float(vel[1]) if len(vel) > 1 else 0.0
            states.append(
                ObstacleState(
                    x=float(pos[0]),
                    y=float(pos[1]),
                    vx=vx,
                    vy=vy,
                    radius=radius_px,
                    source=source,
                )
            )

        return states

    def _build_observation(
        self,
        robot_pos_px: Tuple[float, float],
        robot_vel_px: Tuple[float, float],
        goal_pos_px: Tuple[float, float],
        obstacles_px: List[ObstacleState],
        path_px: Optional[List[Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Build the RL observation with the same layout used during training."""
        dx_goal = float(goal_pos_px[0] - robot_pos_px[0])
        dy_goal = float(goal_pos_px[1] - robot_pos_px[1])
        goal_dist = math.hypot(dx_goal, dy_goal)

        vx_r = float(robot_vel_px[0])
        vy_r = float(robot_vel_px[1])
        speed_px = math.hypot(vx_r, vy_r)
        speed_um_s = speed_px * self.pix2metric

        theta = float(self.last_heading_rad)

        max_robot_speed_um_s = max(1e-6, self.max_freq * self.v_per_hz_um_s)
        robot_feat = [
            math.cos(theta),
            math.sin(theta),
            float(speed_um_s / max_robot_speed_um_s),
        ]
        self.last_robot_speed_um_s = speed_um_s

        goal_rel = [dx_goal, dy_goal]

        path_feat: List[float] = []
        path_samples = self._resample_path_for_obs(path_px or [])
        for i in range(self.n_path_points):
            if i < len(path_samples):
                px, py = path_samples[i]
                path_feat.extend([
                    float(px - robot_pos_px[0]),
                    float(py - robot_pos_px[1]),
                ])
            else:
                path_feat.extend([0.0, 0.0])

        def obstacle_distance(o: ObstacleState) -> float:
            return math.hypot(float(o.x) - robot_pos_px[0], float(o.y) - robot_pos_px[1])

        sorted_obstacles = sorted(obstacles_px, key=obstacle_distance)
        obs_feat: List[float] = []

        min_clearance = float("inf")
        min_ttc = float("inf")

        robot_radius_px = self._robot_radius_px()

        for obs_idx in range(self.n_obstacles):
            if obs_idx < len(sorted_obstacles):
                o = sorted_obstacles[obs_idx]
                dx = float(o.x - robot_pos_px[0])
                dy = float(o.y - robot_pos_px[1])
                vx = float(o.vx)
                vy = float(o.vy)
                dist = math.hypot(dx, dy)
                clearance = dist - (robot_radius_px + o.radius)

                rel_pos = np.asarray([dx, dy], dtype=np.float32)
                rel_vel = np.asarray([
                    vx - vx_r,
                    vy - vy_r,
                ], dtype=np.float32)
                rel_norm = float(np.linalg.norm(rel_pos))
                closing_speed = float(-np.dot(rel_vel, rel_pos / rel_norm)) if rel_norm > 1e-6 else 0.0

                min_clearance = min(min_clearance, clearance)

                if closing_speed > 0.0:
                    if clearance > 0.0:
                        min_ttc = min(min_ttc, clearance / max(closing_speed, 1e-6))
                    else:
                        min_ttc = 0.0

                obs_feat.extend([dx, dy, clearance, closing_speed])
            else:
                obs_feat.extend([0.0, 0.0, 0.0, 0.0])

        if min_clearance == float("inf"):
            min_clearance = 1e6
        if min_ttc == float("inf"):
            min_ttc = 1e6

        risk_feat = [
            float(min_clearance),
            float(min_ttc),
        ]

        obs = np.asarray(robot_feat + goal_rel + path_feat + obs_feat + risk_feat, dtype=np.float32)
        return obs

    def _predict_with_model(self, observation: np.ndarray) -> np.ndarray:
        """Run deterministic SAC inference with optional VecNormalize."""
        if self.model is None:
            return np.zeros((2,), dtype=np.float32)

        obs_to_use = observation
        if self.vecnorm is not None:
            obs_to_use = self.vecnorm.normalize_obs(observation.reshape(1, -1))[0]  # type: ignore[attr-defined]

        action, _ = self.model.predict(obs_to_use, deterministic=True)  # type: ignore[operator]
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def run(
        self,
        frame: np.ndarray,
        robot_list: List[object],
        cell_list: List[object],
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float, float, float]]:
        """Execute one GUI-frame control step."""
        if frame is None:
            return frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        frame_height, frame_width = frame.shape[:2]
        dt = self._compute_dt()
        self._sync_obstacle_radii(frame_width, frame_height)

        if self.selected_robot_idx is None or self.goal_px is None:
            if self.obstacle_count > 0:
                if not self.obstacles:
                    self.spawn_obstacles(frame_width, frame_height)
                else:
                    self.update_obstacles(frame_width, frame_height, dt)
                self._draw_obstacles(frame)
            self._draw_path_and_goal(frame)
            return frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        if self.selected_robot_idx < 0 or self.selected_robot_idx >= len(robot_list):
            if self.obstacle_count > 0:
                if not self.obstacles:
                    self.spawn_obstacles(frame_width, frame_height)
                else:
                    self.update_obstacles(frame_width, frame_height, dt)
                self._draw_obstacles(frame)
            self._draw_path_and_goal(frame)
            return frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        robot = robot_list[self.selected_robot_idx]

        try:
            robot_pos = robot.position_list[-1]
            robot_vel = robot.velocity_list[-1]
        except Exception:
            if self.obstacle_count > 0:
                if not self.obstacles:
                    self.spawn_obstacles(frame_width, frame_height)
                else:
                    self.update_obstacles(frame_width, frame_height, dt)
                self._draw_obstacles(frame)
            self._draw_path_and_goal(frame)
            return frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        robot_pos_xy = (float(robot_pos[0]), float(robot_pos[1]))
        robot_vel_xy = (float(robot_vel[0]), float(robot_vel[1]))
        robot_radius_px = self._robot_radius_px()

        if self.obstacle_count > 0:
            avoid_states = [
                ObstacleState(
                    x=robot_pos_xy[0],
                    y=robot_pos_xy[1],
                    vx=0.0,
                    vy=0.0,
                    radius=robot_radius_px,
                    source="robot",
                )
            ]
            if not self.obstacles:
                self.spawn_obstacles(frame_width, frame_height, avoid_states=avoid_states)
            else:
                self.update_obstacles(frame_width, frame_height, dt)
            self._draw_obstacles(frame)

        runtime_cell_list = list(cell_list)
        runtime_cell_list.extend(self._make_synthetic_cell_proxies())
        active_obstacles = self._extract_obstacle_states(runtime_cell_list)

        goal_dist = math.hypot(self.goal_px[0] - robot_pos_xy[0], self.goal_px[1] - robot_pos_xy[1])
        if goal_dist <= self.reach_thresh_px:
            self.current_path_px = []
            self.current_waypoint_px = self.goal_px
            self.last_cmd_speed_um_s = 0.0
            self.prev_action = np.zeros((2,), dtype=np.float32)
            self._draw_path_and_goal(frame)
            return frame, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        target_px = self.goal_px
        if self.use_agp and self.goal_px is not None:
            should_replan = (
                not self.current_path_px
                or self.current_waypoint_px is None
                or (self._frame_counter % self.agp_replan_every) == 0
            )
            if should_replan:
                self.current_path_px = self._plan_global_path(
                    frame_width,
                    frame_height,
                    robot_pos_xy,
                    self.goal_px,
                    active_obstacles,
                )

            if self.current_path_px:
                self.current_waypoint_px = self._pick_waypoint_from_path(robot_pos_xy, self.current_path_px)
                target_px = self.current_waypoint_px
            else:
                self.current_waypoint_px = self.goal_px
                target_px = self.goal_px

        nominal_heading_sim, freq_nominal, nominal_speed_um_s = self._compute_nominal_command(robot_pos_xy, target_px)
        alpha = self._field_alpha_from_sim_heading(nominal_heading_sim)
        freq = freq_nominal
        commanded_heading_sim = nominal_heading_sim

        if self.model is not None:
            obs_vec = self._build_observation(
                robot_pos_xy,
                robot_vel_xy,
                self.goal_px,
                active_obstacles,
                self.current_path_px,
            )
            action = self._predict_with_model(obs_vec)
            action = np.asarray(action, dtype=np.float32).reshape(-1)

            if action.size < 2:
                action = np.zeros((2,), dtype=np.float32)

            speed_scale = 1.0 + max(-1.0, min(1.0, float(action[0])))
            speed_scale = max(self.rl_min_speed_scale, min(self.rl_max_speed_scale, speed_scale))

            heading_delta = max(-1.0, min(1.0, float(action[1]))) * self.rl_heading_delta_max_rad

            cmd_speed_um_s = max(0.0, min(self.max_freq * self.v_per_hz_um_s, nominal_speed_um_s * speed_scale))
            cmd_heading_sim = nominal_heading_sim + heading_delta
            commanded_heading_sim = cmd_heading_sim
            alpha = self._field_alpha_from_sim_heading(cmd_heading_sim)
            freq = max(0.0, min(self.max_freq, cmd_speed_um_s / max(self.v_per_hz_um_s, 1e-6)))
            self.last_cmd_speed_um_s = cmd_speed_um_s
            self.prev_action = action[:2].copy()
        else:
            self.last_cmd_speed_um_s = nominal_speed_um_s
            self.prev_action = np.zeros((2,), dtype=np.float32)

        self.last_heading_rad = float(commanded_heading_sim)
        speed_px = math.hypot(robot_vel_xy[0], robot_vel_xy[1])
        self.last_robot_speed_um_s = speed_px * self.pix2metric
        self._draw_path_and_goal(frame)
        self._frame_counter += 1

        return frame, (0.0, 0.0, 0.0, alpha, 0.0, freq, 0.0, 0.0)
