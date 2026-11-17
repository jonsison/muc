from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RealExperimentCalibration:
    """
    Data-driven environment defaults distilled from RLdata.xlsx.

    Summary of the measured real-world data used for calibration:
    - pixel2um = 0.345 um/px
    - median dt ~= 0.04164 s, so we use 24 Hz (dt = 1/24 s)
    - rolling frequency was 10 Hz for the motion segment
    - mean free-speed at 10 Hz ~= 99 um/s
    - equivalent robot radius from tracked area ~= 10.7 um
    - startup speed response tau ~= 0.58 s

    A few navigation thresholds are still heuristic because RLdata.xlsx only
    contains free-motion robot trajectories, not obstacle interactions. For
    those, we preserve the previous environment's physical meaning while
    updating the camera scale and actuation dynamics.
    """

    dataset_name: str = "RLdata.xlsx"

    # Camera / rendering
    pixel2um: float = 0.345
    width_px: int = 1224
    height_px: int = 1024
    view_scale: float = 0.5
    dt_s: float = 1.0 / 24.0
    video_fps: float = 24.0
    csv_hz: float = 24.0

    # Geometry
    robot_radius_um: float = 10.7
    cell_radius_um: float = 10.7

    # Free rolling calibration from the 10 Hz segment
    nominal_frequency_hz: float = 10.0
    v_per_hz_um_s: float = 9.9
    base_speed_um_s: float = 99.0
    cell_speed_min_um_s: float = 0.0
    cell_speed_max_um_s: float = 99.0

    # Real actuation / tracking variability
    action_noise: float = 0.05
    robot_speed_response_tau_s: float = 0.58

    # No measurable background flow was encoded in RLdata.xlsx
    flow_enabled: bool = False
    flow_init_min: float = 0.0
    flow_init_max: float = 0.0
    flow_min: float = 0.0
    flow_max: float = 0.0
    flow_tau: float = 1.2
    flow_noise_sigma: float = 0.0

    # Navigation / obstacle settings
    # lookahead is in screen px; with view_scale=0.5 this is ~24 raw-camera px
    lookahead_screen_px: float = 12.0
    reach_thresh_px: float = 8.0
    cell_margin_px: float = 14.0
    rl_safe_clearance_px: float = 14.0
    slowdown_clearance_px: float = 21.0

    # Time-based limits are stretched by ~24/20 to preserve duration in seconds
    max_episode_steps: int = 720
    low_progress_threshold_px: float = 0.15
    stuck_progress_threshold_px: float = 0.15
    stuck_patience_steps: int = 72

    # Reward scaling retuned for the faster, finer-resolution camera domain
    reward_progress_scale: float = 0.25
    reward_step_penalty: float = 0.01
    reward_near_obstacle_scale: float = 0.06
    reward_closing_risk_scale: float = 0.15
    reward_safe_slowdown_scale: float = 0.05
    ttc_horizon_s: float = 0.75
    reward_heading_delta_scale: float = 0.02
    reward_action_smoothness_scale: float = 0.02
    reward_low_progress_penalty: float = 0.05
    success_reward: float = 30.0
    collision_penalty: float = 25.0

    # Other physical guard distances still expressed in world px
    success_r_px: float = 2.0
    contact_guard_px: float = 3.0
    spawn_margin_px: float = 10.0
    poiseuille_um_s_center: float = 0.0


CALIBRATION = RealExperimentCalibration()

CALIBRATED_RESIDUAL_CFG = dict(
    rl_heading_delta_max_rad=1.0471975511965976,
    rl_min_speed_scale=0.0,
    rl_max_speed_scale=2.0,
    rl_safe_clearance_px=CALIBRATION.rl_safe_clearance_px,
    reward_progress_scale=CALIBRATION.reward_progress_scale,
    reward_step_penalty=CALIBRATION.reward_step_penalty,
    reward_near_obstacle_scale=CALIBRATION.reward_near_obstacle_scale,
    reward_closing_risk_scale=CALIBRATION.reward_closing_risk_scale,
    reward_safe_slowdown_scale=CALIBRATION.reward_safe_slowdown_scale,
    ttc_horizon_s=CALIBRATION.ttc_horizon_s,
    slowdown_clearance_px=CALIBRATION.slowdown_clearance_px,
    reward_heading_delta_scale=CALIBRATION.reward_heading_delta_scale,
    reward_action_smoothness_scale=CALIBRATION.reward_action_smoothness_scale,
    reward_low_progress_penalty=CALIBRATION.reward_low_progress_penalty,
    low_progress_threshold_px=CALIBRATION.low_progress_threshold_px,
    success_reward=CALIBRATION.success_reward,
    collision_penalty=CALIBRATION.collision_penalty,
    stuck_progress_threshold_px=CALIBRATION.stuck_progress_threshold_px,
    stuck_patience_steps=CALIBRATION.stuck_patience_steps,
)
