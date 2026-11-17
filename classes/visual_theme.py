from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np

INK = (30, 24, 18)
TEXT_PRIMARY = (236, 241, 246)
TEXT_SECONDARY = (208, 217, 224)
ROBOT = (255, 228, 104)
ROBOT_SOFT = (255, 244, 188)
CELL = (116, 132, 255)
CELL_SOFT = (170, 186, 255)
CELL_TRAIL = (72, 92, 255)
CELL_TRAIL_SOFT = (150, 176, 255)
PATH = (255, 164, 48)
PATH_SOFT = (255, 205, 118)
SCALE = (214, 224, 230)
ZOOM = (194, 220, 176)
OBSTACLE = (48, 39, 32)


def _pt(point: Sequence[float]) -> Tuple[int, int]:
    return (int(round(float(point[0]))), int(round(float(point[1]))))


def _mix_color(color_a, color_b, t: float):
    tt = max(0.0, min(1.0, float(t)))
    return tuple(
        int(round((1.0 - tt) * float(a) + tt * float(b)))
        for a, b in zip(color_a, color_b)
    )


def draw_shadowed_text(
    frame,
    text: str,
    origin: Tuple[int, int],
    color=TEXT_PRIMARY,
    font_scale: float = 1.0,
    thickness: int = 2,
) -> None:
    cv2.putText(
        frame,
        text,
        (int(origin[0]) + 2, int(origin[1]) + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        INK,
        max(1, thickness + 2),
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (int(origin[0]), int(origin[1])),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        max(1, thickness),
        cv2.LINE_AA,
    )


def draw_glow_point(
    frame,
    center: Sequence[float],
    color,
    radius: int = 4,
    glow_radius: int = 12,
    glow_alpha: float = 0.18,
    core_color=TEXT_PRIMARY,
) -> None:
    xy = _pt(center)
    halo_color = _mix_color(INK, color, max(0.2, min(0.9, float(glow_alpha) * 2.4)))
    cv2.circle(frame, xy, max(int(radius) + 3, int(glow_radius * 0.55)), halo_color, 1, cv2.LINE_AA)
    cv2.circle(frame, xy, max(1, int(radius) + 1), color, -1, cv2.LINE_AA)
    cv2.circle(frame, xy, max(1, int(radius * 0.55)), core_color, -1, cv2.LINE_AA)


def draw_soft_polyline(
    frame,
    points,
    color,
    thickness: int = 2,
    alpha: float = 0.7,
) -> None:
    pts = [_pt(point) for point in points]
    if len(pts) < 2:
        return

    pts_arr = np.asarray(pts, dtype=np.int32)
    under_color = _mix_color(INK, color, max(0.18, min(0.95, float(alpha))))
    cv2.polylines(frame, [pts_arr], False, under_color, max(1, int(thickness) + 2), cv2.LINE_AA)
    cv2.polylines(frame, [pts_arr], False, color, max(1, int(thickness)), cv2.LINE_AA)


def draw_soft_arrow(
    frame,
    start: Sequence[float],
    end: Sequence[float],
    color,
    thickness: int = 2,
    alpha: float = 0.8,
) -> None:
    under_color = _mix_color(INK, color, max(0.18, min(0.95, float(alpha))))
    cv2.arrowedLine(frame, _pt(start), _pt(end), under_color, max(1, int(thickness) + 2), cv2.LINE_AA, tipLength=0.18)
    cv2.arrowedLine(frame, _pt(start), _pt(end), color, max(1, int(thickness)), cv2.LINE_AA, tipLength=0.18)


def draw_soft_rect(
    frame,
    top_left: Sequence[float],
    bottom_right: Sequence[float],
    color,
    thickness: int = 2,
    alpha: float = 0.72,
) -> None:
    under_color = _mix_color(INK, color, max(0.18, min(0.95, float(alpha))))
    cv2.rectangle(frame, _pt(top_left), _pt(bottom_right), under_color, max(1, int(thickness) + 2), cv2.LINE_AA)
    cv2.rectangle(frame, _pt(top_left), _pt(bottom_right), color, max(1, int(thickness)), cv2.LINE_AA)


def draw_fading_trail(
    frame,
    points,
    color,
    tail_length: int = 40,
    min_alpha: float = 0.04,
    max_alpha: float = 0.82,
    min_thickness: int = 1,
    max_thickness: int = 5,
) -> None:
    pts = [_pt(point) for point in points[-max(0, int(tail_length) + 1) :]]
    if len(pts) < 2:
        return

    denom = max(1, len(pts) - 1)
    for idx in range(1, len(pts)):
        t = float(idx) / float(denom)
        alpha = float(min_alpha) + (float(max_alpha) - float(min_alpha)) * (t ** 1.8)
        thickness = int(round(float(min_thickness) + (float(max_thickness) - float(min_thickness)) * (t ** 1.35)))
        seg_color = _mix_color(INK, color, alpha)
        cv2.line(frame, pts[idx - 1], pts[idx], seg_color, max(1, thickness), cv2.LINE_AA)


def draw_gradient_polyline(
    frame,
    points,
    start_color,
    end_color,
    min_thickness: int = 1,
    max_thickness: int = 2,
) -> None:
    pts = [_pt(point) for point in points]
    if len(pts) < 2:
        return

    denom = max(1, len(pts) - 1)
    for idx in range(1, len(pts)):
        t = float(idx) / float(denom)
        thickness = int(round(float(min_thickness) + (float(max_thickness) - float(min_thickness)) * t))
        seg_color = _mix_color(start_color, end_color, t)
        cv2.line(frame, pts[idx - 1], pts[idx], seg_color, max(1, thickness), cv2.LINE_AA)
