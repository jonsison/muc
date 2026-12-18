from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


LEGACY_ACTION_HEADER = [
    "Frame",
    "Bx",
    "By",
    "Bz",
    "Alpha",
    "Gamma",
    "Rolling Frequency",
    "Psi",
    "Acoustic Frequency",
]

EXTENDED_ACTION_HEADER = [
    "Frame",
    "Time(s)",
    "Bx (%)",
    "By (%)",
    "Bz (%)",
    "Alpha (rad)",
    "Gamma (rad)",
    "Rolling Frequency (Hz)",
    "Psi (rad)",
    "Acoustic Frequency (Hz)",
    "Motion Heading (rad)",
    "State",
    "Segment",
    "Protocol",
    "Note",
    "Equal Field?",
]


@dataclass(frozen=True)
class ProtocolSample:
    frame: int
    time_s: float
    bx: float
    by: float
    bz: float
    alpha_rad: float
    gamma_rad: float
    rolling_frequency_hz: float
    psi_rad: float
    acoustic_frequency_hz: float
    motion_heading_rad: float
    state: str
    segment: str
    protocol: str
    note: str = ""
    equal_field: Optional[bool] = None


@dataclass(frozen=True)
class ProtocolSegment:
    name: str
    state: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    frequency_hz: float
    heading_rad: Optional[float] = None
    note: str = ""


@dataclass
class ExperimentProtocol:
    name: str
    fps: float = 24.0
    gamma_rad: float = math.pi / 2.0
    psi_rad: float = math.pi / 2.0
    bx: float = 0.0
    by: float = 0.0
    bz: float = 0.0
    acoustic_frequency_hz: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)
    samples: List[ProtocolSample] = field(default_factory=list)
    segments: List[ProtocolSegment] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        if self.metadata.get("playback_mode") == "realtime":
            scheduled_duration = self.metadata.get("duration_s")
            if isinstance(scheduled_duration, (int, float)):
                return float(scheduled_duration)
        return len(self.samples) / max(self.fps, 1e-9)

    def add_hold(self, duration_s: float, *, state: str = "idle", segment: str = "hold", note: str = "") -> None:
        self.add_constant_heading(
            duration_s,
            heading_rad=0.0,
            frequency_hz=0.0,
            state=state,
            segment=segment,
            note=note,
        )

    def add_constant_heading(
        self,
        duration_s: float,
        *,
        heading_rad: float,
        frequency_hz: float,
        state: str,
        segment: str,
        note: str = "",
    ) -> None:
        headings = [float(heading_rad)] * _duration_to_frames(duration_s, self.fps)
        self._append_heading_samples(headings, frequency_hz=frequency_hz, state=state, segment=segment, note=note)

    def add_heading_sweep(
        self,
        *,
        headings_rad: Sequence[float],
        frequency_hz: float,
        dwell_s: float,
        rest_s: float = 0.4,
        state: str = "free",
        segment_prefix: str = "heading_sweep",
    ) -> None:
        for idx, heading_rad in enumerate(headings_rad):
            self.add_hold(rest_s, state="idle", segment=f"{segment_prefix}_{idx:02d}_pre")
            self.add_constant_heading(
                dwell_s,
                heading_rad=heading_rad,
                frequency_hz=frequency_hz,
                state=state,
                segment=f"{segment_prefix}_{idx:02d}",
                note=f"heading={heading_rad:.4f}, frequency={frequency_hz:.2f}",
            )

    def add_frequency_sweep(
        self,
        *,
        frequencies_hz: Sequence[float],
        heading_rad: float,
        dwell_s: float,
        rest_s: float = 0.4,
        state: str = "free",
        segment_prefix: str = "frequency_sweep",
    ) -> None:
        for idx, frequency_hz in enumerate(frequencies_hz):
            self.add_hold(rest_s, state="idle", segment=f"{segment_prefix}_{idx:02d}_pre")
            self.add_constant_heading(
                dwell_s,
                heading_rad=heading_rad,
                frequency_hz=frequency_hz,
                state=state,
                segment=f"{segment_prefix}_{idx:02d}",
                note=f"heading={heading_rad:.4f}, frequency={frequency_hz:.2f}",
            )

    def add_stop_go(
        self,
        *,
        heading_rad: float,
        frequency_hz: float,
        cycles: int,
        off_s: float = 1.0,
        on_s: float = 1.5,
        state: str = "free",
        segment_prefix: str = "stop_go",
    ) -> None:
        for idx in range(int(cycles)):
            self.add_hold(off_s, state="idle", segment=f"{segment_prefix}_{idx:02d}_off_before")
            self.add_constant_heading(
                on_s,
                heading_rad=heading_rad,
                frequency_hz=frequency_hz,
                state=state,
                segment=f"{segment_prefix}_{idx:02d}_on",
                note=f"stop-go pulse frequency={frequency_hz:.2f}",
            )
            self.add_hold(off_s, state="idle", segment=f"{segment_prefix}_{idx:02d}_off_after")

    def add_parametric_path(
        self,
        *,
        points: Sequence[Tuple[float, float]],
        duration_s: float,
        frequency_hz: float,
        state: str,
        segment: str,
        note: str = "",
    ) -> None:
        frames = _duration_to_frames(duration_s, self.fps)
        if len(points) < 2 or frames <= 0:
            return
        headings: List[float] = []
        for frame_idx in range(frames):
            t = frame_idx / max(frames - 1, 1)
            path_idx = min(int(t * (len(points) - 1)), len(points) - 2)
            x0, y0 = points[path_idx]
            x1, y1 = points[path_idx + 1]
            headings.append(math.atan2(y1 - y0, x1 - x0))
        self._append_heading_samples(headings, frequency_hz=frequency_hz, state=state, segment=segment, note=note)

    def write_workbook(self, path: Path) -> None:
        try:
            import openpyxl
        except ImportError as exc:
            raise RuntimeError("Writing experiment protocol workbooks requires openpyxl.") from exc

        path.parent.mkdir(parents=True, exist_ok=True)
        workbook = openpyxl.Workbook()
        legacy = workbook.active
        legacy.title = "Sheet1"
        legacy.append(LEGACY_ACTION_HEADER)
        for sample in self.samples:
            legacy.append(
                [
                    sample.frame,
                    sample.bx,
                    sample.by,
                    sample.bz,
                    sample.alpha_rad,
                    sample.gamma_rad,
                    sample.rolling_frequency_hz,
                    sample.psi_rad,
                    sample.acoustic_frequency_hz,
                ]
            )

        extended = workbook.create_sheet("Protocol Actions")
        extended.append(EXTENDED_ACTION_HEADER)
        for sample in self.samples:
            extended.append(
                [
                    sample.frame,
                    sample.time_s,
                    sample.bx,
                    sample.by,
                    sample.bz,
                    sample.alpha_rad,
                    sample.gamma_rad,
                    sample.rolling_frequency_hz,
                    sample.psi_rad,
                    sample.acoustic_frequency_hz,
                    sample.motion_heading_rad,
                    sample.state,
                    sample.segment,
                    sample.protocol,
                    sample.note,
                    int(sample.equal_field) if sample.equal_field is not None else None,
                ]
            )

        segments = workbook.create_sheet("Segments")
        segments.append(
            [
                "Name",
                "State",
                "Start Frame",
                "End Frame",
                "Start Time(s)",
                "End Time(s)",
                "Frequency (Hz)",
                "Heading (rad)",
                "Note",
            ]
        )
        for segment in self.segments:
            segments.append(
                [
                    segment.name,
                    segment.state,
                    segment.start_frame,
                    segment.end_frame,
                    segment.start_time_s,
                    segment.end_time_s,
                    segment.frequency_hz,
                    segment.heading_rad,
                    segment.note,
                ]
            )

        metadata = workbook.create_sheet("Metadata")
        metadata.append(["Key", "Value"])
        for key, value in self._metadata_for_export().items():
            metadata.append([key, json.dumps(value) if isinstance(value, (dict, list)) else value])

        workbook.save(path)

    def write_manifest(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": self._metadata_for_export(),
            "segments": [asdict(segment) for segment in self.segments],
            "legacy_action_header": LEGACY_ACTION_HEADER,
            "extended_action_header": EXTENDED_ACTION_HEADER,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf8")

    def _append_heading_samples(
        self,
        headings_rad: Sequence[float],
        *,
        frequency_hz: float,
        state: str,
        segment: str,
        note: str,
    ) -> None:
        if not headings_rad:
            return
        start_frame = len(self.samples) + 1
        start_time = (start_frame - 1) / max(self.fps, 1e-9)
        for heading_rad in headings_rad:
            frame = len(self.samples) + 1
            time_s = (frame - 1) / max(self.fps, 1e-9)
            self.samples.append(
                ProtocolSample(
                    frame=frame,
                    time_s=time_s,
                    bx=self.bx,
                    by=self.by,
                    bz=self.bz,
                    alpha_rad=alpha_from_motion_heading(heading_rad),
                    gamma_rad=self.gamma_rad,
                    rolling_frequency_hz=float(frequency_hz),
                    psi_rad=self.psi_rad,
                    acoustic_frequency_hz=self.acoustic_frequency_hz,
                    motion_heading_rad=wrap_angle(heading_rad),
                    state=state,
                    segment=segment,
                    protocol=self.name,
                    note=note,
                )
            )
        end_frame = len(self.samples)
        end_time = end_frame / max(self.fps, 1e-9)
        representative_heading = wrap_angle(headings_rad[0]) if headings_rad else None
        self.segments.append(
            ProtocolSegment(
                name=segment,
                state=state,
                start_frame=start_frame,
                end_frame=end_frame,
                start_time_s=start_time,
                end_time_s=end_time,
                frequency_hz=float(frequency_hz),
                heading_rad=representative_heading,
                note=note,
            )
        )

    def _metadata_for_export(self) -> Dict[str, object]:
        payload = {
            "name": self.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fps": self.fps,
            "duration_s": self.duration_s,
            "sample_count": len(self.samples),
            "segment_count": len(self.segments),
            "alpha_convention": "Alpha is the GUI/controller command before apply_actions adds roll/push hardware offset.",
            "motion_heading_convention": "0 rad points +x in image coordinates; +pi/2 points +y/down.",
        }
        payload.update(self.metadata)
        return payload


def alpha_from_motion_heading(heading_rad: float) -> float:
    """Convert an image-plane motion heading to the GUI/controller Alpha value."""

    return wrap_angle(math.atan2(-math.sin(heading_rad), math.cos(heading_rad)))


def wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def regular_headings(count: int = 8) -> List[float]:
    return [2.0 * math.pi * idx / count for idx in range(count)]


def square_path(side_px: float = 220.0) -> List[Tuple[float, float]]:
    half = side_px / 2.0
    return [(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]


def circle_path(radius_px: float = 120.0, samples: int = 240) -> List[Tuple[float, float]]:
    return [
        (radius_px * math.cos(theta), radius_px * math.sin(theta))
        for theta in _linspace(0.0, 2.0 * math.pi, samples)
    ]


def figure_eight_path(width_px: float = 280.0, samples: int = 320) -> List[Tuple[float, float]]:
    a = width_px / 2.0
    return [
        (
            a * math.sin(theta),
            0.55 * a * math.sin(2.0 * theta),
        )
        for theta in _linspace(0.0, 2.0 * math.pi, samples)
    ]


def raster_path(width_px: float = 360.0, height_px: float = 220.0, rows: int = 5) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    half_w = width_px / 2.0
    half_h = height_px / 2.0
    for row_idx in range(max(2, rows)):
        y = -half_h + row_idx * (height_px / max(rows - 1, 1))
        if row_idx % 2 == 0:
            points.append((-half_w, y))
            points.append((half_w, y))
        else:
            points.append((half_w, y))
            points.append((-half_w, y))
    return points


def build_standard_protocols(fps: float = 24.0) -> List[ExperimentProtocol]:
    frequencies = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    cardinal = [0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi]
    headings = regular_headings(8)

    drift = ExperimentProtocol(
        "robot_static_drift",
        fps=fps,
        metadata={
            "purpose": "robot present, zero command; estimate drift and tracking noise",
            "scene": "robot only or robot far from cells",
        },
    )
    drift.add_hold(120.0, state="drift", segment="zero_command_drift")

    cell_drift = ExperimentProtocol(
        "cell_passive_drift",
        fps=fps,
        metadata={
            "purpose": "cells present, zero command; estimate passive cell drift and tracking noise",
            "scene": "track one or more cells; robot absent, untracked, or far from cells",
        },
    )
    cell_drift.add_hold(180.0, state="cell_drift", segment="zero_command_cell_drift")

    free_sweep = ExperimentProtocol(
        "free_motion_heading_frequency_sweep",
        fps=fps,
        metadata={
            "purpose": "free robot speed-frequency and heading calibration without cells",
            "scene": "no cells in field of view",
        },
    )
    free_sweep.add_hold(2.0, state="idle", segment="pre_roll_baseline")
    for frequency in frequencies:
        free_sweep.add_heading_sweep(
            headings_rad=headings,
            frequency_hz=frequency,
            dwell_s=2.0,
            rest_s=0.5,
            state="free",
            segment_prefix=f"freq_{int(frequency):02d}hz_heading",
        )
    free_sweep.add_hold(2.0, state="idle", segment="post_roll_baseline")

    stop_go = ExperimentProtocol(
        "stop_go_response",
        fps=fps,
        metadata={
            "purpose": "estimate actuation lag, acceleration response, and stop relaxation",
            "scene": "robot only, no cells",
        },
    )
    stop_go.add_hold(2.0, state="idle", segment="pre_stop_go_baseline")
    for frequency in [4.0, 8.0, 12.0, 15.0]:
        for heading in cardinal:
            stop_go.add_stop_go(
                heading_rad=heading,
                frequency_hz=frequency,
                cycles=3,
                off_s=0.8,
                on_s=1.5,
                state="free",
                segment_prefix=f"freq_{int(frequency):02d}hz_heading_{int(math.degrees(heading))}",
            )
    stop_go.add_hold(2.0, state="idle", segment="post_stop_go_baseline")

    curves = ExperimentProtocol(
        "free_motion_predefined_trajectories",
        fps=fps,
        metadata={
            "purpose": "excite curved heading changes with no cells",
            "scene": "no cells in field of view",
        },
    )
    for frequency in [6.0, 10.0, 15.0]:
        curves.add_hold(1.0, state="idle", segment=f"circle_{int(frequency)}hz_pre")
        curves.add_parametric_path(
            points=circle_path(),
            duration_s=16.0,
            frequency_hz=frequency,
            state="free",
            segment=f"circle_{int(frequency)}hz",
            note="open-loop tangent headings for circular excitation",
        )
        curves.add_hold(1.0, state="idle", segment=f"figure8_{int(frequency)}hz_pre")
        curves.add_parametric_path(
            points=figure_eight_path(),
            duration_s=18.0,
            frequency_hz=frequency,
            state="free",
            segment=f"figure8_{int(frequency)}hz",
            note="open-loop tangent headings for figure-eight excitation",
        )
        curves.add_hold(1.0, state="idle", segment=f"square_{int(frequency)}hz_pre")
        curves.add_parametric_path(
            points=square_path(),
            duration_s=14.0,
            frequency_hz=frequency,
            state="free",
            segment=f"square_{int(frequency)}hz",
            note="open-loop square path heading excitation",
        )

    threading = ExperimentProtocol(
        "multi_cell_threading_open_loop",
        fps=fps,
        metadata={
            "purpose": "robot passes through sparse/dense cells without closed-loop pushing",
            "scene": "place multiple cells across the planned raster path",
        },
    )
    for frequency in [4.0, 8.0, 12.0]:
        threading.add_hold(1.5, state="idle", segment=f"raster_{int(frequency)}hz_pre")
        threading.add_parametric_path(
            points=raster_path(),
            duration_s=28.0,
            frequency_hz=frequency,
            state="thread",
            segment=f"raster_{int(frequency)}hz",
            note="open-loop raster through multi-cell scene",
        )
    threading.add_hold(2.0, state="idle", segment="post_threading_baseline")

    return [drift, cell_drift, free_sweep, stop_go, curves, threading]


def build_magnetic_pulse_protocol() -> ExperimentProtocol:
    """Build a 24-hour, time-based protocol with alternating 1 Hz x-axis pulses."""

    protocol = ExperimentProtocol(
        "magnetic_pulse_x_24h",
        fps=24.0,
        metadata={
            "playback_mode": "realtime",
            "duration_s": 24.0 * 60.0 * 60.0,
            "purpose": "50% x-axis field alternating every 0.5 s for 1 h every 4 h",
            "field_strength_percent": 50,
            "field_units": "percent",
            "direction_toggle_hz": 1.0,
            "rolling_frequency_hz": 0.0,
            "direction_half_period_s": 0.5,
            "pulse_duration_s": 3600.0,
            "cycle_period_s": 14400.0,
            "equal_field": True,
        },
    )
    total_duration_s = 24.0 * 60.0 * 60.0
    pulse_duration_s = 60.0 * 60.0
    cycle_period_s = 4.0 * 60.0 * 60.0
    direction_half_period_s = 0.5
    pulse_count = int(pulse_duration_s / direction_half_period_s)

    def append_action(time_s: float, *, field_x: float, state: str, segment: str, note: str) -> None:
        frame = len(protocol.samples) + 1
        protocol.samples.append(
            ProtocolSample(
                frame=frame,
                time_s=time_s,
                bx=field_x,
                by=0.0,
                bz=0.0,
                alpha_rad=0.0,
                gamma_rad=math.pi / 2.0,
                rolling_frequency_hz=0.0,
                psi_rad=math.pi / 2.0,
                acoustic_frequency_hz=0.0,
                motion_heading_rad=0.0,
                state=state,
                segment=segment,
                protocol=protocol.name,
                note=note,
                equal_field=True,
            )
        )

    for cycle_start_s in range(0, int(total_duration_s), int(cycle_period_s)):
        for pulse_idx in range(pulse_count):
            pulse_start_s = cycle_start_s + pulse_idx * direction_half_period_s
            sign = 1.0 if pulse_idx % 2 == 0 else -1.0
            append_action(
                pulse_start_s,
                field_x=sign * 50.0,
                state="pulse",
                segment="pulse_on",
                note="+x" if sign > 0 else "-x",
            )
        append_action(
            cycle_start_s + pulse_duration_s,
            field_x=0.0,
            state="idle",
            segment="pulse_off",
            note="field off for remainder of 4-hour cycle",
        )

    append_action(
        total_duration_s,
        field_x=0.0,
        state="complete",
        segment="protocol_complete",
        note="24-hour schedule complete",
    )
    return protocol


def write_standard_collection(output_dir: Path, *, fps: float = 24.0) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    manifest_rows = []
    for protocol in build_standard_protocols(fps=fps):
        workbook_path = output_dir / f"{protocol.name}.xlsx"
        manifest_path = output_dir / f"{protocol.name}.json"
        protocol.write_workbook(workbook_path)
        protocol.write_manifest(manifest_path)
        written.extend([workbook_path, manifest_path])
        manifest_rows.append(
            {
                "name": protocol.name,
                "workbook": workbook_path.name,
                "manifest": manifest_path.name,
                "duration_s": protocol.duration_s,
                "sample_count": len(protocol.samples),
            }
        )

    collection_manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "fps": fps,
        "protocols": manifest_rows,
        "next_step": "Run each workbook as an open-loop action protocol while recording video and tracking data.",
    }
    collection_path = output_dir / "collection_manifest.json"
    collection_path.write_text(json.dumps(collection_manifest, indent=2), encoding="utf8")
    written.append(collection_path)
    return written


def _duration_to_frames(duration_s: float, fps: float) -> int:
    return max(1, int(round(max(0.0, duration_s) * max(fps, 1e-9))))


def _linspace(start: float, stop: float, count: int) -> List[float]:
    if count <= 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + idx * step for idx in range(count)]
