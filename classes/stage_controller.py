from dataclasses import dataclass
import time
from typing import Callable, Dict, Iterable, Optional, Tuple

import serial
from serial import SerialException


MICROSTEP_SIZE_MM = 0.0001905
DEFAULT_UNITS_PER_MM = 1.0 / MICROSTEP_SIZE_MM
SAFETY_EPSILON_MM = 0.002
ZABER_TIMEBASE_S = 1.6384


class StageError(Exception):
    """Base class for stage control failures."""


class StageConnectionError(StageError):
    """Raised when the stage serial connection cannot be opened."""


class StageLimitError(StageError):
    """Raised when a stage position is unsafe or unknown."""


@dataclass(frozen=True)
class ZaberAxisConfig:
    name: str
    device: int
    axis: int
    min_mm: float
    max_mm: float
    units_per_mm: float = DEFAULT_UNITS_PER_MM

    def clamp(self, value_mm: float) -> float:
        return max(self.min_mm, min(self.max_mm, float(value_mm)))

    def to_native(self, value_mm: float) -> int:
        return int(round(float(value_mm) * self.units_per_mm))

    def from_native(self, value_native: int) -> float:
        return float(value_native) / self.units_per_mm

    def speed_to_native(self, speed_mm_s: float) -> int:
        microstep_mm = 1.0 / self.units_per_mm
        return max(1, int(round(abs(float(speed_mm_s)) * ZABER_TIMEBASE_S / microstep_mm)))

    def accel_to_native(self, accel_mm_s2: float) -> int:
        microstep_mm = 1.0 / self.units_per_mm
        return max(1, int(round(abs(float(accel_mm_s2)) * (ZABER_TIMEBASE_S ** 2) / (microstep_mm * 10000.0))))


@dataclass
class ZaberResponse:
    device: int
    axis: int
    status: str
    state: str
    warning: str
    data: str
    raw: str

    @property
    def ok(self) -> bool:
        return self.status == "OK"


class ZaberStageController:
    """
    Minimal Zaber ASCII controller for two daisy-chained single-axis stages.

    The devices in this setup are X-LSM100B-E03 and X-LSM050B-E03. Their
    default microstep size is 0.1905 um, so ASCII absolute positions are native
    microsteps converted from millimetres here.
    """

    def __init__(
        self,
        printer: Callable[[str], None],
        port: str,
        baudrate: int = 115200,
        axes: Optional[Iterable[ZaberAxisConfig]] = None,
        timeout_s: float = 0.35,
    ):
        self.printer = printer
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self.serial_conn: Optional[serial.Serial] = None
        self.axes: Dict[str, ZaberAxisConfig] = {
            axis.name: axis
            for axis in (
                axes
                if axes is not None
                else (
                    ZaberAxisConfig("top", device=1, axis=1, min_mm=60.0, max_mm=101.6),
                    ZaberAxisConfig("bottom", device=2, axis=1, min_mm=0.0, max_mm=17.0),
                )
            )
        }
        self.position_mm: Dict[str, float] = {}

    @property
    def connected(self) -> bool:
        return self.serial_conn is not None and self.serial_conn.is_open

    def connect(self) -> None:
        if self.connected:
            return
        try:
            self.serial_conn = serial.Serial(
                self.port,
                baudrate=self.baudrate,
                timeout=self.timeout_s,
                write_timeout=self.timeout_s,
            )
        except (OSError, SerialException) as exc:
            self.serial_conn = None
            raise StageConnectionError(
                f"Could not open stage port {self.port}: {exc}. Close Zaber Launcher or any other program using this port."
            ) from exc

        time.sleep(0.1)
        try:
            self.refresh_positions()
        except Exception:
            self.close(stop=False)
            raise

        top = self.position_mm.get("top")
        bottom = self.position_mm.get("bottom")
        self.printer("Stage connected on {}. top={:.3f} mm, bottom={:.3f} mm".format(self.port, top, bottom))

    def close(self, stop: bool = True) -> None:
        if self.serial_conn is None:
            return
        try:
            if stop and self.serial_conn.is_open:
                self.stop_all()
        except Exception:
            pass
        try:
            self.serial_conn.close()
        finally:
            self.serial_conn = None

    def stop_all(self) -> None:
        for axis in self.axes.values():
            try:
                self._send(axis, "stop")
            except Exception:
                pass

    def refresh_positions(self) -> Dict[str, float]:
        for name, axis in self.axes.items():
            native_pos = int(self._send(axis, "get pos").data.split()[0])
            pos_mm = axis.from_native(native_pos)
            if pos_mm < axis.min_mm - SAFETY_EPSILON_MM or pos_mm > axis.max_mm + SAFETY_EPSILON_MM:
                raise StageLimitError(
                    "{} stage is at {:.3f} mm, outside safe range {:.3f}-{:.3f} mm. Move it into range before enabling follow.".format(
                        axis.name,
                        pos_mm,
                        axis.min_mm,
                        axis.max_mm,
                    )
                )
            self.position_mm[name] = axis.clamp(pos_mm)
        return dict(self.position_mm)

    def move_absolute_mm(
        self,
        name: str,
        target_mm: float,
        maxspeed_mm_s: Optional[float] = None,
        accel_mm_s2: Optional[float] = None,
    ) -> Tuple[float, bool]:
        axis = self.axes[name]
        safe_target = axis.clamp(target_mm)
        command = "move abs {}".format(axis.to_native(safe_target))
        if maxspeed_mm_s is not None:
            command += " {}".format(axis.speed_to_native(maxspeed_mm_s))
            if accel_mm_s2 is not None:
                command += " {}".format(axis.accel_to_native(accel_mm_s2))
        response = self._send(axis, command)
        if not response.ok:
            raise StageError("{} move rejected: {}".format(axis.name, response.raw))
        self.position_mm[name] = safe_target
        return safe_target, safe_target != float(target_mm)

    def move_relative_mm(
        self,
        name: str,
        delta_mm: float,
        maxspeed_mm_s: Optional[float] = None,
        accel_mm_s2: Optional[float] = None,
    ) -> Tuple[float, bool]:
        if name not in self.position_mm:
            self.refresh_positions()
        current = float(self.position_mm[name])
        return self.move_absolute_mm(name, current + float(delta_mm), maxspeed_mm_s=maxspeed_mm_s, accel_mm_s2=accel_mm_s2)

    def _send(self, axis: ZaberAxisConfig, command: str) -> ZaberResponse:
        if not self.connected:
            raise StageConnectionError("Stage port is not connected.")

        serial_conn = self.serial_conn
        serial_conn.reset_input_buffer()
        serial_conn.write("/{} {} {}\r\n".format(axis.device, axis.axis, command).encode("ascii"))
        serial_conn.flush()

        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            raw_bytes = serial_conn.readline()
            if not raw_bytes:
                continue
            raw = raw_bytes.decode("ascii", errors="replace").strip()
            if not raw or not raw.startswith("@"):
                continue
            response = self._parse_response(raw)
            if response.device != axis.device or response.axis != axis.axis:
                continue
            if response.warning == "WR":
                raise StageLimitError(
                    "{} stage has no reference position. Home it in Zaber Launcher before using Center Follow.".format(axis.name)
                )
            if not response.ok:
                raise StageError("{} command rejected: {}".format(axis.name, raw))
            return response

        raise StageConnectionError("No reply from {} stage on {}.".format(axis.name, self.port))

    @staticmethod
    def _parse_response(raw: str) -> ZaberResponse:
        parts = raw.split(maxsplit=5)
        if len(parts) < 6 or not parts[0].startswith("@"):
            raise StageConnectionError("Unexpected Zaber response: {}".format(raw))
        return ZaberResponse(
            device=int(parts[0][1:]),
            axis=int(parts[1]),
            status=parts[2],
            state=parts[3],
            warning=parts[4],
            data=parts[5],
            raw=raw,
        )


class StageCenterFollower:
    """Simple image-center feedback for the two linear stages."""

    def __init__(
        self,
        controller: ZaberStageController,
        printer: Callable[[str], None],
        x_axis_name: str = "top",
        y_axis_name: str = "bottom",
        x_sign: float = 1.0,
        y_sign: float = -1.0,
        gain: float = 0.5,
        deadband_px: float = 35.0,
        max_step_mm: float = 0.01,
        min_step_mm: float = 0.0005,
        update_interval_s: float = 0.3,
        maxspeed_mm_s: float = 0.05,
        accel_mm_s2: float = 0.3,
    ):
        self.controller = controller
        self.printer = printer
        self.x_axis_name = x_axis_name
        self.y_axis_name = y_axis_name
        self.x_sign = float(x_sign)
        self.y_sign = float(y_sign)
        self.gain = float(gain)
        self.deadband_px = float(deadband_px)
        self.max_step_mm = float(max_step_mm)
        self.min_step_mm = float(min_step_mm)
        self.update_interval_s = float(update_interval_s)
        self.maxspeed_mm_s = float(maxspeed_mm_s)
        self.accel_mm_s2 = float(accel_mm_s2)
        self._last_update_s = 0.0
        self._last_limit_log_s = 0.0
        self.last_move_delta_mm = {"top": 0.0, "bottom": 0.0}

    def update(
        self,
        robot_xy_px: Tuple[float, float],
        frame_size_px: Tuple[int, int],
        pixel2um: float,
    ) -> bool:
        now = time.monotonic()
        if now - self._last_update_s < self.update_interval_s:
            return False
        self.last_move_delta_mm = {"top": 0.0, "bottom": 0.0}

        frame_w, frame_h = frame_size_px
        if frame_w <= 0 or frame_h <= 0:
            return False

        error_x_px = float(robot_xy_px[0]) - (float(frame_w) / 2.0)
        error_y_px = float(robot_xy_px[1]) - (float(frame_h) / 2.0)
        if abs(error_x_px) <= self.deadband_px and abs(error_y_px) <= self.deadband_px:
            return False

        pixel2mm = max(float(pixel2um), 0.0) / 1000.0
        x_delta_mm = self._bounded_step(error_x_px * pixel2mm * self.gain * self.x_sign)
        y_delta_mm = self._bounded_step(error_y_px * pixel2mm * self.gain * self.y_sign)

        moves = []
        if abs(error_x_px) > self.deadband_px and abs(x_delta_mm) >= self.min_step_mm:
            moves.append(("X", self.x_axis_name, x_delta_mm, error_x_px))
        if abs(error_y_px) > self.deadband_px and abs(y_delta_mm) >= self.min_step_mm:
            moves.append(("Y", self.y_axis_name, y_delta_mm, error_y_px))
        if not moves:
            return False

        moved = False
        clamped = False
        logs = []
        for image_axis, stage_axis, delta_mm, error_px in moves:
            before_mm = self.controller.position_mm.get(stage_axis)
            if before_mm is None:
                self.controller.refresh_positions()
                before_mm = self.controller.position_mm.get(stage_axis, 0.0)
            target_mm, axis_clamped = self.controller.move_relative_mm(
                stage_axis,
                delta_mm,
                maxspeed_mm_s=self.maxspeed_mm_s,
                accel_mm_s2=self.accel_mm_s2,
            )
            actual_delta_mm = float(target_mm) - float(before_mm)
            moved = True
            clamped = clamped or axis_clamped
            self.last_move_delta_mm[stage_axis] = self.last_move_delta_mm.get(stage_axis, 0.0) + actual_delta_mm
            logs.append("{} {} {:+.4f} mm for error {:+.0f} px".format(image_axis, stage_axis, actual_delta_mm, error_px))

        if moved:
            self._last_update_s = now
            self.printer("Center Follow: " + "; ".join(logs))
        if clamped and now - self._last_limit_log_s > 2.0:
            self._last_limit_log_s = now
            self.printer("Stage follow reached a configured safety limit.")
        return moved

    def _bounded_step(self, value_mm: float) -> float:
        return max(-self.max_step_mm, min(self.max_step_mm, float(value_mm)))
