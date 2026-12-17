import math

import pytest

from classes.experiment_protocol import (
    ExperimentProtocol,
    alpha_from_motion_heading,
    build_magnetic_pulse_protocol,
    build_standard_protocols,
)


openpyxl = pytest.importorskip("openpyxl")


def test_alpha_from_motion_heading_matches_gui_convention():
    assert math.isclose(alpha_from_motion_heading(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(alpha_from_motion_heading(math.pi / 2.0), -math.pi / 2.0, abs_tol=1e-12)


def test_protocol_workbook_contains_legacy_and_extended_sheets(tmp_path):
    protocol = ExperimentProtocol("smoke", fps=10.0)
    protocol.add_hold(0.2, state="idle", segment="pre")
    protocol.add_constant_heading(
        0.3,
        heading_rad=0.0,
        frequency_hz=8.0,
        state="free",
        segment="move",
    )
    path = tmp_path / "smoke.xlsx"
    protocol.write_workbook(path)

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    assert workbook.sheetnames == ["Sheet1", "Protocol Actions", "Segments", "Metadata"]
    assert workbook["Sheet1"].max_row == len(protocol.samples) + 1
    assert workbook["Protocol Actions"].max_column == 16
    assert workbook["Segments"].max_row == len(protocol.segments) + 1
    workbook.close()


def test_standard_protocols_are_nonempty_and_named():
    protocols = build_standard_protocols(fps=24.0)
    names = {protocol.name for protocol in protocols}
    assert "robot_static_drift" in names
    assert "cell_passive_drift" in names
    assert "free_motion_heading_frequency_sweep" in names
    assert all(protocol.samples for protocol in protocols)


def test_magnetic_pulse_protocol_has_six_time_based_cycles():
    protocol = build_magnetic_pulse_protocol()

    assert protocol.metadata["playback_mode"] == "realtime"
    assert protocol.metadata["field_units"] == "percent"
    assert protocol.metadata["duration_s"] == 24 * 60 * 60
    assert protocol.duration_s == 24 * 60 * 60
    assert len(protocol.samples) == 6 * 7200 + 6 + 1
    assert [sample.bx for sample in protocol.samples[:4]] == [50.0, -50.0, 50.0, -50.0]
    assert [sample.time_s for sample in protocol.samples[:4]] == [0.0, 0.5, 1.0, 1.5]
    assert all(sample.rolling_frequency_hz == 0.0 for sample in protocol.samples)
    assert protocol.samples[7200].time_s == 3600.0
    assert protocol.samples[7200].bx == 0.0
    assert protocol.samples[7201].time_s == 14400.0
    assert protocol.samples[7201].bx == 50.0
    assert all(sample.equal_field for sample in protocol.samples)
