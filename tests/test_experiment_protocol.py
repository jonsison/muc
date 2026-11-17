import math

import pytest

from classes.experiment_protocol import (
    ExperimentProtocol,
    alpha_from_motion_heading,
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
    assert workbook["Protocol Actions"].max_column == 15
    assert workbook["Segments"].max_row == len(protocol.segments) + 1
    workbook.close()


def test_standard_protocols_are_nonempty_and_named():
    protocols = build_standard_protocols(fps=24.0)
    names = {protocol.name for protocol in protocols}
    assert "robot_static_drift" in names
    assert "cell_passive_drift" in names
    assert "free_motion_heading_frequency_sweep" in names
    assert all(protocol.samples for protocol in protocols)
