import sys
from types import ModuleType, SimpleNamespace

import pytest

from classes.camera_detection import flir_camera_detected


@pytest.mark.parametrize(("camera_count", "expected"), [(0, False), (1, True)])
def test_flir_camera_detection_releases_spinnaker_resources(monkeypatch, camera_count, expected):
    events = []

    class CameraList:
        def GetSize(self):
            return camera_count

        def Clear(self):
            events.append("cameras-cleared")

    class System:
        def GetCameras(self):
            return CameraList()

        def ReleaseInstance(self):
            events.append("system-released")

    pyspin = ModuleType("PySpin")
    pyspin.System = SimpleNamespace(GetInstance=lambda: System())
    monkeypatch.setitem(sys.modules, "PySpin", pyspin)

    assert flir_camera_detected() is expected
    assert events == ["cameras-cleared", "system-released"]
