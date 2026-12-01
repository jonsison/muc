def flir_camera_detected():
    import PySpin

    system = PySpin.System.GetInstance()
    cameras = None
    try:
        cameras = system.GetCameras()
        return cameras.GetSize() > 0
    finally:
        try:
            if cameras is not None:
                cameras.Clear()
        finally:
            system.ReleaseInstance()
