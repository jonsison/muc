import os
import sys

# 自动找到torch的lib路径
import importlib.util
torch_spec = importlib.util.find_spec("torch")
if torch_spec:
    torch_lib = os.path.join(os.path.dirname(torch_spec.origin), "lib")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(torch_lib)

# PySpin (loaded through EasyPySpin) and PyTorch each include libiomp5md.dll.
# Windows keeps the first one loaded in the process, so load PyTorch before the
# GUI imports EasyPySpin.  This makes both libraries coexist reliably.
import torch  # type: ignore  # noqa: F401

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QApplication
print("PYTHON EXE:", sys.executable)
print("PYTHON VERSION:", sys.version)
from classes.gui_functions import MainWindow


# Convert blur into z position

# put RRT trajectory in seperate thead
# add joystick when camera is off. see above
# calibrate x and y z coils by adding a calbration value
# add a track all feature



if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
