# Clean Windows environment

This project needs Python 3.10 (64-bit), because the installed Spinnaker/PySpin wheel targets `cp310-win_amd64`.

Create the environment without modifying the existing `.venv`:

```powershell
& "C:\Users\24jon\AppData\Local\Programs\Python\Python310\python.exe" -m venv .venv-clean
& .\.venv-clean\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-clean\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-clean\Scripts\python.exe -m pip install "C:\Users\24jon\AppData\Local\Programs\Python\Python310\PySpin\spinnaker_python-4.4.0.246-cp310-cp310-win_amd64.whl"
```

The Windows `py -3.10` launcher is not registered on this machine, which is why the explicit Python 3.10 path is used.

On Windows, tracking data is saved under `%USERPROFILE%\Microrobots\Tracking Data`.

`main.py` deliberately imports PyTorch before the GUI imports EasyPySpin/PySpin. Both packages bundle `libiomp5md.dll`; importing PySpin first causes the `shm.dll` / WinError 127 failure. Keep that import order.

Verify the environment:

```powershell
& .\.venv-clean\Scripts\python.exe -u -c "import torch; import EasyPySpin; from stable_baselines3 import SAC; print('Torch + PySpin + SB3 OK')"
& .\.venv-clean\Scripts\python.exe .\main.py
```
