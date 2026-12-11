@echo off
rem Mo giao dien nhan dang bien so bang Python cua du an (.venv: PyTorch CUDA + TensorRT).
rem Dung "python" cai san tren may se chay bang CPU (rat cham).
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay .venv\Scripts\python.exe trong %~dp0
  pause
  exit /b 1
)
".venv\Scripts\python.exe" src\app_gui.py %*
if errorlevel 1 (
  echo.
  echo Chuong trinh bao loi, xem thong bao o tren.
  pause
)
