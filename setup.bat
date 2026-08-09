@echo off
cd /d "%~dp0"
echo Installing Python dependencies...
pip install -r requirements.txt
echo.
echo Setup complete. Run start.bat to launch.
pause