@echo off
setlocal
cd /d "%~dp0"
set "setup_python=%~dp0.venv\Scripts\python.exe"
if not exist "%setup_python%" (
  echo Project Python was not found: %setup_python%
  echo Run this file inside the existing lab repository with its .venv folder.
  pause
  exit /b 1
)
echo Reading robot setup. Keep the apparatus stationary and close other SDK jobs.
"%setup_python%" -X utf8 -m scripts.read_robot_setup --config config/robot_pose_teaching_only.json --tool-name g_tool_2
set "setup_result=%errorlevel%"
echo Keep the complete results folder printed above, even if the read failed.
pause
exit /b %setup_result%
