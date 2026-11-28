@echo off
setlocal
cd /d "%~dp0"
set "path_python=%~dp0.venv\Scripts\python.exe"
if not exist "%path_python%" (
  echo Project Python was not found: %path_python%
  pause
  exit /b 1
)
echo State recording only. Select OEM drag teaching yourself; keep the same tool.
echo Wait for RECORDING, drag your path, then stabilize the apparatus.
echo Press Enter to finish normally. Ctrl+C cancels; neither key stops the robot.
"%path_python%" -X utf8 -m scripts.record_drag_path --config config/robot_pose_teaching_only.json --live
set "path_result=%errorlevel%"
echo Keep the full results folder printed above, including failed recordings.
pause
exit /b %path_result%
