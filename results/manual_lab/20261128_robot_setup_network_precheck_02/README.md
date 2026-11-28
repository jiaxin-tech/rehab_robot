# Robot setup readback

Status: `NETWORK_UNREACHABLE`. Requested saved tool: `g_tool_2`.

See `robot_setup.json` for controller queries, timestamps, errors and disconnect results. The saved tool definition and SDK toolset do not independently prove the active HMI tool. Queries are not a synchronized motion or force record.

Project code sends no motion target, enable, mode, tool-setting or calibration command. SDK connect/disconnect can have controller-session side effects. Capture completion does not stop the apparatus or approve a trajectory; `ready_for_execution` remains false.
