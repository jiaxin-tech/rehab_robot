"""Export controller geometry and state without commanding robot motion.

The default configuration is for the existing lab acquisition PC. A network
check runs before SDK construction. SDK sessions can still affect controller
connections; use this with the apparatus stationary and other SDK jobs closed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence
import uuid

from hardware.network_probe import probe_controller
from scripts.rokae_probe import _json_safe


def _default_robot_factory(spec: dict[str, Any]) -> Any:
    from hardware.windows.rokae_xcore import RokaeRobot

    return RokaeRobot(
        ip_address=spec["ip"],
        local_ip=spec.get("local_ip", ""),
        robot_class=spec.get("robot_class", "xMateRobot"),
        collision_source="controller",
    )


def _error(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _save(destination: Path, report: dict[str, Any]) -> None:
    (destination / "robot_setup.json").write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "README.md").write_text(
        "# Robot setup readback\n\n"
        f"Status: `{report['status']}`. Requested saved tool: `{report['requested_tool_name']}`.\n\n"
        "See `robot_setup.json` for controller queries, timestamps, errors and disconnect results. "
        "The saved tool definition and SDK toolset do not independently prove the active HMI tool. "
        "Queries are not a synchronized motion or force record.\n\n"
        "Project code sends no motion target, enable, mode, tool-setting or calibration command. "
        "SDK connect/disconnect can have controller-session side effects. "
        "Capture completion does not stop the apparatus or approve a trajectory; "
        "`ready_for_execution` remains false.\n",
        encoding="utf-8",
    )


def capture_setup(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    tool_name: str = "g_tool_2",
    robot_factory: Callable[[dict[str, Any]], Any] | None = None,
    network_probe: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Preserve partial reads and cleanup errors; never overwrite a session."""
    source = Path(config_path)
    raw_config = source.read_bytes()
    config = json.loads(raw_config)
    spec = config["robot"]
    if not isinstance(spec, dict) or not isinstance(spec.get("ip"), str):
        raise ValueError("config.robot.ip is required")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name is required")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config_snapshot.json").write_bytes(raw_config)
    report: dict[str, Any] = {
        "schema_version": 1,
        "diagnostic": "controller_setup_readback",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CREATED",
        "success": False,
        "config_sha256": hashlib.sha256(raw_config).hexdigest(),
        "robot_ip": spec["ip"],
        "configured_local_ip": spec.get("local_ip") or None,
        "requested_tool_name": tool_name,
        "tool_name_source": "operator_selection",
        "hmi_active_tool_confirmed": False,
        "motion_commanded": False,
        "robot_settings_written": False,
        "calibration_performed": False,
        "ready_for_execution": False,
        "sdk_connection_attempted": False,
        "vendor_session_side_effects_possible": True,
        "network": None,
        "setup": None,
        "errors": [],
        "cleanup": {"disconnect": {"attempted": False, "ok": None}},
    }
    _save(destination, report)
    robot = None
    connect_attempted = False
    try:
        network_result = (network_probe or probe_controller)(spec["ip"], timeout_s=0.5)
        network = network_result.to_dict() if callable(getattr(network_result, "to_dict", None)) else network_result
        if not isinstance(network, dict):
            raise TypeError("network probe must return NetworkProbeResult or a dictionary")
        report["network"] = network
        if network.get("reachable") is not True:
            report["status"] = "NETWORK_UNREACHABLE"
        elif spec.get("local_ip") and network.get("resolved_local_interface") != spec["local_ip"]:
            report["status"] = "LOCAL_IP_MISMATCH"
            report["errors"].append({
                "type": "LocalInterfaceMismatch",
                "message": "Use the acquisition PC/config matching the actual robot network interface; no addresses were changed",
            })
        else:
            robot = (robot_factory or _default_robot_factory)(spec)
            connect_attempted = True
            report["sdk_connection_attempted"] = True
            report["status"] = "CONNECTING"
            _save(destination, report)
            robot.connect()
            report["status"] = "READING"
            _save(destination, report)
            report["setup"] = robot.get_robot_setup_metadata(tool_name=tool_name)
            report["success"] = report["setup"].get("success") is True
            report["status"] = "CAPTURE_COMPLETE" if report["success"] else "CAPTURE_INCOMPLETE"
    except KeyboardInterrupt:
        report["success"] = False
        report["status"] = "CANCELLED"
        report["errors"].append({"type": "KeyboardInterrupt", "message": "Operator interrupted readback"})
    except Exception as exc:
        report["success"] = False
        report["status"] = "CAPTURE_FAILED"
        report["errors"].append(_error(exc))
    finally:
        if connect_attempted:
            report["cleanup"]["disconnect"]["attempted"] = True
            try:
                robot.disconnect()
                report["cleanup"]["disconnect"]["ok"] = True
            except Exception as exc:
                report["cleanup"]["disconnect"].update(ok=False, error=_error(exc))
                report["success"] = False
                report["status"] = "CLEANUP_FAILED"
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _save(destination, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/robot_pose_teaching_only.json")
    parser.add_argument("--tool-name", default="g_tool_2")
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)
    destination = Path(args.output_dir) if args.output_dir else Path("results/manual_lab") / (
        "robot_setup_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    )
    try:
        result = capture_setup(args.config, destination, tool_name=args.tool_name)
    except Exception as exc:
        print(f"SETUP_CAPTURE_NOT_STARTED: {type(exc).__name__}: {exc}")
        return 1
    print(f"{result['status']}: {destination.resolve()}")
    print("Keep the complete folder, including failed or incomplete reads. No trajectory was started.")
    return 130 if result["status"] == "CANCELLED" else 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
