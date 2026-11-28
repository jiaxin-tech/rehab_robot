"""Record an ordered 6D drag path, leaving execution timing unassigned."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import uuid

from scripts import record_rehab_trajectory as recorder


ROOT = Path(__file__).resolve().parents[1]


def record_path(config_path, session, *, live=False, stop_requested=None,
                position_step_m=.001, orientation_step_deg=.5, max_gap_s=.1,
                max_capture_entries=250000, adapter_factory=None,
                clock=None, sleep=None, announce=recorder._announce):
    """Keep raw evidence, then derive untimed geometry in a separate folder."""
    for name, value in (("position_step_m", position_step_m),
                        ("orientation_step_deg", orientation_step_deg), ("max_gap_s", max_gap_s)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be finite and positive")
    options = dict(duration_s=None, live=live, stop_requested=stop_requested,
                   max_capture_entries=max_capture_entries, adapter_factory=adapter_factory,
                   announce=announce, capture_context=True)
    if clock is not None:
        options["clock"] = clock
    if sleep is not None:
        options["sleep"] = sleep
    state = recorder.record(config_path, session, **options)
    session = Path(session).resolve()
    result = dict(schema_version=1, recording_status=state["status"],
                  recording_error=state["error"], session=str(session),
                  timing_assigned=False, recorded_timing_used_for_motion=False,
                  ready_for_replay=False, geometry_reviewable=False,
                  path_status="PATH_NEEDS_REVIEW", geometry=None, geometry_error=None)
    try:
        from scripts.extract_drag_path import export_path
        result["geometry"] = export_path(session, session / "path", position_step_m=position_step_m,
                                          orientation_step_deg=orientation_step_deg, max_gap_s=max_gap_s)
        result["geometry_reviewable"] = result["geometry"].get("geometry_reviewable") is True
        if result["geometry"].get("ok") is not True:
            result["geometry_error"] = result["geometry"].get("error", "offline geometry export did not complete")
    except Exception as exc:
        result["geometry_error"] = f"{type(exc).__name__}:{exc}"
    if state["status"] == "CANCELLED":
        result["path_status"] = "PATH_CANCELLED"
    elif state["status"] == "FAILED":
        result["path_status"] = "PATH_RECORDING_FAILED"
    elif state["status"] == "COMPLETE" and result["geometry_reviewable"]:
        result["path_status"] = "PATH_RECORDED"
    recorder._write_json(session / "path_recording_result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/robot_pose_teaching_only.json")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--position-step-mm", type=float, default=1.)
    parser.add_argument("--orientation-step-deg", type=float, default=.5)
    parser.add_argument("--max-gap-s", type=float, default=.1)
    parser.add_argument("--max-capture-entries", type=int, default=250000)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    session = args.session or ROOT / "results/manual_lab" / (
        "drag_path_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    try:
        if not args.live:
            raise PermissionError("--live is required to connect for observation")
        finish = recorder.console_finish_requested()
        result = record_path(args.config, session, live=True, stop_requested=finish,
                             position_step_m=args.position_step_mm / 1000.,
                             orientation_step_deg=args.orientation_step_deg, max_gap_s=args.max_gap_s,
                             max_capture_entries=args.max_capture_entries)
    except Exception as exc:
        print(f"PATH_RECORDING_NOT_STARTED: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps({"path_status": result["path_status"], "recording_status": result["recording_status"],
                      "geometry_reviewable": result["geometry_reviewable"], "session": str(session.resolve()),
                      "geometry_folder": str(session.resolve() / "path"),
                      "geometry_error": result["geometry_error"], "timing_assigned": False,
                      "ready_for_replay": False}, ensure_ascii=False, indent=2))
    if result["recording_status"] == "CANCELLED":
        return 130
    return 0 if result["path_status"] == "PATH_RECORDED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
