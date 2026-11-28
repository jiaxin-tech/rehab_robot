"""Export ordered spatial poses from a drag recording; assign no motion timing.

This module is entirely offline. Source timing is retained only in the raw
recording and used here to detect missing intervals, never to prescribe speed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.preview_recorded_trajectory import _boolean, _sha, _verify_inputs


POSE_FIELDS = ("tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz")
PATH_FIELDS = (
    "point_index", "segment_id", "segment_point_index", "source_csv_row",
    "source_row_index", *POSE_FIELDS, "quat_x", "quat_y", "quat_z", "quat_w",
    "s_position_m", "s_rotation_rad",
)


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")
    return float(value)


def _angle(left, right):
    return float((Rotation.from_quat(left).inv() * Rotation.from_quat(right)).magnitude())


def _collect_segments(rows, max_gap_s):
    segments, current, dropped, breaks = [], [], [], []
    interrupted = False
    previous = None
    for index, row in enumerate(rows):
        if int(row["row_index"]) != index:
            raise ValueError("source row_index must preserve original zero-based CSV order")
        valid = _boolean(row["valid"], "valid")
        frame_valid = _boolean(row["frame_valid"], "frame_valid")
        if not valid:
            dropped.append({"source_csv_row": index + 2,
                            "reason": row["invalid_reason"] or row["row_kind"]})
            interrupted = True
            continue
        if row["row_kind"] != "state" or not frame_valid or row["invalid_reason"].strip():
            raise ValueError("valid source row conflicts with its state/frame validity")
        pose = np.asarray([float(row[name]) for name in POSE_FIELDS], dtype=float)
        stamp, begin, end = (float(row[name]) for name in ("host_time_s", "query_start_s", "query_end_s"))
        if not np.isfinite(pose).all() or not all(math.isfinite(v) for v in (stamp, begin, end)):
            raise ValueError("valid source pose and quality timestamps must be finite")
        if begin > end or stamp > end:
            raise ValueError("source query/receive timing is inconsistent")
        try:
            sequence = int(row["sequence_id"])
            if str(sequence) != row["sequence_id"].strip() or sequence < 0:
                raise ValueError
        except (TypeError, ValueError):
            dropped.append({"source_csv_row": index + 2, "reason": "missing_or_invalid_sequence_id"})
            interrupted = True
            continue
        sample = {"index": index, "time": stamp, "sequence": sequence, "pose": pose,
                  "quaternion": Rotation.from_euler("xyz", pose[3:]).as_quat()}
        reasons = []
        if previous is not None:
            if interrupted or index != previous["index"] + 1:
                reasons.append("invalid_or_missing_source_rows")
            if sequence != previous["sequence"] + 1:
                reasons.append("sequence_not_contiguous")
            elapsed = stamp - previous["time"]
            if elapsed <= 0:
                reasons.append("source_time_not_increasing")
            elif elapsed > max_gap_s:
                reasons.append("source_time_gap")
            if reasons:
                breaks.append({"previous_source_csv_row": previous["index"] + 2,
                               "next_source_csv_row": index + 2,
                               "elapsed_source_s": elapsed, "reasons": reasons})
                if current:
                    segments.append(current)
                current = []
        current.append(sample)
        previous, interrupted = sample, False
    if current:
        segments.append(current)
    return segments, dropped, breaks


def _spatial_points(samples, position_step_m, rotation_step_rad):
    kept = [samples[0]]
    motion_detected = False
    for sample in samples[1:]:
        position_delta = float(np.linalg.norm(sample["pose"][:3] - kept[-1]["pose"][:3]))
        angle_delta = _angle(kept[-1]["quaternion"], sample["quaternion"])
        if position_delta >= position_step_m or angle_delta >= rotation_step_rad:
            kept.append(sample)
            motion_detected = True
    tail = samples[-1]
    if tail["index"] != kept[-1]["index"]:
        same_position = np.linalg.norm(tail["pose"][:3] - kept[-1]["pose"][:3]) <= 1e-12
        same_orientation = _angle(kept[-1]["quaternion"], tail["quaternion"]) <= 1e-12
        if not (same_position and same_orientation):
            kept.append(tail)
    return kept, motion_detected


def _lengths(samples):
    position = sum(float(np.linalg.norm(b["pose"][:3] - a["pose"][:3]))
                   for a, b in zip(samples, samples[1:]))
    rotation = sum(_angle(a["quaternion"], b["quaternion"])
                   for a, b in zip(samples, samples[1:]))
    return position, rotation


def _plots(output, points, summary):
    banner = ("SYNTHETIC INPUT | " if summary.get("synthetic_input") else "") + (
        "SPATIAL PATH ONLY | NO TIMING | NOT APPROVED FOR REPLAY")
    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    axis = fig.add_subplot(111, projection="3d")
    segment_ids = sorted({p["segment_id"] for p in points})
    for segment_id in segment_ids:
        segment = [p for p in points if p["segment_id"] == segment_id]
        xyz = np.asarray([[p[name] for name in POSE_FIELDS[:3]] for p in segment])
        axis.plot(*xyz.T, marker=".", linewidth=1.2, label=f"Segment {segment_id}")
        axis.scatter(*xyz[0], marker="o", s=30)
        axis.scatter(*xyz[-1], marker="x", s=35)
    if points:
        xyz = np.asarray([[p[name] for name in POSE_FIELDS[:3]] for p in points])
        center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
        half = max(float(np.ptp(xyz, axis=0).max()) * .56, .005)
        axis.set(xlim=(center[0]-half, center[0]+half), ylim=(center[1]-half, center[1]+half),
                 zlim=(center[2]-half, center[2]+half))
        axis.legend(fontsize=8)
    else:
        axis.text2D(.15, .5, "No valid spatial points", transform=axis.transAxes)
    axis.set(xlabel="Base X (m)", ylabel="Base Y (m)", zlabel="Base Z (m)")
    axis.set_box_aspect((1, 1, 1))
    fig.suptitle(banner + "\nSource gaps are not joined", fontsize=10)
    paths = [output / "path_3d.png"]
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for segment_id in segment_ids:
        segment = [p for p in points if p["segment_id"] == segment_id]
        start = [segment[0][name] for name in ("quat_x", "quat_y", "quat_z", "quat_w")]
        angles = [math.degrees(_angle(start, [p[name] for name in ("quat_x", "quat_y", "quat_z", "quat_w")])) for p in segment]
        indices = [p["point_index"] for p in segment]
        axes[0].plot(indices, angles, marker=".", label=f"Segment {segment_id}")
        axes[1].plot(indices, [p["s_rotation_rad"] for p in segment], marker=".")
    axes[0].set_ylabel("Rotation from segment start (deg)")
    axes[1].set(ylabel="Cumulative segment rotation (rad)", xlabel="Ordered path point (not time)")
    for axis in axes:
        axis.grid(alpha=.25)
    fig.suptitle(banner, fontsize=10)
    paths.append(output / "orientation_by_point.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths


def export_path(session, output_dir, *, position_step_m=.001, orientation_step_deg=.5, max_gap_s=.1):
    """Create new spatial review files without repairing or changing raw input."""
    position_step_m = _positive(position_step_m, "position_step_m")
    orientation_step_deg = _positive(orientation_step_deg, "orientation_step_deg")
    max_gap_s = _positive(max_gap_s, "max_gap_s")
    session = Path(session).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema_version": 1, "status": "FAILED", "ok": False,
        "session": str(session), "output_dir": str(output),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_accessed": False, "timing_assigned": False,
        "recorded_timing_used_for_motion": False, "ready_for_replay": False,
        "geometry_reviewable": False, "motion_detected": False,
        "source_modified": False, "samples_interpolated": False,
        "thresholds": {"position_step_m": position_step_m,
                       "orientation_step_deg": orientation_step_deg, "max_source_gap_s": max_gap_s},
        "source_row_semantics": "one_based_csv_line_including_header",
        "orientation": "raw Euler xyz radians plus quaternion xyzw; quaternion sign continuous within each segment",
        "arc_length_semantics": "position and rotation accumulate independently within each segment; never across gaps",
        "generator_sha256": _sha(Path(__file__)),
    }
    try:
        manifest, source_status, rows, hashes, config_sha = _verify_inputs(session)
        segments, dropped, breaks = _collect_segments(rows, max_gap_s)
        points, metadata = [], []
        for segment_id, samples in enumerate(segments):
            kept, motion = _spatial_points(samples, position_step_m, math.radians(orientation_step_deg))
            position_arc = rotation_arc = 0.
            previous_quaternion = previous_sample = None
            for local_index, sample in enumerate(kept):
                quaternion = sample["quaternion"].copy()
                if previous_quaternion is not None:
                    if float(np.dot(previous_quaternion, quaternion)) < 0:
                        quaternion *= -1
                    position_arc += float(np.linalg.norm(sample["pose"][:3] - previous_sample["pose"][:3]))
                    rotation_arc += _angle(previous_quaternion, quaternion)
                row = {"point_index": len(points), "segment_id": segment_id,
                       "segment_point_index": local_index, "source_csv_row": sample["index"] + 2,
                       "source_row_index": sample["index"],
                       "s_position_m": position_arc, "s_rotation_rad": rotation_arc}
                row.update(zip(POSE_FIELDS, (float(v) for v in sample["pose"])))
                row.update(zip(("quat_x", "quat_y", "quat_z", "quat_w"), (float(v) for v in quaternion)))
                points.append(row)
                previous_quaternion, previous_sample = quaternion, sample
            raw_position, raw_rotation = _lengths(samples)
            metadata.append({"segment_id": segment_id, "source_start_row": samples[0]["index"] + 2,
                             "source_end_row": samples[-1]["index"] + 2,
                             "source_valid_points": len(samples), "exported_points": len(kept),
                             "motion_detected": motion, "s_position_m": position_arc,
                             "s_rotation_rad": rotation_arc, "raw_position_length_m": raw_position,
                             "raw_rotation_length_rad": raw_rotation})
        partial = (source_status["status"] != "COMPLETE" or source_status.get("partial") is not False or bool(dropped))
        motion = any(m["motion_detected"] for m in metadata)
        reviewable = not partial and not breaks and len(segments) == 1 and len(points) >= 2 and motion
        status = ("PARTIAL_PATH_EXPORTED" if partial else "SEGMENTED_PATH_EXPORTED" if breaks
                  else "PATH_EXPORTED_FOR_REVIEW" if reviewable else "NO_REVIEWABLE_PATH")
        summary.update(
            status=status, ok=True, geometry_reviewable=reviewable, motion_detected=motion,
            source_recording_status=source_status["status"], source_recording_error=source_status.get("error"),
            source_recording_partial=source_status.get("partial"), partial_recording=partial,
            synthetic_input=manifest.get("synthetic_input") is True,
            recording_manifest_sha256=_sha(session / "recording_manifest.json"),
            verified_source_sha256=hashes, config_snapshot_sha256=config_sha,
            recorded_source_sha256=manifest.get("source_sha256"), recorded_source_git=manifest.get("source_git"),
            source_csv_rows=len(rows), valid_source_points=sum(len(s) for s in segments),
            exported_point_count=len(points), segment_count=len(segments),
            discarded_source_rows=dropped, continuity_breaks=breaks, segments=metadata,
            limitations=["Ordered poses have no prescribed velocity or execution time.",
                         "Spatial thinning is not smoothing or a validated interpolation.",
                         "Reviewable geometry does not approve a robot or coupled-leg replay."])
        csv_path = output / "path_points.csv"
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PATH_FIELDS)
            writer.writeheader()
            writer.writerows(points)
        plots = _plots(output, points, summary)
        summary["generated_files_sha256"] = {path.name: _sha(path) for path in [csv_path, *plots]}
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        summary.update(status="FAILED", ok=False, geometry_reviewable=False,
                       error=f"{type(exc).__name__}: {exc}")
    with (output / "geometry_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--position-step-mm", type=float, default=1.)
    parser.add_argument("--orientation-step-deg", type=float, default=.5)
    parser.add_argument("--max-gap-s", type=float, default=.1)
    args = parser.parse_args(argv)
    result = export_path(args.session, args.output_dir, position_step_m=args.position_step_mm / 1000.,
                         orientation_step_deg=args.orientation_step_deg, max_gap_s=args.max_gap_s)
    print(json.dumps({name: result.get(name) for name in
                      ("status", "geometry_reviewable", "exported_point_count", "segment_count", "error")},
                     ensure_ascii=False))
    print(str(args.output_dir.resolve() / "geometry_summary.json"))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
