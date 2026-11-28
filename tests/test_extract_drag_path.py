"""Synthetic geometry-only export tests; never connect hardware."""

import csv
import hashlib
import json

import numpy as np
import pytest

from scripts import extract_drag_path as exporter
from scripts import preview_recorded_trajectory as legacy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def recording(tmp_path, poses, *, times=None, sequences=None, invalid=(), status="COMPLETE"):
    source = tmp_path / "source"
    source.mkdir()
    times = times if times is not None else [100 + .02 * i for i in range(len(poses))]
    sequences = sequences if sequences is not None else list(range(1, len(poses)+1))
    rows = []
    for index, (pose, stamp, sequence) in enumerate(zip(poses, times, sequences)):
        row = {"row_index": index, "row_kind": "state", "host_time_s": stamp,
               "query_start_s": stamp + .001, "query_end_s": stamp + .002,
               "sequence_id": sequence, "frame_valid": index not in invalid,
               "valid": index not in invalid, "invalid_reason": "synthetic invalid" if index in invalid else ""}
        row.update(zip(legacy.POSE_FIELDS, pose))
        rows.append(row)
    with (source / "recorded_tcp.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=legacy.REQUIRED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(source / "config_snapshot.json", {"robot": {"ip": "synthetic"}})
    write_json(source / "recording_status.json", {"schema_version": 1, "status": status,
               "partial": status != "COMPLETE", "ready_for_replay": False, "error": None})
    write_json(source / "recording_manifest.json", {
        "schema_version": 1, "synthetic_input": True,
        "units": {"position": "base_m", "orientation": "euler_xyz_rad", "joints": "rad"},
        "config_sha256": sha(source / "config_snapshot.json"),
        "config_snapshot_sha256": sha(source / "config_snapshot.json"),
        "source_sha256": {"recorder": "synthetic"}, "source_git": {"commit": "synthetic"},
        "output_files_sha256": {name: sha(source / name) for name in ("recorded_tcp.csv", "recording_status.json")},
    })
    return source


def pose(x=0., yaw=0.):
    return [x, .1, .2, 0., 0., yaw]


def points(path):
    with (path / "path_points.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def fast_plots(monkeypatch):
    monkeypatch.setattr(exporter, "_plots", lambda *args: [])


def test_long_dwell_is_not_a_timing_profile_and_raw_source_is_unchanged(tmp_path):
    source = recording(tmp_path, [pose()] * 20 + [pose(.01)] * 20 + [pose()] * 20)
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    rows = points(output)
    assert summary["geometry_reviewable"] is True
    assert summary["timing_assigned"] is False and summary["recorded_timing_used_for_motion"] is False
    assert summary["ready_for_replay"] is False and summary["hardware_accessed"] is False
    assert [float(r["tcp_x"]) for r in rows] == [0., .01, 0.]
    assert summary["segments"][0]["source_end_row"] == 61
    assert all("time" not in name for name in rows[0])
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert {"path_3d.png", "orientation_by_point.png", "path_points.csv"} == set(summary["generated_files_sha256"])
    assert (output / "path_3d.png").stat().st_size > 1000


def test_pure_rotation_is_kept_despite_zero_position_arclength(tmp_path, fast_plots):
    source = recording(tmp_path, [pose(yaw=v) for v in (0., .02, .04)])
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    assert summary["geometry_reviewable"] is True and summary["motion_detected"] is True
    assert len(points(output)) == 3
    assert summary["segments"][0]["s_position_m"] == 0.
    assert summary["segments"][0]["s_rotation_rad"] == pytest.approx(.04)


def test_euler_wrap_uses_so3_distance_and_continuous_quaternion_sign(tmp_path, fast_plots):
    source = recording(tmp_path, [pose(yaw=v) for v in (np.pi-.01, -np.pi+.01, -np.pi+.03)])
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    rows = points(output)
    quaternions = np.asarray([[float(row[name]) for name in ("quat_x", "quat_y", "quat_z", "quat_w")] for row in rows])
    assert np.all(np.sum(quaternions[1:] * quaternions[:-1], axis=1) >= 0)
    assert summary["segments"][0]["s_rotation_rad"] == pytest.approx(.04)
    assert float(rows[1]["tcp_rz"]) == -np.pi + .01


def test_closed_return_preserves_revisited_positions_in_order(tmp_path, fast_plots):
    source = recording(tmp_path, [pose(v) for v in (0., .01, .02, .01, 0.)])
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    assert [float(row["tcp_x"]) for row in points(output)] == [0., .01, .02, .01, 0.]
    assert summary["segments"][0]["s_position_m"] == pytest.approx(.04)


@pytest.mark.parametrize("kind", ["invalid", "time_gap", "sequence_jump", "time_backwards", "missing_sequence"])
def test_missing_intervals_form_segments_without_bridged_arclength(tmp_path, fast_plots, kind):
    poses = [pose(v) for v in (0., .01, 10., 10.01)]
    kwargs = {}
    if kind == "invalid":
        poses.insert(2, pose(5.))
        kwargs["invalid"] = {2}
    elif kind == "time_gap":
        kwargs["times"] = [100, 100.02, 100.3, 100.32]
    elif kind == "sequence_jump":
        kwargs["sequences"] = [1, 2, 5, 6]
    elif kind == "time_backwards":
        kwargs["times"] = [100, 100.02, 99, 99.02]
    else:
        poses.insert(2, pose(5.))
        kwargs["sequences"] = [1, 2, "", 4, 5]
    source = recording(tmp_path, poses, **kwargs)
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    assert summary["ok"] is True and summary["geometry_reviewable"] is False
    assert summary["segment_count"] == 2
    assert [m["s_position_m"] for m in summary["segments"]] == pytest.approx([.01, .01])
    assert [int(row["source_row_index"]) for row in points(output)] == sorted(int(row["source_row_index"]) for row in points(output))
    starts = [row for row in points(output) if row["segment_point_index"] == "0"]
    assert all(float(row["s_position_m"]) == 0 for row in starts)
    assert summary["continuity_breaks"]


def test_end_pose_is_kept_below_thinning_step(tmp_path, fast_plots):
    source = recording(tmp_path, [pose(v) for v in (0., .0011, .0014)])
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    assert [float(r["tcp_x"]) for r in points(output)] == [0., .0011, .0014]
    assert summary["segments"][0]["source_end_row"] == 4


@pytest.mark.parametrize("values,expected_points", [([0., 0., 0.], 1), ([0., .0002, .0004], 2), ([0., .0002, 0.], 1)])
def test_stationary_or_subthreshold_jitter_is_not_reviewable(tmp_path, fast_plots, values, expected_points):
    source = recording(tmp_path, [pose(v) for v in values])
    output = tmp_path / "geometry"
    summary = exporter.export_path(source, output)
    assert summary["motion_detected"] is False and summary["geometry_reviewable"] is False
    assert summary["exported_point_count"] == expected_points
    assert summary["segments"][0]["source_end_row"] == 4


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED"])
def test_partial_capture_is_diagnostic_even_with_valid_geometry(tmp_path, fast_plots, status):
    source = recording(tmp_path, [pose(), pose(.01)], status=status)
    summary = exporter.export_path(source, tmp_path / "geometry")
    assert summary["status"] == "PARTIAL_PATH_EXPORTED"
    assert summary["ok"] is True and summary["geometry_reviewable"] is False
    assert summary["source_recording_status"] == status


def test_different_drag_speed_does_not_change_spatial_csv(tmp_path, fast_plots):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(); two.mkdir()
    poses = [pose(v) for v in (0., .01, .02, 0.)]
    source_one = recording(one, poses, times=[100, 100.01, 100.02, 100.03])
    source_two = recording(two, poses, times=[200, 200.04, 200.08, 200.12])
    exporter.export_path(source_one, one / "geometry")
    exporter.export_path(source_two, two / "geometry")
    assert (one / "geometry/path_points.csv").read_bytes() == (two / "geometry/path_points.csv").read_bytes()


def test_tampering_is_rejected_without_exporting_geometry(tmp_path, fast_plots):
    source = recording(tmp_path, [pose(), pose(.01)])
    with (source / "recorded_tcp.csv").open("a") as stream:
        stream.write(" ")
    output = tmp_path / "geometry"
    result = exporter.export_path(source, output)
    assert result["status"] == "FAILED" and result["ok"] is False
    assert "SHA-256 mismatch" in result["error"]
    assert not (output / "path_points.csv").exists()


def test_existing_output_is_never_overwritten_and_bad_thresholds_do_not_create_it(tmp_path):
    source = recording(tmp_path, [pose(), pose(.01)])
    output = tmp_path / "geometry"
    output.mkdir()
    (output / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        exporter.export_path(source, output)
    assert (output / "keep").read_text() == "original"
    for kwargs in ({"position_step_m": 0}, {"orientation_step_deg": float("nan")}, {"max_gap_s": -1}):
        with pytest.raises(ValueError):
            exporter.export_path(source, tmp_path / "invalid", **kwargs)
    assert not (tmp_path / "invalid").exists()
