"""Offline synthetic checks for bounded 6D geometry polishing, never motion."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

from scripts import polish_drag_path as polisher
from scripts.preview_recorded_trajectory import REQUIRED_FIELDS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def recording(directory, poses, *, times=None, sequences=None, invalid=(), status="COMPLETE"):
    directory.mkdir(parents=True)
    times = times if times is not None else 100. + np.arange(len(poses)) * .02
    sequences = sequences if sequences is not None else np.arange(1, len(poses) + 1)
    rows = []
    for index, (pose, stamp, sequence) in enumerate(zip(poses, times, sequences)):
        row = dict(row_index=index, row_kind="state", host_time_s=float(stamp),
                   query_start_s=float(stamp) + .001, query_end_s=float(stamp) + .002,
                   sequence_id=int(sequence), frame_valid=index not in invalid,
                   valid=index not in invalid, invalid_reason="synthetic invalid" if index in invalid else "")
        row.update(zip(("tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz"),
                       (float(value) for value in pose)))
        rows.append(row)
    with (directory / "recorded_tcp.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REQUIRED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(directory / "config_snapshot.json", {"robot": {"ip": "synthetic-no-device"}})
    write_json(directory / "recording_status.json", {
        "schema_version": 1, "status": status, "partial": status != "COMPLETE",
        "ready_for_replay": False, "error": None})
    write_json(directory / "recording_manifest.json", {
        "schema_version": 1, "synthetic_input": True,
        "config_path": "C:\\foreign-host\\config.json",
        "units": {"position": "base_m", "orientation": "euler_xyz_rad", "joints": "rad"},
        "config_sha256": sha(directory / "config_snapshot.json"),
        "config_snapshot_sha256": sha(directory / "config_snapshot.json"),
        "source_sha256": {"recorder": "synthetic-test-only"},
        "source_git": {"commit": "synthetic-test-only"},
        "output_files_sha256": {name: sha(directory / name)
                                 for name in ("recorded_tcp.csv", "recording_status.json")}})
    return directory


def gentle_poses(count=33):
    u = np.linspace(0., 1., count)
    return np.column_stack((.7 + .04 * u, .1 + .00005 * np.sin(12 * np.pi * u),
                            .3 + .01 * u, np.zeros_like(u), np.zeros_like(u),
                            .1 * u + .0003 * np.sin(12 * np.pi * u)))


def rows(path):
    with (path / "processed_path_points.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def positions(points):
    return np.asarray([[float(row["tcp_" + axis]) for axis in "xyz"] for row in points])


def rotations(points):
    return Rotation.from_quat([[float(row["quat_" + axis]) for axis in ("x", "y", "z", "w")]
                              for row in points])


def polish(source, output, **kwargs):
    return polisher.polish_path(source, output, output_samples=401, validation_samples=2001, **kwargs)


@pytest.fixture
def fast_plots(monkeypatch):
    monkeypatch.setattr(polisher, "_plots", lambda *args, **kwargs: [])


def test_polish_preserves_source_open_endposes_and_unassigned_time(tmp_path, fast_plots):
    poses = gentle_poses()
    source = recording(tmp_path / "source", poses)
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "polished"
    result = polish(source, output)

    assert result["ok"] is True and result["status"] == "POLISHED_FOR_REVIEW"
    assert result["geometry_reviewable"] is True
    assert result["ready_for_replay"] is False and result["timing_assigned"] is False
    processed = rows(output)
    xyz, orientation = positions(processed), rotations(processed)
    assert np.allclose(xyz[[0, -1]], poses[[0, -1], :3], atol=1e-12, rtol=0)
    original_rotation = Rotation.from_euler("xyz", poses[:, 3:])
    endpoint_rotation_error = (original_rotation[[0, -1]].inv() * orientation[[0, -1]]).magnitude()
    assert np.max(endpoint_rotation_error) < 1e-10
    assert np.linalg.norm(xyz[-1] - xyz[0]) == pytest.approx(np.linalg.norm(poses[-1, :3] - poses[0, :3]), abs=1e-12)
    assert float((orientation[0].inv() * orientation[-1]).magnitude()) == pytest.approx(
        float((original_rotation[0].inv() * original_rotation[-1]).magnitude()), abs=1e-10)
    assert np.linalg.norm(xyz[-1] - xyz[0]) > .02  # Do not force the open trace closed.
    assert float((orientation[0].inv() * orientation[-1]).magnitude()) > .05
    assert not any("time" in name for name in processed[0])
    assert [float(row["path_u"]) for row in processed] == sorted(float(row["path_u"]) for row in processed)
    assert result["audit"]["max_position_change_m"] <= .002 + 1e-10
    assert result["audit"]["max_orientation_change_deg"] <= .5 + 1e-8
    assert result["audit"]["envelope_expansion_m"] <= .0001 + 1e-10
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    geometry = json.loads((output / "geometry.json").read_text(encoding="utf-8"))
    for name in ("u_nodes", "xyz_nodes", "rotvec_nodes", "reference_quaternion_xyzw"):
        assert name in geometry


def test_real_graphs_are_written_and_readable(tmp_path):
    source = recording(tmp_path / "source", gentle_poses())
    output = tmp_path / "polished"
    result = polish(source, output)
    assert result["ok"] is True
    graphs = list(output.glob("*.png"))
    assert graphs
    for graph in graphs:
        with Image.open(graph) as image:
            assert image.width >= 400 and image.height >= 300
            image.verify()


def test_pure_rotation_keeps_full_orientation_path_without_translation(tmp_path, fast_plots):
    u = np.linspace(0., 1., 25)
    poses = np.column_stack((np.full_like(u, .7), np.full_like(u, .1), np.full_like(u, .3),
                             np.zeros_like(u), np.zeros_like(u), .2 * u))
    source = recording(tmp_path / "source", poses)
    output = tmp_path / "polished"
    result = polish(source, output)
    assert result["ok"] is True
    processed = rows(output)
    assert np.max(np.linalg.norm(positions(processed) - poses[0, :3], axis=1)) < 1e-10
    orientation = rotations(processed)
    assert (orientation[0].inv() * orientation[-1]).magnitude() == pytest.approx(.2, abs=1e-10)
    assert len(processed) > 2


def test_euler_pi_wrap_is_processed_as_small_continuous_rotation(tmp_path, fast_plots):
    poses = gentle_poses()
    yaw = np.pi - .06 + np.linspace(0., .12, len(poses))
    poses[:, 5] = np.arctan2(np.sin(yaw), np.cos(yaw))
    source = recording(tmp_path / "source", poses)
    output = tmp_path / "polished"
    result = polish(source, output)
    assert result["ok"] is True
    orientation = rotations(rows(output))
    steps = (orientation[:-1].inv() * orientation[1:]).magnitude()
    assert steps.max() < .01
    assert (orientation[0].inv() * orientation[-1]).magnitude() == pytest.approx(.12, abs=1e-10)
    quaternions = orientation.as_quat()
    assert np.all(np.sum(quaternions[1:] * quaternions[:-1], axis=1) >= 0)


def test_recording_speed_does_not_change_polished_geometry(tmp_path, fast_plots):
    poses = gentle_poses()
    one = recording(tmp_path / "one", poses, times=100 + np.arange(len(poses)) * .01)
    two = recording(tmp_path / "two", poses, times=200 + np.arange(len(poses)) * .04)
    result_one = polish(one, tmp_path / "out_one")
    result_two = polish(two, tmp_path / "out_two")
    assert result_one["ok"] is True and result_two["ok"] is True
    assert (tmp_path / "out_one/processed_path_points.csv").read_bytes() == (
        tmp_path / "out_two/processed_path_points.csv").read_bytes()


def test_closed_3d_loop_keeps_its_return_branch_and_complete_endpoint_pose(tmp_path, fast_plots):
    angle = np.linspace(0., 2 * np.pi, 41)
    poses = np.column_stack((.7 + .03 * np.cos(angle), .1 + .03 * np.sin(angle),
                            .3 + .005 * np.sin(2 * angle), np.zeros_like(angle),
                            np.zeros_like(angle), .05 * np.sin(angle)))
    poses[-1] = poses[0]
    source = recording(tmp_path / "source", poses)
    output = tmp_path / "polished"
    result = polish(source, output)
    assert result["ok"] is True
    processed = rows(output)
    xyz, orientation = positions(processed), rotations(processed)
    assert np.linalg.norm(xyz[-1] - xyz[0]) < 1e-10
    assert (orientation[0].inv() * orientation[-1]).magnitude() < 1e-10
    assert xyz[:, 1].max() > .129 and xyz[:, 1].min() < .071
    assert int(xyz[:, 1].argmax()) < int(xyz[:, 1].argmin())
    assert np.ptp(xyz[:, 2]) > .009  # The nonplanar component is not projected away.


@pytest.mark.parametrize("problem", ["invalid", "gap", "sequence_jump", "cancelled", "failed"])
def test_incomplete_or_discontinuous_recording_is_not_polished_as_one_path(tmp_path, fast_plots, problem):
    poses = gentle_poses()
    options = {}
    if problem == "invalid":
        options["invalid"] = {10}
    elif problem == "gap":
        times = 100 + np.arange(len(poses)) * .02
        times[10:] += .2
        options["times"] = times
    elif problem == "sequence_jump":
        sequences = np.arange(1, len(poses) + 1)
        sequences[10:] += 2
        options["sequences"] = sequences
    else:
        options["status"] = problem.upper()
    source = recording(tmp_path / "source", poses, **options)
    result = polish(source, tmp_path / "polished")
    assert result["ok"] is False and result["status"] == "FAILED"
    assert result["geometry_reviewable"] is False
    assert result["ready_for_replay"] is False
    assert result.get("error")
    assert not (tmp_path / "polished/processed_path_points.csv").exists()


def test_stationary_trace_is_not_invented_into_a_path(tmp_path, fast_plots):
    source = recording(tmp_path / "source", np.tile([.7, .1, .3, 0., 0., 0.], (20, 1)))
    result = polish(source, tmp_path / "polished")
    assert result["ok"] is False and result["geometry_reviewable"] is False
    assert result["status"] == "FAILED"


def test_rotation_chart_near_pi_is_rejected_instead_of_silently_unwrapped(tmp_path, fast_plots):
    poses = gentle_poses()
    poses[:, 5] = np.linspace(0., math.radians(175), len(poses))
    source = recording(tmp_path / "source", poses)
    result = polish(source, tmp_path / "polished")
    assert result["ok"] is False and result["status"] == "FAILED"
    assert result.get("error")


def test_position_change_budget_is_enforced(tmp_path, fast_plots):
    poses = gentle_poses()
    poses[:, 1] = .1 + .001 * np.sin(np.linspace(0, 10 * np.pi, len(poses)))
    source = recording(tmp_path / "source", poses)
    result = polish(source, tmp_path / "polished", max_position_change_m=1e-7,
                    max_orientation_change_deg=10., max_envelope_expansion_m=.1)
    assert result["ok"] is False and result["status"] == "FAILED"
    assert result.get("error")


def test_orientation_change_budget_is_enforced(tmp_path, fast_plots):
    poses = gentle_poses()
    poses[:, 5] = .1 * np.linspace(0, 1, len(poses)) + .02 * np.sin(np.linspace(0, 10 * np.pi, len(poses)))
    source = recording(tmp_path / "source", poses)
    result = polish(source, tmp_path / "polished", max_position_change_m=.1,
                    max_orientation_change_deg=1e-6, max_envelope_expansion_m=.1)
    assert result["ok"] is False and result["status"] == "FAILED"
    assert result.get("error")


def test_interpolated_envelope_expansion_is_enforced(tmp_path, fast_plots):
    poses = np.array([[.7, .1, .3, 0, 0, 0], [.71, .11, .3, 0, 0, 0],
                      [.72, .109, .3, 0, 0, 0], [.73, .1, .3, 0, 0, 0]], dtype=float)
    source = recording(tmp_path / "source", poses)
    result = polish(source, tmp_path / "polished", max_position_change_m=.1,
                    max_orientation_change_deg=10., max_envelope_expansion_m=1e-8)
    assert result["ok"] is False and result["status"] == "FAILED"
    assert result.get("error")


def test_existing_output_is_not_overwritten(tmp_path, fast_plots):
    source = recording(tmp_path / "source", gentle_poses())
    output = tmp_path / "polished"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")
    try:
        result = polish(source, output)
    except FileExistsError:
        pass
    else:
        assert result["ok"] is False
    assert sentinel.read_text(encoding="utf-8") == "original"
    assert list(output.iterdir()) == [sentinel]


def test_source_hash_failure_cannot_be_polished(tmp_path, fast_plots):
    source = recording(tmp_path / "source", gentle_poses())
    with (source / "recorded_tcp.csv").open("a", encoding="utf-8") as stream:
        stream.write("tampered\n")
    result = polish(source, tmp_path / "polished")
    assert result["ok"] is False and result["status"] == "FAILED"
    assert "SHA" in result["error"]


def test_continuous_position_audit_finds_an_interior_extremum_with_constant_axes():
    # x=u, y=.008*u*(1-u), z=0: distance from the endpoint chord peaks at .002.
    u = np.array([0., 1.])
    chord = np.array([[0., 0., 0.], [1., 0., 0.]])
    spline = CubicSpline(u, chord, bc_type=((1, [1., .008, 0.]), (1, [1., -.008, 0.])))
    maximum, at = polisher._position_error(spline, u, chord)
    assert maximum == pytest.approx(.002, abs=1e-12)
    assert at == pytest.approx(.5, abs=1e-10)
    lower, upper = polisher._bounds(spline, u)
    assert lower == pytest.approx([0., 0., 0.], abs=1e-12)
    assert upper == pytest.approx([1., .002, 0.], abs=1e-12)
