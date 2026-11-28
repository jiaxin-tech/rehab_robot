"""End-to-end manual path capture with state-only fake hardware."""
import json
from types import SimpleNamespace

import pytest

from scripts import extract_drag_path, record_drag_path


class Clock:
    value = 100.

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class StateAdapter:
    def __init__(self, clock, positions, *, cancel=False):
        self.clock, self.positions, self.cancel = clock, positions, cancel
        self.reads, self.calls = 0, []

    def __getattr__(self, name):
        raise AssertionError("forbidden controller operation: " + name)

    def connect(self):
        self.calls.append("connect")

    def start_state_stream(self):
        self.calls.append("start_state_stream")

    def get_robot_state_summary(self):
        self.calls.append("get_robot_state_summary")
        return {"robot_metadata": {"sdk_tool_payload": {"toolset_end_translation_m": [0, 0, 0]}}}

    def begin_state_capture(self):
        self.calls.append("begin_state_capture")
        return False

    def read_state_frame(self):
        if self.cancel and self.reads == 3:
            raise KeyboardInterrupt
        x = self.positions[self.reads]
        self.reads += 1
        return SimpleNamespace(
            sequence_id=self.reads, host_monotonic_time_s=self.clock(), valid=True,
            invalid_reason="", tcp_position_m=(x, .1, .2), tcp_orientation_rad=(0., 0., 0.),
            joint_position_rad=(0.,) * 6, wall_time_iso="synthetic", robot_device_time_s=None,
            operation_state="synthetic_operator_drag")

    def stop_state_stream(self):
        self.calls.append("stop_state_stream")

    def disconnect(self):
        self.calls.append("disconnect")


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"robot": {
        "ip": "192.0.2.1", "local_ip": "192.0.2.2", "robot_class": "fake",
        "collision_source": "controller"}, "motion": {"max_state_age_s": .1}}))
    monkeypatch.setattr(extract_drag_path, "_plots", lambda *args: [])
    return path


def capture(config, tmp_path, values, *, cancel=False):
    clock = Clock()
    adapter = StateAdapter(clock, values, cancel=cancel)
    result = record_drag_path.record_path(
        config, tmp_path / "recording", live=True,
        stop_requested=lambda: adapter.reads >= len(values),
        adapter_factory=lambda c: adapter, clock=clock, sleep=clock.sleep,
        announce=lambda message: None)
    return result, adapter


def test_manual_drag_exports_geometry_and_keeps_raw_timing_separate(config, tmp_path):
    result, adapter = capture(config, tmp_path, [0., 0., .002, .004, .002, 0., 0.])
    assert result["path_status"] == "PATH_RECORDED"
    assert result["recording_status"] == "COMPLETE"
    assert result["geometry_reviewable"] is True
    assert result["timing_assigned"] is False and result["ready_for_replay"] is False
    state = json.loads((tmp_path / "recording/recording_status.json").read_text())
    assert state["requested_duration_s"] is None and state["finish_reason"] == "operator_finish"
    assert "host_time_s" in (tmp_path / "recording/recorded_tcp.csv").read_text().splitlines()[0]
    assert "time" not in (tmp_path / "recording/path/path_points.csv").read_text().splitlines()[0]
    assert result["geometry"]["exported_point_count"] == 5
    assert adapter.calls[-2:] == ["stop_state_stream", "disconnect"]
    assert adapter.calls.count("get_robot_state_summary") == 1


def test_stationary_capture_is_not_reported_as_a_recorded_path(config, tmp_path):
    result, _ = capture(config, tmp_path, [0.] * 5)
    assert result["recording_status"] == "COMPLETE"
    assert result["path_status"] == "PATH_NEEDS_REVIEW"
    assert result["geometry_reviewable"] is False
    assert result["geometry"]["motion_detected"] is False


def test_cancelled_capture_keeps_partial_geometry_without_claiming_completion(config, tmp_path):
    result, adapter = capture(config, tmp_path, [0., .002, .004, .006, .008], cancel=True)
    assert result["recording_status"] == "CANCELLED"
    assert result["path_status"] == "PATH_CANCELLED"
    assert result["geometry_reviewable"] is False
    assert result["geometry"]["partial_recording"] is True
    assert adapter.calls[-1] == "disconnect"


def test_export_failure_does_not_destroy_complete_raw_recording(config, tmp_path, monkeypatch):
    monkeypatch.setattr(extract_drag_path, "export_path", lambda *a, **k: {
        "ok": False, "error": "synthetic integrity failure", "geometry_reviewable": False})
    result, _ = capture(config, tmp_path, [0., .002, .004])
    assert result["recording_status"] == "COMPLETE"
    assert result["path_status"] == "PATH_NEEDS_REVIEW"
    assert result["geometry_error"] == "synthetic integrity failure"
    assert (tmp_path / "recording/recorded_tcp.csv").exists()
    assert (tmp_path / "recording/path_recording_result.json").exists()
