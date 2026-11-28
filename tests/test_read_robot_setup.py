import json
import pytest

from scripts.read_robot_setup import capture_setup
from hardware.network_probe import NetworkProbeResult


def config_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"robot": {
        "ip": "192.168.50.103", "local_ip": "192.168.50.209", "robot_class": "xMateRobot",
    }}), encoding="utf-8")
    return path


def reachable(*args, **kwargs):
    return NetworkProbeResult(
        remote_ip="192.168.50.103", ports=(6666, 7777),
        icmp={"reachable": False}, tcp={6666: True, 7777: True},
        local_interface="192.168.50.209",
    )


def test_real_network_result_shape_preserves_unreachable_without_opening_sdk(tmp_path):
    def no_sdk(spec):
        pytest.fail("unreachable NetworkProbeResult must block native construction")

    result = capture_setup(
        config_file(tmp_path), tmp_path / "capture", robot_factory=no_sdk,
        network_probe=lambda *a, **k: NetworkProbeResult(
            remote_ip="192.168.50.103", ports=(6666, 7777),
            icmp={"reachable": False}, tcp={6666: False, 7777: False},
            local_interface="10.31.104.74",
        ),
    )
    assert result["status"] == "NETWORK_UNREACHABLE"
    assert result["network"]["resolved_local_interface"] == "10.31.104.74"
    assert result["network"]["tcp"] == {"6666": False, "7777": False}
    assert not result["sdk_connection_attempted"]


def test_unreachable_does_not_construct_sdk_and_keeps_evidence(tmp_path):
    def forbidden_factory(spec):
        pytest.fail("SDK must not be constructed when the controller is unreachable")

    destination = tmp_path / "capture"
    report = capture_setup(config_file(tmp_path), destination,
                           robot_factory=forbidden_factory,
                           network_probe=lambda *a, **k: {"reachable": False})
    saved = json.loads((destination / "robot_setup.json").read_text(encoding="utf-8"))
    assert report["status"] == "NETWORK_UNREACHABLE"
    assert saved["sdk_connection_attempted"] is False
    assert saved["ready_for_execution"] is False
    assert (destination / "config_snapshot.json").exists()


def test_wrong_local_interface_does_not_open_sdk(tmp_path):
    def forbidden_factory(spec):
        pytest.fail("must not bind an unrelated configured local address")

    result = capture_setup(config_file(tmp_path), tmp_path / "capture",
                           robot_factory=forbidden_factory,
                           network_probe=lambda *a, **k: {
                               "reachable": True, "resolved_local_interface": "10.0.0.2",
                           })
    assert result["status"] == "LOCAL_IP_MISMATCH"
    assert result["sdk_connection_attempted"] is False


def test_success_only_reads_and_disconnects_without_approving_motion(tmp_path):
    calls = []

    class Robot:
        def connect(self):
            calls.append("connect")

        def get_robot_setup_metadata(self, *, tool_name):
            calls.append(("read", tool_name))
            return {"success": True, "queries": {"saved_tool": {"ok": True, "value": {"mass": 0}}}}

        def disconnect(self):
            calls.append("disconnect")

    result = capture_setup(config_file(tmp_path), tmp_path / "capture", tool_name="g_tool_2",
                           robot_factory=lambda spec: Robot(), network_probe=reachable)
    assert calls == ["connect", ("read", "g_tool_2"), "disconnect"]
    assert result["status"] == "CAPTURE_COMPLETE"
    assert result["setup"]["queries"]["saved_tool"]["value"]["mass"] == 0
    assert result["ready_for_execution"] is False
    assert result["hmi_active_tool_confirmed"] is False


@pytest.mark.parametrize("fail_at", ["connect", "read"])
def test_partial_failure_still_disconnects_and_preserves_error(tmp_path, fail_at):
    calls = []

    class Robot:
        def connect(self):
            calls.append("connect")
            if fail_at == "connect":
                raise RuntimeError("partial native connection")

        def get_robot_setup_metadata(self, **kwargs):
            raise RuntimeError("controller query failed")

        def disconnect(self):
            calls.append("disconnect")

    destination = tmp_path / "capture"
    result = capture_setup(config_file(tmp_path), destination,
                           robot_factory=lambda spec: Robot(), network_probe=reachable)
    assert calls[-1] == "disconnect"
    assert result["status"] == "CAPTURE_FAILED"
    assert result["errors"][0]["type"] == "RuntimeError"
    assert result["cleanup"]["disconnect"]["ok"] is True
    assert json.loads((destination / "robot_setup.json").read_text())["errors"]


def test_cleanup_failure_overrides_success_and_does_not_claim_disconnect(tmp_path):
    class Robot:
        def connect(self):
            pass

        def get_robot_setup_metadata(self, **kwargs):
            return {"success": True}

        def disconnect(self):
            raise RuntimeError("session cleanup uncertain")

    result = capture_setup(config_file(tmp_path), tmp_path / "capture",
                           robot_factory=lambda spec: Robot(), network_probe=reachable)
    assert result["status"] == "CLEANUP_FAILED"
    assert result["success"] is False
    assert result["cleanup"]["disconnect"]["ok"] is False


def test_existing_directory_is_never_overwritten(tmp_path):
    destination = tmp_path / "capture"
    destination.mkdir()
    sentinel = destination / "robot_setup.json"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        capture_setup(config_file(tmp_path), destination, network_probe=reachable)
    assert sentinel.read_text() == "original"


def test_operator_interrupt_preserves_record_and_disconnects(tmp_path):
    calls = []

    class Robot:
        def connect(self):
            calls.append("connect")

        def get_robot_setup_metadata(self, **kwargs):
            raise KeyboardInterrupt

        def disconnect(self):
            calls.append("disconnect")

    destination = tmp_path / "capture"
    result = capture_setup(config_file(tmp_path), destination,
                           robot_factory=lambda spec: Robot(), network_probe=reachable)
    assert result["status"] == "CANCELLED"
    assert calls == ["connect", "disconnect"]
    assert result["cleanup"]["disconnect"]["ok"] is True
    assert json.loads((destination / "robot_setup.json").read_text())["status"] == "CANCELLED"
