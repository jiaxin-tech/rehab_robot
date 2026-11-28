"""Read-only setup snapshots using fake SDK values, never native hardware."""
import json
import time
from types import SimpleNamespace

import pytest

from hardware.windows import rokae_xcore


IDENTITY = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]


def frame():
    return SimpleNamespace(trans=[0., 0., 0.], rpy=[0., 0., 0.], pos=list(IDENTITY))


def load():
    return SimpleNamespace(mass=0., cog=[0., 0., 0.], inertia=[0., 0., 0.])


def definition(name, *, held):
    return SimpleNamespace(name=name, alias="stored definition", robotHeld=held,
                           pos=frame(), load=load())


class ReadOnlyRobot:
    def __init__(self):
        self.calls, self.forbidden, self.failures = [], [], set()
        self.tools = [definition("g_tool_2", held=True), definition("other_tool", held=True)]
        self.workobjects = [definition("g_wobj_0", held=False)]
        self.current_toolset = SimpleNamespace(end=frame(), ref=frame(), load=load())
        self.flange = frame()

    def __getattr__(self, name):
        self.forbidden.append(name)
        raise AssertionError("forbidden/unexpected SDK interface: " + name)

    def _read(self, name, ec, value):
        self.calls.append(name)
        if name in self.failures:
            ec.update(ec=99, message="fake query failure")
            return None
        return value

    def toolsInfo(self, ec):
        return self._read("toolsInfo", ec, self.tools)

    def wobjsInfo(self, ec):
        return self._read("wobjsInfo", ec, self.workobjects)

    def toolset(self, ec):
        return self._read("toolset", ec, self.current_toolset)

    def baseFrame(self, ec):
        return self._read("baseFrame", ec, [0.] * 6)

    def cartPosture(self, coordinate_type, ec):
        assert coordinate_type == "flangeInBase"
        return self._read("cartPosture", ec, self.flange)


@pytest.fixture
def robot(monkeypatch):
    def no_native():
        raise AssertionError("must not load a native SDK")
    monkeypatch.setattr(rokae_xcore, "_load_sdk", no_native)
    result = rokae_xcore.RokaeRobot("192.0.2.1")
    result._robot = ReadOnlyRobot()
    result._sdk = SimpleNamespace(CoordinateType=SimpleNamespace(flangeInBase="flangeInBase"))
    result.is_connected = True
    result.cartesian_pose = [0.] * 6
    result.cartesian_matrix = list(IDENTITY)
    result.joint_angles = [0.] * 6
    result._last_state_time = time.perf_counter_ns() / 1e9 - .01
    result._state_sequence_id = 7
    result._state_running = result._state_streaming = True
    result._state_wall_time_iso = "2026-11-28T00:00:00Z"
    return result


def test_zero_values_are_real_readings_and_no_motion_or_native_calls(robot):
    result = robot.get_robot_setup_metadata()

    assert result["success"] is True and result["requested_tool_found"] is True
    assert result["requested_tool_name"] == "g_tool_2"
    assert result["tool_name_source"] == "operator_selection"
    assert result["ready_for_execution"] is False
    assert result["hmi_active_tool_confirmed"] is False
    assert result["synchronized_capture"] is False
    assert result["device_timestamp_available"] is False
    tool = result["queries"]["tools_info"]["value"]["requested_tool"]
    assert tool["robot_held"] is True and tool["alias"] == "stored definition"
    assert tool["frame"]["translation_m"] == [0.] * 3
    assert tool["frame"]["matrix_row_major"] == IDENTITY
    assert tool["load"]["mass_kg"] == 0.
    assert result["queries"]["sdk_toolset"]["value"]["load"]["inertia_kg_m2"] == [0.] * 3
    assert result["queries"]["base_in_world"]["value"]["pose_m_rad"] == [0.] * 6
    assert result["cached_state"]["joint_position_rad"] == [0.] * 6
    assert result["cached_state"]["state_age_s"] > 0
    assert result["cached_state"]["device_time_s"] is None
    assert robot._robot.calls == ["toolsInfo", "wobjsInfo", "toolset", "baseFrame", "cartPosture"]
    assert robot._robot.forbidden == []
    assert all(q["ok"] and q["host_query_start_s"] <= q["host_query_end_s"]
               for q in result["queries"].values())
    json.dumps(result, allow_nan=False)


def test_missing_requested_tool_retains_names_and_all_other_queries(robot):
    result = robot.get_robot_setup_metadata(tool_name="not_stored")

    assert result["success"] is False and result["requested_tool_found"] is False
    assert result["queries"]["tools_info"]["ok"] is True
    assert result["queries"]["tools_info"]["value"]["available_names"] == ["g_tool_2", "other_tool"]
    assert result["queries"]["tools_info"]["value"]["requested_tool"] is None
    assert result["queries"]["flange_in_base"]["ok"] is True


@pytest.mark.parametrize("method, query", [
    ("toolsInfo", "tools_info"), ("wobjsInfo", "workobjects_info"),
    ("toolset", "sdk_toolset"), ("baseFrame", "base_in_world"),
    ("cartPosture", "flange_in_base"),
])
def test_one_failed_query_does_not_hide_independent_readings(robot, method, query):
    robot._robot.failures.add(method)
    result = robot.get_robot_setup_metadata()

    assert result["success"] is False
    assert result["queries"][query]["ok"] is False
    assert "fake query failure" in result["queries"][query]["error"]["message"]
    assert all(v["ok"] for name, v in result["queries"].items() if name != query)
    assert result["cached_state"]["tcp_matrix_base_row_major"] == IDENTITY
    assert robot._robot.forbidden == []


@pytest.mark.parametrize("invalid_matrix", [
    [0.] * 16, IDENTITY[:-1], [float("nan")] + IDENTITY[1:],
    [-1.] + IDENTITY[1:], [2.] + IDENTITY[1:],
])
def test_invalid_matrix_is_not_replaced_by_identity_and_other_fields_survive(robot, invalid_matrix):
    robot._robot.tools[0].pos.pos = invalid_matrix
    result = robot.get_robot_setup_metadata()

    tool_query = result["queries"]["tools_info"]
    assert result["success"] is False and result["requested_tool_found"] is True
    assert tool_query["ok"] is False
    tool = tool_query["value"]["requested_tool"]
    assert tool["frame"]["matrix_row_major"] is None
    assert tool["frame"]["translation_m"] == [0.] * 3
    assert tool["load"]["mass_kg"] == 0.
    assert "matrix_row_major" in tool["frame"]["errors"]
    assert result["queries"]["flange_in_base"]["ok"] is True
    json.dumps(result, allow_nan=False)


def test_missing_cache_is_retained_as_unknown_without_fabricated_zeroes(robot):
    robot.cartesian_pose = robot.cartesian_matrix = robot.joint_angles = None
    robot._last_state_time = None
    result = robot.get_robot_setup_metadata()

    assert result["success"] is False
    assert result["cached_state"]["valid"] is False
    assert result["cached_state"]["tcp_pose_base_m_rad"] is None
    assert result["cached_state"]["tcp_matrix_base_row_major"] is None
    assert result["cached_state"]["joint_position_rad"] is None
    assert result["cached_state"]["state_age_s"] is None
    assert result["queries"]["tools_info"]["ok"] is True


@pytest.mark.parametrize("field, value", [
    ("cartesian_matrix", [0.] * 16), ("cartesian_pose", []),
    ("joint_angles", [float("nan")] * 6), ("_state_sequence_id", 0),
    ("_state_error", "fake_state_failure"), ("_state_running", False),
    ("cartesian_pose", [1., 0., 0., 0., 0., 0.]),
])
def test_invalid_or_inconsistent_cache_cannot_report_success(robot, field, value):
    setattr(robot, field, value)
    result = robot.get_robot_setup_metadata()
    assert result["success"] is False
    assert result["queries"]["cached_state"]["ok"] is False
    assert result["cached_state"]["errors"]
    assert result["queries"]["tools_info"]["ok"] is True
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("disconnected", ["flag", "native"])
def test_disconnected_robot_refuses_before_any_sdk_read(robot, disconnected):
    native = robot._robot
    if disconnected == "flag":
        robot.is_connected = False
    else:
        robot._robot = None
    with pytest.raises(ConnectionError, match="not connected"):
        robot.get_robot_setup_metadata()
    assert native.calls == []


@pytest.mark.parametrize("name", [None, "", "   ", False])
def test_invalid_requested_name_refuses_before_sdk_read(robot, name):
    with pytest.raises(ValueError, match="operator-selected"):
        robot.get_robot_setup_metadata(tool_name=name)
    assert robot._robot.calls == []


def test_existing_tool_payload_contract_stays_unchanged(robot):
    result = robot.get_tool_payload_metadata()
    assert set(result) == {
        "toolset_load_mass_kg", "toolset_load_cog_m", "toolset_load_inertia_kg_m2",
        "toolset_end_translation_m", "toolset_end_rpy_rad", "toolset_ref_translation_m",
        "toolset_ref_rpy_rad", "active_hmi_tool_workobject_verified",
        "sdk_available_tool_names", "sdk_available_workobject_names",
    }
    assert result["active_hmi_tool_workobject_verified"] is False
