"""Rokae robot adapter backed by xCoreSDK 0.7.0 on Windows.

The realtime stream provides TCP pose and joint position in the robot *base*
frame.  It does not provide an SDK device timestamp, velocity, wrench, or
collision field.  This adapter therefore exposes receipt times and explicitly
labels finite-difference velocity estimates; it never advertises them as an
SDK-synchronous wrench/state packet.
"""

from __future__ import annotations

from datetime import timedelta
import importlib
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Sequence

from hardware.safety_events import SafetyEventMonitor, validate_collision_source
from collection.state_buffer import StateFrameBuffer
from collection.state import (
    KinematicStateFrame,
    as_float_tuple,
    as_vec3,
    finite_vector,
    rpy_euler_xyz_rotation_matrix,
    transpose_rotation,
    utc_now_iso,
)


logger = logging.getLogger(__name__)

_SDK_DIR = Path(__file__).resolve().parent / "xcoresdk"
_EXPECTED_SDK_VERSION = "0.7.0"
_DLL_DIRECTORY_HANDLE = None
_RT_FINISH_ACK_TIMEOUT_S = 0.25
_RT_FINISH_QUIET_S = 0.02
_RT_FINISH_POLL_S = 0.002
_STATE_NONBLOCKING_POLL_S = 0.001


def _load_sdk():
    """Load the bundled Windows extension and its dependent DLL."""
    global _DLL_DIRECTORY_HANDLE

    if sys.platform != "win32":
        raise ImportError("The bundled xCoreSDK in hardware/windows only supports Windows")

    sdk_path = str(_SDK_DIR)
    if hasattr(os, "add_dll_directory") and _DLL_DIRECTORY_HANDLE is None:
        _DLL_DIRECTORY_HANDLE = os.add_dll_directory(sdk_path)
    if sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)

    try:
        return importlib.import_module("xCoreSDK_python")
    except ImportError as exc:
        raise ImportError(
            "Unable to load xCoreSDK_python. This repository bundles the CPython "
            "3.12 64-bit Windows build; run it with 64-bit Python 3.12."
        ) from exc


class RokaeRobot:
    """Project-facing interface for a Rokae robot controlled by xCoreSDK.

    Public pose units are ``[m, m, m, rad, rad, rad]`` in the robot base frame.
    Joint positions are SDK realtime values in rad.  TCP and joint velocities
    are host-time finite differences between consecutive realtime frames.
    """

    def __init__(
        self,
        ip_address: str,
        local_ip: str = "",
        robot_class: str = "xMateRobot",
        state_interval_ms: int = 8,
        max_linear_speed_m_s: float = 1.0,
        command_cache_size: int = 1,
        rt_network_tolerance_percent: int = 20,
        rt_filter_hz: float = 50.0,
        collision_source: str = "query",
        collision_event_max_age_s: float | None = None,
    ):
        validate_collision_source(collision_source, collision_event_max_age_s)
        if state_interval_ms not in (1, 2, 4, 8, 1000):
            raise ValueError("state_interval_ms must be one of 1, 2, 4, 8, or 1000")
        if max_linear_speed_m_s <= 0:
            raise ValueError("max_linear_speed_m_s must be positive")
        if not 1 <= command_cache_size <= 300:
            raise ValueError("command_cache_size must be between 1 and 300")
        if not 0 <= rt_network_tolerance_percent <= 100:
            raise ValueError("rt_network_tolerance_percent must be between 0 and 100")
        if not 1.0 <= rt_filter_hz <= 1000.0:
            raise ValueError("rt_filter_hz must be between 1 and 1000 Hz")

        self.ip_address = ip_address
        self.local_ip = local_ip
        self.robot_class = robot_class
        self.state_interval_ms = state_interval_ms
        self.max_linear_speed_m_s = float(max_linear_speed_m_s)
        self.command_cache_size = int(command_cache_size)
        self.rt_network_tolerance_percent = int(rt_network_tolerance_percent)
        self.rt_filter_hz = float(rt_filter_hz)

        self._sdk = None
        self._robot = None
        self._robot_info = None
        self._force_control = None
        self._rt_controller = None
        self._rt_callback = None
        self._rt_target_native: tuple[float, ...] | None = None
        self._rt_active = False
        self._rt_stop_requested = threading.Event()
        self._rt_finish_issued = threading.Event()
        self._rt_callback_count = 0
        self._rt_loop_stopped = True
        self._rt_move_stopped = True
        self._rt_schedule_native: tuple[tuple[float, ...], ...] | None = None
        self._rt_schedule_times_s: tuple[float, ...] | None = None
        self._rt_schedule_lateness_s: float | None = None
        self._rt_schedule_admitted_index = -1
        self._rt_schedule_dispatched_index = -1
        self._rt_schedule_timing_armed = False
        self._rt_schedule_origin_s: float | None = None
        self._rt_schedule_fault: str | None = None
        self._rt_schedule_dispatches: list[tuple[int, int, int]] = []
        self._rt_schedule_event = threading.Event()
        self._rt_schedule_use_windows_callback_priority = False
        self._rt_callback_avrt = None
        self._rt_callback_mmcss_handle = None
        self._state_avrt = None
        self._state_mmcss_handle = None
        self._sdk_lock = threading.RLock()
        # xCoreSDK state reception and getEndTorque are independent producer
        # loops.  Keep their host-side serialization domains separate so a
        # slow wrench query cannot take the state-cache or command-target lock.
        # Native thread-safety and physical timing still require Windows/robot
        # validation; this is not evidence of controller-side synchronization.
        self._state_sdk_lock = threading.RLock()
        self._wrench_sdk_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._state_thread: threading.Thread | None = None
        self._state_running = False
        self._state_streaming = False
        self._state_ready = threading.Event()
        self._last_state_time: float | None = None
        self._state_sequence_id = 0
        self._state_error: str | None = None
        self._controller_motion_fault = False
        self._state_capture_buffer: StateFrameBuffer | None = None
        self._state_keypads: tuple[bool, ...] | None = None
        self._state_wall_time_iso: str | None = None
        self._sdk_version: str | None = None
        self._collision_state: bool | None = None
        self._collision_error: str | None = None
        self.collision_source = collision_source
        self._safety_events = (
            SafetyEventMonitor(collision_event_max_age_s) if collision_source == "events" else None
        )
        self._safety_event_callback = None
        self._disconnect_requested = False
        self._joint_soft_limits_rad: tuple[tuple[float, float], ...] | None = None
        self._joint_soft_limit_error: str | None = None

        self.is_connected = False
        self.robot_mode = "DISCONNECTED"
        self.current_speed_ratio = 0
        self.cartesian_pose: list[float] | None = None
        self.cartesian_matrix: list[float] | None = None
        self.tcp_speed: list[float] | None = None
        self.joint_angles: list[float] | None = None
        self.actual_joint_speeds: list[float] | None = None
        self._pre_drag_powered = False
        self._pre_drag_automatic = False

    @staticmethod
    def _check_ec(action: str, ec: dict[str, Any]) -> None:
        code = int(ec.get("ec", 0))
        if code != 0:
            message = ec.get("message", "unknown xCoreSDK error")
            raise RuntimeError(f"xCoreSDK {action} failed ({code}): {message}")

    def _call(self, action: str, method, *args):
        ec: dict[str, Any] = {}
        with self._sdk_lock:
            result = method(*args, ec)
        self._check_ec(action, ec)
        return result

    def _require_connected(self) -> None:
        if not self.is_connected or self._robot is None:
            raise ConnectionError("Robot is not connected")

    def connect(self) -> None:
        """Connect and start observation-only state feedback.

        This path deliberately does not select a motion-control mode, change
        command-cache settings, clear alarms, power servos, or issue motion.
        The SDK connection/disconnection implementation may still have
        controller-session side effects and therefore needs a supervised
        Windows validation before being treated as an observation session.
        """
        if self.is_connected:
            return

        self._disconnect_requested = False
        self._sdk = _load_sdk()
        sdk_version = str(self._sdk.BaseRobot.sdkVersion())
        if sdk_version != _EXPECTED_SDK_VERSION:
            raise RuntimeError(
                f"Expected xCoreSDK {_EXPECTED_SDK_VERSION}, but loaded {sdk_version}. "
                "Check hardware/windows/xcoresdk and the Python DLL search path."
            )
        self._sdk_version = sdk_version
        robot_type = getattr(self._sdk, self.robot_class, None)
        if robot_type is None:
            raise ValueError(f"Unknown xCoreSDK robot class: {self.robot_class}")

        try:
            # Use one unambiguous vendor-supported connection style.  The
            # alternate xMateRobot(remoteIP[, localIP]) constructor is shown in
            # examples as already usable without connectToRobot(), so combining
            # both styles risks a duplicate connection.
            self._robot = robot_type()
            with self._sdk_lock:
                if self.local_ip:
                    self._robot.connectToRobot(self.ip_address, self.local_ip)
                else:
                    self._robot.connectToRobot(self.ip_address)
            self.is_connected = True
            self._robot_info = self._call("robotInfo", self._robot.robotInfo)
            if int(self._robot_info.joint_num) != 6:
                raise RuntimeError(
                    "This project adapter currently requires a 6-axis robot, but "
                    f"the controller reported {self._robot_info.joint_num} axes"
                )
            logger.info(
                "Connected to Rokae %s (controller %s, xCoreSDK %s)",
                self._robot_info.type,
                self._robot_info.version,
                sdk_version,
            )
            force_control_factory = getattr(self._robot, "forceControl", None)
            if force_control_factory is None:
                raise RuntimeError(
                    f"xCoreSDK robot class {self.robot_class} does not expose "
                    "built-in force sensing"
                )
            self._force_control = force_control_factory()
            try:
                self._joint_soft_limits_rad = self._read_joint_soft_limits_rad()
                self._joint_soft_limit_error = None
            except Exception as exc:
                # The safety layer decides whether unavailable soft limits are
                # acceptable for the current operation; never invent defaults.
                self._joint_soft_limits_rad = None
                self._joint_soft_limit_error = (
                    f"joint_soft_limit_query_error:{type(exc).__name__}:{exc}"
                )
                logger.warning("Unable to read xCoreSDK joint soft limits: %s", exc)
            self.start_state_stream()
            self._refresh_operation_state()
            if self._safety_events is not None:
                self.start_safety_events()
            elif self.collision_source == "controller":
                self.start_controller_safety_events()
        except Exception as connection_exc:
            try:
                self._cleanup_failed_connection()
            except BaseException as cleanup_exc:
                if hasattr(connection_exc, "add_note"):
                    connection_exc.add_note(
                        "xCoreSDK failed-connection cleanup was not confirmed; "
                        "native handles were retained: "
                        f"{type(cleanup_exc).__name__}:{cleanup_exc}"
                    )
            raise

    def _cleanup_failed_connection(self) -> None:
        """Strict cleanup that retains retryable handles on any uncertainty."""

        self._invalidate_safety_events("safety_event_connection_failed")
        self._stop_safety_events()
        self._stop_realtime_impl(raise_on_error=True)
        self.stop_state_stream()
        if self._robot is not None:
            self._call(
                "disconnectFromRobot",
                self._robot.disconnectFromRobot,
            )
        self._clear_after_confirmed_disconnect()

    def _clear_after_confirmed_disconnect(self) -> None:
        """Clear local handles only after native disconnect has succeeded."""

        self._invalidate_safety_events("safety_event_disconnected")
        self._safety_event_callback = None
        self._robot = None
        self._robot_info = None
        self._force_control = None
        self._rt_controller = None
        self._joint_soft_limits_rad = None
        self._joint_soft_limit_error = None
        self._clear_cached_state()
        self.is_connected = False
        self.robot_mode = "DISCONNECTED"
        self._state_ready.clear()

    def _clear_cached_state(self) -> None:
        """Discard a previous connection's RT cache instead of reusing it."""
        with self._state_lock:
            self.cartesian_pose = None
            self.cartesian_matrix = None
            self.tcp_speed = None
            self.joint_angles = None
            self.actual_joint_speeds = None
            self._last_state_time = None
            self._state_sequence_id = 0
            self._state_wall_time_iso = None
            self._state_keypads = None
            self._state_error = "robot_state_disconnected"
            self._state_capture_buffer = None

    def disconnect(self) -> None:
        """Stop feedback and disconnect. Calling this repeatedly is safe."""
        self._disconnect_requested = True
        self._invalidate_safety_events("safety_event_disconnect_requested")
        if self._robot is None:
            self._clear_cached_state()
            self.is_connected = False
            self.robot_mode = "DISCONNECTED"
            self._state_ready.clear()
            return

        # A failed realtime stop or a producer still inside updateRobotState
        # leaves native activity uncertain.  Preserve every handle and refuse
        # disconnect so the caller can retry or escalate to supervised manual
        # recovery without a false local "DISCONNECTED" state.
        # The vendor retains the Python callback until explicitly cancelled.
        # Drop that registration before interpreter teardown or native
        # disconnect so no SDK thread can call a released Python object.
        self._stop_safety_events()
        self._stop_realtime_impl(raise_on_error=True)
        self.stop_state_stream()
        self._call("disconnectFromRobot", self._robot.disconnectFromRobot)
        self._clear_after_confirmed_disconnect()

    def start_state_stream(self) -> None:
        """Start the receive-only RT state cache; calling repeatedly is safe."""
        self._require_connected()
        if self._state_streaming and self._state_running:
            return
        from xCoreSDK_python import RtSupportedFields

        interval = timedelta(milliseconds=self.state_interval_ms)
        # v0.7.0 exposes these three fields only; velocity/torque/wrench and
        # controller time are intentionally not requested because they are not
        # part of RtSupportedFields.
        fields = [
            RtSupportedFields.tcpPose_m,
            RtSupportedFields.tcpPoseAbc_m,
            RtSupportedFields.jointPos_m,
            RtSupportedFields.keypads,
        ]
        with self._state_sdk_lock:
            self._robot.startReceiveRobotState(interval, fields)
        self._state_streaming = True
        self._state_running = True
        self._state_ready.clear()
        self._last_state_time = None
        self._state_sequence_id = 0
        self._state_error = None
        self._state_thread = threading.Thread(
            target=self._state_loop,
            name="rokae-xcore-state",
            daemon=True,
        )
        self._state_thread.start()
        if not self._state_ready.wait(timeout=3.0):
            raise TimeoutError("Timed out waiting for the first xCoreSDK state frame")

    # Kept as a private compatibility alias for older offline tests/tools.
    _start_state_stream = start_state_stream

    def stop_state_stream(self) -> None:
        """Stop only receive-side state resources; calling repeatedly is safe."""
        self._invalidate_safety_events("safety_event_state_stream_stopped")
        self._state_running = False
        thread = self._state_thread
        if thread is threading.current_thread():
            self._state_ready.clear()
            raise RuntimeError(
                "xCoreSDK state stream cannot be stopped from its producer thread"
            )
        if thread is not None:
            thread.join(timeout=1.0)
            if thread.is_alive():
                # updateRobotState may still own _state_sdk_lock.  Never block
                # on that same lock or lose the only live-thread handle.
                self._state_ready.clear()
                raise RuntimeError(
                    "xCoreSDK state producer did not stop within 1.0s; "
                    "refusing stopReceiveRobotState and disconnect"
                )
            self._state_thread = None
        if self._state_streaming and self._robot is not None:
            try:
                with self._state_sdk_lock:
                    self._robot.stopReceiveRobotState()
            except Exception as exc:
                logger.warning("Unable to stop xCoreSDK state stream: %s", exc)
                # Keep the streaming flag true so a subsequent cleanup attempt
                # retries the native stop instead of claiming success.
                self._state_ready.clear()
                raise RuntimeError(
                    "xCoreSDK stopReceiveRobotState was not confirmed"
                ) from exc
            self._state_streaming = False
        self._state_ready.clear()

    def _state_loop(self) -> None:
        from xCoreSDK_python import RtSupportedFields

        # Do not use a positive updateRobotState timeout here.  The pybind call
        # may retain CPython's GIL for the whole timeout (16 ms with the normal
        # 8 ms state stream), which prevents xCoreSDK's Python 1 kHz command
        # callback from producing fresh commands and can trip controller error
        # 19-kInstabilityDetection.  The SDK already supports a zero-timeout
        # queue probe (also used below to drain old frames).  Poll it and sleep
        # outside the extension when empty: time.sleep releases the GIL while
        # preserving the independent state/safety stream.
        nonblocking_timeout = timedelta(milliseconds=0)
        try:
            while self._state_running:
                if (
                    self._rt_schedule_use_windows_callback_priority
                    and self._state_mmcss_handle is None
                ):
                    try:
                        self._state_avrt, self._state_mmcss_handle = (
                            self._register_current_thread_mmcss()
                        )
                    except BaseException as exc:
                        self._mark_state_error(exc)
                        return
                try:
                    with self._state_sdk_lock:
                        updated = self._robot.updateRobotState(nonblocking_timeout)
                        if not updated:
                            time.sleep(_STATE_NONBLOCKING_POLL_S)
                            continue
                        # The SDK queue does not overwrite old frames. Drain every
                        # immediately available frame before reading fields so the
                        # application observes the newest controller state.
                        while self._robot.updateRobotState(timedelta(milliseconds=0)):
                            pass
                        tcp_matrix = self._sdk.PyTypeVectorDouble()
                        tcp = self._sdk.PyTypeVectorDouble()
                        joints = self._sdk.PyTypeVectorDouble()
                        keypads = self._sdk.PyTypeVectorBool()
                        self._robot.getStateData(
                            RtSupportedFields.tcpPose_m, tcp_matrix, 16
                        )
                        self._robot.getStateData(RtSupportedFields.tcpPoseAbc_m, tcp, 6)
                        self._robot.getStateData(RtSupportedFields.jointPos_m, joints, 6)
                        self._robot.getStateData(RtSupportedFields.keypads, keypads)
                        tcp_matrix_native = list(tcp_matrix.content())
                        tcp_native = list(tcp.content())
                        joints_native = list(joints.content())
                        keypad_native = tuple(bool(value) for value in keypads.content())
                    received_s = time.perf_counter_ns() / 1_000_000_000.0
                    # In controller-owned collision mode, receive the SDK safety
                    # event instead of polling hasMotionError() here.  On Windows
                    # xCoreSDK 0.7.0 that native poll can occasionally retain the
                    # Python GIL for over 100 ms, starving both this state producer
                    # and the 1 kHz Python command callback.  The event callback is
                    # edge-driven and the controller remains the safety owner.
                    if self._controller_motion_fault:
                        raise RuntimeError("controller_realtime_motion_error")
                    self._accept_state(
                        tcp_native,
                        joints_native,
                        received_s,
                        keypad_native,
                        tcp_matrix_native=tcp_matrix_native,
                    )
                except Exception as exc:
                    if self._state_running:
                        self._mark_state_error(exc)
                        logger.warning("xCoreSDK state update failed: %s", exc)
                        time.sleep(0.05)
        finally:
            if self._state_mmcss_handle is not None and self._state_avrt is not None:
                if not self._state_avrt.AvRevertMmThreadCharacteristics(
                    self._state_mmcss_handle
                ):
                    logger.warning("Unable to restore state-thread MMCSS priority")
                self._state_mmcss_handle = None
                self._state_avrt = None

    def _accept_state(
        self,
        tcp_native: Sequence[float],
        joints_native: Sequence[float],
        now: float,
        keypads: Sequence[bool] | None = None,
        *,
        tcp_matrix_native: Sequence[float] | None = None,
    ) -> None:
        if len(tcp_native) < 6 or len(joints_native) < 6:
            raise ValueError("xCoreSDK returned an incomplete state frame")
        matrix = None
        if tcp_matrix_native is not None:
            if len(tcp_matrix_native) < 16:
                raise ValueError("xCoreSDK returned an incomplete Cartesian matrix")
            matrix = [float(value) for value in tcp_matrix_native[:16]]
            if not finite_vector(matrix, 16):
                raise ValueError("xCoreSDK returned a non-finite Cartesian matrix")

        pose = self._pose_from_sdk(tcp_native)
        joints = [float(value) for value in joints_native[:6]]
        if not finite_vector(joints, 6):
            raise ValueError("xCoreSDK returned non-finite joint positions")
        with self._state_lock:
            if self._last_state_time is None:
                # The first frame has no predecessor.  Leave velocity absent
                # rather than encoding an unmeasured zero velocity.
                tcp_speed = None
                joint_speed = None
            else:
                dt = now - self._last_state_time
                if dt <= 0:
                    raise ValueError("Non-increasing host time in state stream")
                tcp_speed = [
                    (pose[i] - self.cartesian_pose[i]) / dt for i in range(6)
                ]
                joint_speed = [
                    (joints[i] - self.joint_angles[i]) / dt for i in range(6)
                ]
            self.cartesian_pose = pose
            self.cartesian_matrix = matrix
            self.tcp_speed = tcp_speed
            self.joint_angles = joints
            self.actual_joint_speeds = joint_speed
            self._last_state_time = now
            self._state_wall_time_iso = utc_now_iso()
            self._state_keypads = tuple(bool(value) for value in keypads) if keypads else ()
            self._state_sequence_id += 1
            self._state_error = None
            if self._state_capture_buffer is not None:
                self._state_capture_buffer.publish(self._state_frame_locked())
        self._state_ready.set()

    def _mark_state_error(self, exc: BaseException) -> None:
        """Make stream faults visible to collector and SafetyGuard immediately."""
        with self._state_lock:
            self._state_error = f"robot_state_stream_error:{type(exc).__name__}:{exc}"
        self._invalidate_safety_events("safety_event_state_stream_error")

    @staticmethod
    def _pose_to_sdk(pose: Sequence[float]) -> list[float]:
        if len(pose) < 6:
            raise ValueError("Cartesian pose must contain 6 values")
        values = [float(value) for value in pose[:6]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Cartesian pose must contain only finite values")
        return values

    @staticmethod
    def _pose_from_sdk(pose: Sequence[float]) -> list[float]:
        if len(pose) < 6:
            raise ValueError("Cartesian pose must contain 6 values")
        values = [float(value) for value in pose[:6]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Cartesian pose must contain only finite values")
        return values

    @staticmethod
    def _pose_to_realtime_matrix(pose: Sequence[float]) -> list[float]:
        """Return the row-major matrix required by RT Cartesian commands.

        xCoreSDK's six-value ``CartesianPosition`` constructor initializes
        only ``trans``/``rpy``.  The realtime position callback consumes the
        separate 16-value ``pos`` field, so passing six values produces an
        all-zero realtime matrix even though ``trans`` and ``rpy`` look valid.
        """

        values = RokaeRobot._pose_to_sdk(pose)
        rotation = rpy_euler_xyz_rotation_matrix(values[3:6])
        return [
            rotation[0][0], rotation[0][1], rotation[0][2], values[0],
            rotation[1][0], rotation[1][1], rotation[1][2], values[1],
            rotation[2][0], rotation[2][1], rotation[2][2], values[2],
            0.0, 0.0, 0.0, 1.0,
        ]

    @staticmethod
    def _interpolate_realtime_translation(
        start: Sequence[float], end: Sequence[float], fraction: float
    ) -> tuple[float, ...]:
        """Interpolate translation while preserving a reviewed fixed rotation."""

        alpha = min(1.0, max(0.0, float(fraction)))
        if alpha <= 0.0:
            return tuple(start)
        if alpha >= 1.0:
            return tuple(end)
        result = list(start)
        for index in (3, 7, 11):
            result[index] = start[index] + alpha * (end[index] - start[index])
        return tuple(result)

    def clear_error(self) -> None:
        self._require_connected()
        self._call("clearServoAlarm", self._robot.clearServoAlarm)

    def reset(self) -> None:
        self._require_connected()
        self._call("moveReset", self._robot.moveReset)

    def enable(self, load: float = 0.0) -> None:
        """Switch to automatic mode, power on, and prepare NRT commands.

        Payload configuration remains the controller's configured toolset. The
        ``load`` argument is retained for the project interface and must be zero.
        """
        self._require_connected()
        if self._rt_active:
            raise RuntimeError("Stop realtime control before enabling NRT mode")
        if self._rt_controller is not None:
            self.stop_realtime(switch_to_nrt=True)
        if load != 0.0:
            raise ValueError(
                "Set the Rokae payload in the controller toolset; enable(load=...) "
                "only supports load=0.0"
            )
        self._call(
            "setOperateMode",
            self._robot.setOperateMode,
            self._sdk.OperateMode.automatic,
        )
        self._call(
            "setMotionControlMode",
            self._robot.setMotionControlMode,
            self._sdk.MotionControlMode.NrtCommandMode,
        )
        self._call("setPowerState", self._robot.setPowerState, True)
        self._call("setDefaultZone", self._robot.setDefaultZone, 0.0)
        self.reset()
        self._refresh_operation_state()

    def enable_realtime(self, load: float = 0.0) -> None:
        """Power on in xCoreSDK 0.7.0 realtime command mode.

        Realtime traffic uses a second network channel, so ``local_ip`` must be
        the address of the Windows network adapter connected to the robot.
        """
        self._require_connected()
        if not self.local_ip:
            raise ValueError(
                "ROBOT_LOCAL_IP is required for xCoreSDK realtime control; set it "
                "to this Windows PC's address on the robot subnet"
            )
        if load != 0.0:
            raise ValueError(
                "Set the Rokae payload in the controller toolset; "
                "enable_realtime(load=...) only supports load=0.0"
            )
        if self._rt_active:
            return

        self._call(
            "setOperateMode",
            self._robot.setOperateMode,
            self._sdk.OperateMode.automatic,
        )
        # The SDK explicitly requires network tolerance to be configured before
        # switching to RtCommandMode.
        self._call(
            "setRtNetworkTolerance",
            self._robot.setRtNetworkTolerance,
            self.rt_network_tolerance_percent,
        )
        self._call(
            "setMotionControlMode",
            self._robot.setMotionControlMode,
            self._sdk.MotionControlMode.RtCommandMode,
        )
        self._call("setPowerState", self._robot.setPowerState, True)

        try:
            with self._sdk_lock:
                self._rt_controller = self._robot.getRtMotionController()
            self._call(
                "setFilterFrequency",
                self._rt_controller.setFilterFrequency,
                self.rt_filter_hz,
                self.rt_filter_hz,
                self.rt_filter_hz,
            )
        except Exception:
            self._stop_realtime_best_effort()
            try:
                self._call("setPowerState", self._robot.setPowerState, False)
            except Exception as power_exc:
                logger.warning("Unable to power down after realtime setup failure: %s", power_exc)
            raise
        self._refresh_operation_state()

    def _realtime_prepared_state(self) -> dict[str, Any]:
        """Best-effort readback of the queryable realtime preparation state."""
        state: dict[str, Any] = {
            "local_ip": self.local_ip or None,
            "rt_network_tolerance_percent": self.rt_network_tolerance_percent,
            "rt_filter_hz": self.rt_filter_hz,
            "rt_controller_obtained": self._rt_controller is not None,
            "rt_loop_active": bool(self._rt_active),
        }
        try:
            state["operate_mode"] = str(self._call("operateMode", self._robot.operateMode))
        except Exception as exc:
            state["operate_mode_error"] = f"{type(exc).__name__}:{exc}"
        try:
            state["power_state"] = str(self._call("powerState", self._robot.powerState))
        except Exception as exc:
            state["power_state_error"] = f"{type(exc).__name__}:{exc}"
        try:
            state["operation_state"] = str(self._refresh_operation_state())
        except Exception as exc:
            state["operation_state_error"] = f"{type(exc).__name__}:{exc}"
        return state

    def attach_externally_prepared_realtime(
        self,
        *,
        reviewed_filter_hz: float,
    ) -> None:
        """Attach to realtime Cartesian control without changing mode or power.

        The operator must have prepared automatic mode, servo power, realtime
        command mode, and network tolerance outside this method.  This method
        verifies the queryable mode/power state, obtains the SDK's confirmed
        realtime controller, and configures only its command filter.  It never
        clears errors, powers on, or changes a motion-control mode.
        """
        self._require_connected()
        if (
            isinstance(reviewed_filter_hz, bool)
            or not isinstance(reviewed_filter_hz, (int, float))
            or not math.isfinite(float(reviewed_filter_hz))
            or not 1.0 <= float(reviewed_filter_hz) <= 1000.0
        ):
            raise ValueError(
                "reviewed_filter_hz must be an explicitly reviewed value in "
                "[1, 1000] Hz"
            )
        if not self.local_ip:
            raise ValueError(
                "ROBOT_LOCAL_IP is required for xCoreSDK realtime control"
            )
        if self._rt_controller is not None:
            operation_state = self._refresh_operation_state()
            if operation_state != self._sdk.OperationState.rtControlling:
                raise RuntimeError(
                    "existing realtime controller is not in rtControlling state"
                )
            if self._rt_active:
                raise RuntimeError(
                    "cannot attach: realtime loop was already active outside executor"
                )
            return
        operation_state = self._refresh_operation_state()
        if operation_state != self._sdk.OperationState.idle:
            raise RuntimeError("robot must be idle before realtime attachment")
        operate_mode = self._call("operateMode", self._robot.operateMode)
        power_state = self._call("powerState", self._robot.powerState)
        if operate_mode != self._sdk.OperateMode.automatic:
            raise RuntimeError(
                "operator must prepare automatic mode outside the program"
            )
        if power_state != self._sdk.PowerState.on:
            raise RuntimeError(
                "operator must prepare servo power outside the program"
            )
        try:
            with self._sdk_lock:
                controller = self._robot.getRtMotionController()
            self._call(
                "setFilterFrequency",
                controller.setFilterFrequency,
                float(reviewed_filter_hz),
                float(reviewed_filter_hz),
                float(reviewed_filter_hz),
            )
        except Exception as exc:
            raise RuntimeError(
                "unable to attach realtime controller; verify external RtCommandMode "
                "and network-tolerance preparation"
            ) from exc
        self._rt_controller = controller
        operation_state = self._refresh_operation_state()
        if operation_state != self._sdk.OperationState.rtControlling:
            self._rt_controller = None
            raise RuntimeError(
                "robot did not enter rtControlling state during realtime attachment"
            )

    def start_realtime_cartesian(
        self, initial_pose: Sequence[float] | None = None
    ) -> None:
        """Start the SDK's 1 ms Cartesian callback scheduler.

        The application may update the held target at 50 Hz with
        :meth:`set_realtime_cartesian_target`; xCoreSDK itself invokes the
        callback at the controller's required 1 ms period.
        """
        self._require_connected()
        if self._rt_controller is None:
            raise RuntimeError(
                "Call attach_externally_prepared_realtime(reviewed_filter_hz=...) "
                "before starting "
                "gated realtime motion"
            )
        if self._rt_active:
            raise RuntimeError("Realtime Cartesian control is already active")

        if initial_pose is None:
            if not self._state_ready.is_set():
                raise RuntimeError("No robot state is available for the realtime hold pose")
            initial_pose = self.get_cartesian_pose()
        self._rt_target_native = tuple(
            self._pose_to_realtime_matrix(initial_pose)
        )
        self._rt_stop_requested.clear()
        self._rt_finish_issued.clear()
        self._rt_callback_count = 0
        sdk = self._sdk

        def cartesian_callback():
            target = self._rt_target_native
            if target is None:
                raise RuntimeError("Realtime Cartesian target is unavailable")
            callback_started_ns = time.perf_counter_ns()
            schedule = self._rt_schedule_native
            schedule_times = self._rt_schedule_times_s
            if schedule is not None and schedule_times is not None:
                if (
                    self._rt_schedule_use_windows_callback_priority
                    and self._rt_callback_mmcss_handle is None
                ):
                    try:
                        self._enter_realtime_callback_priority()
                    except BaseException as exc:
                        self._rt_schedule_fault = (
                            "realtime callback priority setup failed: "
                            f"{type(exc).__name__}:{exc}"
                        )
                now_s = callback_started_ns / 1e9
                if self._rt_schedule_dispatched_index < 0:
                    if self._rt_schedule_admitted_index < 0:
                        self._rt_schedule_fault = (
                            "initial realtime schedule target was not admitted"
                        )
                    else:
                        self._rt_schedule_dispatched_index = 0
                        self._rt_target_native = schedule[0]
                        target = schedule[0]
                        self._rt_schedule_dispatches.append(
                            (0, callback_started_ns, time.perf_counter_ns())
                        )
                        self._rt_schedule_event.set()
                elif not self._rt_schedule_timing_armed:
                    pass
                elif self._rt_schedule_origin_s is None:
                    self._rt_schedule_fault = (
                        "realtime schedule timing was armed without an origin"
                    )
                else:
                    next_index = self._rt_schedule_dispatched_index + 1
                    if next_index < len(schedule):
                        deadline_s = (
                            self._rt_schedule_origin_s + schedule_times[next_index]
                        )
                        if now_s >= deadline_s:
                            lateness_s = now_s - deadline_s
                            if self._rt_schedule_admitted_index < next_index:
                                self._rt_schedule_fault = (
                                    "realtime schedule target was not admitted before "
                                    f"deadline: index={next_index}"
                                )
                            elif (
                                self._rt_schedule_lateness_s is None
                                or lateness_s > self._rt_schedule_lateness_s
                            ):
                                self._rt_schedule_fault = (
                                    "realtime callback deadline missed; refusing late "
                                    f"dispatch: index={next_index};"
                                    f"lateness={lateness_s:.6f}s"
                                )
                            else:
                                target = schedule[next_index]
                                self._rt_target_native = target
                                self._rt_schedule_dispatched_index = next_index
                                self._rt_schedule_dispatches.append(
                                    (
                                        next_index,
                                        callback_started_ns,
                                        time.perf_counter_ns(),
                                    )
                                )
                                self._rt_schedule_event.set()
                        elif self._rt_schedule_admitted_index >= next_index:
                            segment_start_s = (
                                self._rt_schedule_origin_s
                                + schedule_times[self._rt_schedule_dispatched_index]
                            )
                            segment_duration_s = deadline_s - segment_start_s
                            if segment_duration_s <= 0.0:
                                self._rt_schedule_fault = (
                                    "realtime schedule interpolation interval is invalid"
                                )
                            else:
                                fraction = (
                                    now_s - segment_start_s
                                ) / segment_duration_s
                                target = self._interpolate_realtime_translation(
                                    schedule[self._rt_schedule_dispatched_index],
                                    schedule[next_index],
                                    fraction,
                                )
                                self._rt_target_native = target
            command = sdk.CartesianPosition(target)
            self._rt_callback_count += 1
            if self._rt_stop_requested.is_set() or self._rt_schedule_fault is not None:
                # xCoreSDK documents setFinished() as the callback-safe way to
                # stop motion and stop further callback invocations.  Calling
                # stopLoop() from a Python thread while the SDK callback thread
                # is trying to acquire the GIL can deadlock inside the native
                # join path, so termination is handed back through the callback.
                command.setFinished()
                self._rt_finish_issued.set()
                self._rt_schedule_event.set()
                try:
                    self._leave_realtime_callback_priority()
                except BaseException as exc:
                    if self._rt_schedule_fault is None:
                        self._rt_schedule_fault = (
                            "realtime callback priority restore failed: "
                            f"{type(exc).__name__}:{exc}"
                        )
            return command

        self._rt_callback = cartesian_callback
        move_attempted = False
        try:
            with self._sdk_lock:
                self._rt_controller.setControlLoopCar(
                    self._rt_callback,
                    0,
                    False,
                )
                move_attempted = True
                self._rt_loop_stopped = False
                self._rt_move_stopped = False
                self._rt_controller.startMove(
                    self._sdk.RtControllerMode.cartesianPosition
                )
                # Non-blocking starts the SDK-owned periodic task. It must later
                # be paired with stopLoop(), as required by the 0.7.0 API.
                self._rt_controller.startLoop(False)
                # Publish active state before releasing the same lock used by
                # stop, so a concurrent request cannot observe a started loop
                # as inactive and skip stopLoop/stopMove.
                self._rt_active = True
        except Exception as start_exc:
            cleanup_failures: list[str] = []
            # startMove/startLoop may have a controller-side effect before an
            # exception reaches Python.  Once startMove was attempted, always
            # try both paired stop calls instead of guessing how far native
            # startup progressed.
            if move_attempted:
                try:
                    self._rt_controller.stopLoop()
                except Exception as stop_exc:
                    cleanup_failures.append(
                        f"stopLoop:{type(stop_exc).__name__}:{stop_exc}"
                    )
                    logger.warning(
                        "Unable to stop partially started realtime loop: %s",
                        stop_exc,
                    )
                try:
                    self._rt_controller.stopMove()
                except Exception as stop_exc:
                    cleanup_failures.append(
                        f"stopMove:{type(stop_exc).__name__}:{stop_exc}"
                    )
                    logger.warning(
                        "Unable to stop partially started realtime move: %s",
                        stop_exc,
                    )
            if cleanup_failures:
                # Keep a valid hold callback/target published.  Clearing it
                # while a native loop may still be alive would turn a stop
                # failure into repeated callback exceptions.
                self._rt_active = True
                self.robot_mode = "RT_START_FAILED_STOP_UNCONFIRMED"
                raise RuntimeError(
                    "realtime start failed and cleanup was not confirmed: "
                    + ";".join(cleanup_failures)
                ) from start_exc
            self._rt_active = False
            self._rt_callback = None
            self._rt_target_native = None
            raise
        self.robot_mode = "RT_CONTROLLING"

    def configure_realtime_cartesian_schedule(
        self,
        poses: Sequence[Sequence[float]],
        times_s: Sequence[float],
        *,
        max_lateness_s: float,
        use_windows_callback_priority: bool = False,
    ) -> None:
        """Preload fixed-orientation targets for 1 kHz translation interpolation."""
        if self._rt_active:
            raise RuntimeError("cannot configure an active realtime schedule")
        if self._rt_controller is None:
            raise RuntimeError("realtime controller is not attached")
        times = tuple(float(value) for value in times_s)
        native = tuple(
            tuple(self._pose_to_realtime_matrix(pose)) for pose in poses
        )
        lateness = float(max_lateness_s)
        if len(native) < 2 or len(native) != len(times):
            raise ValueError("realtime schedule requires matching target/time arrays")
        if not all(math.isfinite(value) for value in times) or not all(
            later > earlier for earlier, later in zip(times, times[1:])
        ):
            raise ValueError("realtime schedule times must be finite and increasing")
        if not math.isclose(times[0], 0.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("realtime schedule must start at time zero")
        if not math.isfinite(lateness) or lateness <= 0.0:
            raise ValueError("max_lateness_s must be finite and positive")
        if type(use_windows_callback_priority) is not bool:
            raise TypeError("use_windows_callback_priority must be bool")
        if not all(all(math.isfinite(value) for value in pose) for pose in native):
            raise ValueError("realtime schedule targets must be finite")
        fixed_matrix_indices = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15)
        reference = native[0]
        if any(
            not all(
                math.isclose(
                    pose[index], reference[index], rel_tol=0.0, abs_tol=1e-12
                )
                for index in fixed_matrix_indices
            )
            for pose in native[1:]
        ):
            raise ValueError(
                "realtime schedule interpolation requires a fixed orientation"
            )
        self._rt_schedule_native = native
        self._rt_schedule_times_s = times
        self._rt_schedule_lateness_s = lateness
        self._rt_schedule_admitted_index = -1
        self._rt_schedule_dispatched_index = -1
        self._rt_schedule_timing_armed = False
        self._rt_schedule_origin_s = None
        self._rt_schedule_fault = None
        self._rt_schedule_dispatches = []
        self._rt_schedule_event.clear()
        self._rt_schedule_use_windows_callback_priority = bool(
            use_windows_callback_priority and sys.platform == "win32"
        )

    def _enter_realtime_callback_priority(self) -> None:
        """Register the actual SDK callback thread with Windows MMCSS."""
        if not self._rt_schedule_use_windows_callback_priority:
            return
        avrt, handle = self._register_current_thread_mmcss()
        self._rt_callback_avrt = avrt
        self._rt_callback_mmcss_handle = handle

    @staticmethod
    def _register_current_thread_mmcss():
        import ctypes
        from ctypes import wintypes

        avrt = ctypes.WinDLL("avrt", use_last_error=True)
        avrt.AvSetMmThreadCharacteristicsW.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
        avrt.AvSetMmThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        avrt.AvSetMmThreadPriority.restype = wintypes.BOOL
        avrt.AvRevertMmThreadCharacteristics.argtypes = [wintypes.HANDLE]
        avrt.AvRevertMmThreadCharacteristics.restype = wintypes.BOOL
        task_index = wintypes.DWORD(0)
        handle = avrt.AvSetMmThreadCharacteristicsW(
            "Pro Audio", ctypes.byref(task_index)
        )
        if not handle:
            raise RuntimeError(
                f"AvSetMmThreadCharacteristicsW failed: {ctypes.get_last_error()}"
            )
        if not avrt.AvSetMmThreadPriority(handle, 1):
            error = ctypes.get_last_error()
            avrt.AvRevertMmThreadCharacteristics(handle)
            raise RuntimeError(f"AvSetMmThreadPriority failed: {error}")
        return avrt, handle

    def _leave_realtime_callback_priority(self) -> None:
        handle = self._rt_callback_mmcss_handle
        avrt = self._rt_callback_avrt
        if handle is None or avrt is None:
            return
        if not avrt.AvRevertMmThreadCharacteristics(handle):
            raise RuntimeError("AvRevertMmThreadCharacteristics failed")
        self._rt_callback_mmcss_handle = None
        self._rt_callback_avrt = None

    def admit_realtime_cartesian_schedule_target(self, index: int) -> None:
        if self._rt_schedule_native is None:
            raise RuntimeError("realtime schedule is not configured")
        expected = self._rt_schedule_admitted_index + 1
        if type(index) is not int or index != expected or index >= len(self._rt_schedule_native):
            raise ValueError(
                f"realtime schedule admission must be sequential: expected {expected}"
            )
        self._rt_schedule_admitted_index = index

    def wait_realtime_cartesian_schedule_target(
        self, index: int, *, timeout_s: float
    ) -> tuple[int, int, int]:
        deadline_s = time.perf_counter() + max(0.0, float(timeout_s))
        while True:
            fault = self._rt_schedule_fault
            if fault is not None:
                raise RuntimeError(fault)
            if self._rt_schedule_dispatched_index >= index:
                return self._rt_schedule_dispatches[index]
            remaining_s = deadline_s - time.perf_counter()
            if remaining_s <= 0.0:
                raise TimeoutError(
                    f"realtime schedule dispatch {index} was not observed"
                )
            self._rt_schedule_event.wait(min(remaining_s, 0.01))
            self._rt_schedule_event.clear()

    def start_realtime_cartesian_schedule_timing(self, *, timeout_s: float) -> float:
        if self._rt_schedule_dispatched_index != 0:
            raise RuntimeError("initial scheduled hold was not dispatched")
        # The initial target is a settled hold. Establish trajectory time only
        # after that target has been observed by the callback, so startup and
        # acquisition recovery time cannot consume the first trajectory gap.
        self._rt_schedule_origin_s = time.perf_counter()
        self._rt_schedule_timing_armed = True
        self._rt_schedule_event.set()
        deadline_s = time.perf_counter() + max(0.0, float(timeout_s))
        while self._rt_schedule_dispatched_index < 0:
            fault = self._rt_schedule_fault
            if fault is not None:
                raise RuntimeError(fault)
            remaining_s = deadline_s - time.perf_counter()
            if remaining_s <= 0.0:
                raise TimeoutError("realtime callback did not start schedule timing")
            self._rt_schedule_event.wait(min(remaining_s, 0.01))
            self._rt_schedule_event.clear()
        return self._rt_schedule_origin_s

    def realtime_cartesian_schedule_origin_s(self) -> float:
        if self._rt_schedule_origin_s is None:
            raise RuntimeError("realtime schedule has not started")
        return self._rt_schedule_origin_s

    def cancel_realtime_cartesian_schedule(self, reason: str) -> None:
        schedule = self._rt_schedule_native
        if (
            schedule is not None
            and self._rt_schedule_dispatched_index < len(schedule) - 1
            and self._rt_schedule_fault is None
        ):
            self._rt_schedule_fault = "realtime schedule cancelled: " + str(reason)
            self._rt_schedule_event.set()

    def set_realtime_cartesian_target(self, pose: Sequence[float]) -> None:
        """Atomically replace the target held by the 1 ms SDK callback.

        This hot path performs no blocking SDK query.  Motion-error polling is
        intentionally a separate health-monitor responsibility so a delayed
        state or wrench producer cannot directly serialize command scheduling.
        """
        if not self._rt_active or self._rt_controller is None:
            raise RuntimeError("Realtime Cartesian control is not active")
        target = tuple(self._pose_to_realtime_matrix(pose))
        if not all(math.isfinite(value) for value in target):
            raise ValueError("Realtime Cartesian target must contain finite values")
        self._rt_target_native = target

    def realtime_motion_error(self) -> bool:
        """Explicit diagnostic poll; do not call from the realtime hot path."""
        with self._sdk_lock:
            # Realtime teardown clears these fields on another thread.  Check
            # and dereference them under the same lifecycle lock so the state
            # producer cannot observe ``active`` with a cleared controller.
            controller = self._rt_controller
            if not self._rt_active or controller is None:
                return False
            return bool(controller.hasMotionError())

    def _finish_realtime_from_callback(self) -> None:
        """Request SDK-owned loop termination without joining it under the GIL."""

        self._rt_stop_requested.set()
        if not self._rt_finish_issued.wait(timeout=_RT_FINISH_ACK_TIMEOUT_S):
            raise RuntimeError(
                "xCoreSDK realtime callback did not acknowledge setFinished"
            )

        # setFinished is published immediately before the command returns to
        # the SDK.  Keep the callback and hold target alive until callback
        # activity has remained quiescent for a bounded interval.  The bounded
        # sleeps release the GIL, allowing the native callback to finish.
        observed_count = self._rt_callback_count
        quiet_since = time.perf_counter()
        deadline = quiet_since + _RT_FINISH_ACK_TIMEOUT_S
        while time.perf_counter() < deadline:
            time.sleep(_RT_FINISH_POLL_S)
            now = time.perf_counter()
            current_count = self._rt_callback_count
            if current_count != observed_count:
                observed_count = current_count
                quiet_since = now
                continue
            if now - quiet_since >= _RT_FINISH_QUIET_S:
                return
        raise RuntimeError(
            "xCoreSDK realtime callback did not become quiescent after setFinished"
        )

    def _stop_realtime_impl(self, *, raise_on_error: bool) -> None:
        controller = self._rt_controller
        if controller is None:
            self._rt_active = False
            self._rt_callback = None
            self._rt_target_native = None
            self._rt_schedule_native = None
            self._rt_schedule_times_s = None
            self._rt_schedule_lateness_s = None
            self._rt_schedule_event.set()
            self._rt_stop_requested.clear()
            self._rt_finish_issued.clear()
            self._rt_loop_stopped = True
            self._rt_move_stopped = True
            return

        failures: list[str] = []
        with self._sdk_lock:
            if self._rt_active:
                try:
                    self._finish_realtime_from_callback()
                except Exception as exc:
                    failures.append(
                        f"callbackFinish:{type(exc).__name__}:{exc}"
                    )
                    logger.warning(
                        "Unable to confirm callback-driven xCoreSDK realtime stop: %s",
                        exc,
                    )
            if not failures:
                # xCoreSDK requires both paired calls after startLoop(False)
                # and startMove(). setFinished() ends the callback command;
                # it does not replace these controller lifecycle calls.
                for action_name, action, completed in (
                    ("stopLoop", controller.stopLoop, self._rt_loop_stopped),
                    ("stopMove", controller.stopMove, self._rt_move_stopped),
                ):
                    if completed:
                        continue
                    try:
                        action()
                        if action_name == "stopLoop":
                            self._rt_loop_stopped = True
                        else:
                            self._rt_move_stopped = True
                    except Exception as exc:
                        failures.append(
                            f"{action_name}:{type(exc).__name__}:{exc}"
                        )
                        logger.warning(
                            "Unable to complete xCoreSDK realtime %s: %s",
                            action_name,
                            exc,
                        )
        if failures:
            # The callback may still be running when its finish handshake fails.
            # Preserve its finite hold target and keep the state retryable.
            self._rt_active = True
            self.robot_mode = "RT_STOP_FAILED_UNCONFIRMED"
            if raise_on_error:
                raise RuntimeError(
                    "xCoreSDK realtime stop failed: " + ";".join(failures)
                )
            return
        self._rt_active = False
        self._rt_callback = None
        self._rt_target_native = None
        self._rt_schedule_native = None
        self._rt_schedule_times_s = None
        self._rt_schedule_lateness_s = None
        self._rt_schedule_event.set()
        self._rt_stop_requested.clear()
        self._rt_finish_issued.clear()
        self._rt_loop_stopped = True
        self._rt_move_stopped = True

    def _stop_realtime_best_effort(self) -> None:
        self._stop_realtime_impl(raise_on_error=False)

    def stop_realtime(self, switch_to_nrt: bool = True) -> None:
        """Stop the callback and realtime motion, optionally returning to NRT."""
        if self._robot is None:
            return
        self._stop_realtime_impl(raise_on_error=True)
        if switch_to_nrt and self.is_connected:
            self._call(
                "setMotionControlMode",
                self._robot.setMotionControlMode,
                self._sdk.MotionControlMode.NrtCommandMode,
            )
            self._rt_controller = None
            self._refresh_operation_state()

    def disable(self) -> None:
        if not self.is_connected or self._robot is None:
            return
        self._stop_realtime_best_effort()
        self._call("setPowerState", self._robot.setPowerState, False)
        self._refresh_operation_state()

    def set_speed(self, ratio: int) -> None:
        """Set default Cartesian speed from a 1..100 percentage.

        ``setDefaultSpeed`` is one of the SDK's non-SI calls and accepts mm/s.
        """
        self._require_connected()
        if not 1 <= int(ratio) <= 100:
            raise ValueError("Speed ratio must be between 1 and 100")
        speed_m_s = max(0.005, self.max_linear_speed_m_s * int(ratio) / 100.0)
        self._call(
            "setDefaultSpeed", self._robot.setDefaultSpeed, speed_m_s * 1000.0
        )
        self.current_speed_ratio = int(ratio)

    set_speed_ratio = set_speed

    def move_l(self, pose: Sequence[float]) -> str:
        """Append and start a non-realtime Cartesian linear command."""
        self._require_connected()
        if self._rt_controller is not None:
            raise RuntimeError("MoveLCommand is unavailable while realtime mode is selected")
        target = self._sdk.CartesianPosition(self._pose_to_sdk(pose))
        command = self._sdk.MoveLCommand(target)
        command_id = self._sdk.PyString()
        self._call("moveAppend", self._robot.moveAppend, [command], command_id)
        self._call("moveStart", self._robot.moveStart)
        # The RT stream has no operation-state field.  Do not keep reporting a
        # stale IDLE value while an NRT command is known to be pending.
        self.robot_mode = "NRT_COMMAND_PENDING"
        return str(command_id.content())

    def move_j(self, joints_rad: Sequence[float]) -> str:
        self._require_connected()
        if self._rt_controller is not None:
            raise RuntimeError(
                "MoveAbsJCommand is unavailable while realtime mode is selected"
            )
        if len(joints_rad) < 6:
            raise ValueError("Joint target must contain 6 values")
        target = [float(value) for value in joints_rad[:6]]
        command = self._sdk.MoveAbsJCommand(target)
        command_id = self._sdk.PyString()
        self._call("moveAppend", self._robot.moveAppend, [command], command_id)
        self._call("moveStart", self._robot.moveStart)
        self.robot_mode = "NRT_COMMAND_PENDING"
        return str(command_id.content())

    def stop(self) -> None:
        if not self.is_connected or self._robot is None:
            return
        if self._rt_controller is not None:
            was_active = self._rt_active
            self._stop_realtime_best_effort()
            if not was_active:
                self._call("setPowerState", self._robot.setPowerState, False)
            self._refresh_operation_state()
            return
        self._call("stop", self._robot.stop)
        self._refresh_operation_state()

    stop_move = stop

    def wait_idle(self, timeout: float = 30.0) -> bool:
        self._require_connected()
        started_at = time.monotonic()
        deadline = started_at + timeout
        idle_since = None
        while time.monotonic() < deadline:
            state = self._refresh_operation_state()
            if state == self._sdk.OperationState.idle:
                if idle_since is None:
                    idle_since = time.monotonic()
                elif (
                    time.monotonic() - idle_since >= 0.2
                    and time.monotonic() - started_at >= 0.5
                ):
                    return True
            else:
                idle_since = None
            time.sleep(0.05)
        raise TimeoutError(f"Robot did not become idle within {timeout:.1f}s")

    def _refresh_operation_state(self):
        if not self.is_connected or self._robot is None:
            self.robot_mode = "DISCONNECTED"
            return None
        state = self._call("operationState", self._robot.operationState)
        self.robot_mode = state.name.upper()
        return state

    def get_robot_mode(self) -> str:
        self._refresh_operation_state()
        return self.robot_mode

    def get_cartesian_pose(self) -> list[float]:
        with self._state_lock:
            if self.cartesian_pose is None:
                raise RuntimeError("No xCoreSDK realtime pose frame is available")
            return list(self.cartesian_pose)

    def get_joint_angles(self) -> list[float]:
        with self._state_lock:
            if self.joint_angles is None:
                raise RuntimeError("No xCoreSDK realtime joint frame is available")
            return list(self.joint_angles)

    def get_actual_joint_speeds(self) -> list[float]:
        """Compatibility accessor for host-difference joint velocity estimates."""
        with self._state_lock:
            if self.actual_joint_speeds is None:
                raise RuntimeError("Joint velocity needs two realtime state frames")
            return list(self.actual_joint_speeds)

    def begin_state_capture(self) -> bool:
        """Retain accepted host frames until an explicit capture ends.

        Call after connecting and starting the state stream. The current
        complete frame seeds the queue; latest-only clients never enable it.
        """
        with self._state_lock:
            if self._state_capture_buffer is not None:
                raise RuntimeError("state frame capture is already active")
            capture = StateFrameBuffer()
            if (
                self._last_state_time is not None
                and self.cartesian_pose is not None
                and self.joint_angles is not None
            ):
                capture.publish(self._state_frame_locked())
            self._state_capture_buffer = capture
        return True

    def drain_state_frames(self) -> tuple[KinematicStateFrame, ...]:
        """Consume retained frames once, without changing the latest state."""
        with self._state_lock:
            if self._state_capture_buffer is None:
                raise RuntimeError("state frame capture is not active")
            return self._state_capture_buffer.drain()

    def end_state_capture(self) -> None:
        """Disable retention after the capture owner drains its final frames."""
        with self._state_lock:
            self._state_capture_buffer = None

    def get_state_frame(self) -> KinematicStateFrame:
        """Return an immutable latest realtime frame without consuming capture."""
        with self._state_lock:
            return self._state_frame_locked()

    def _state_frame_locked(self) -> KinematicStateFrame:
        """Build a complete snapshot; caller must hold ``_state_lock``."""
        pose = list(self.cartesian_pose) if self.cartesian_pose is not None else None
        tcp_speed = list(self.tcp_speed) if self.tcp_speed is not None else None
        joints = list(self.joint_angles) if self.joint_angles is not None else None
        joint_speed = (
            list(self.actual_joint_speeds)
            if self.actual_joint_speeds is not None
            else None
        )
        error = self._state_error
        state_time = self._last_state_time
        sequence_id = self._state_sequence_id
        wall_time_iso = self._state_wall_time_iso
        keypads = self._state_keypads

        valid = (
            self.is_connected
            and error is None
            and pose is not None
            and finite_vector(pose, 6)
            and joints is not None
            and finite_vector(joints, 6)
            and state_time is not None
        )
        reason = "" if valid else (error or "robot_state_not_ready")
        velocity_available = finite_vector(tcp_speed, 6) and finite_vector(joint_speed, 6)
        return KinematicStateFrame(
            sequence_id=sequence_id,
            host_monotonic_time_s=state_time,
            wall_time_iso=wall_time_iso,
            robot_device_time_s=None,  # v0.7.0 RT fields expose no device time.
            valid=valid,
            invalid_reason=reason,
            tcp_position_m=as_vec3(pose[:3]) if pose is not None else None,
            tcp_orientation_rad=as_vec3(pose[3:6]) if pose is not None else None,
            tcp_linear_velocity_mps=as_vec3(tcp_speed[:3]) if velocity_available else None,
            # This is an Euler-angle rate, not a guaranteed physical angular
            # velocity vector.  Keep it separate and label its provenance.
            tcp_angular_velocity_radps=as_vec3(tcp_speed[3:6]) if velocity_available else None,
            velocity_source=(
                "numerical_difference_realtime_frame_rpy"
                if velocity_available
                else "unavailable_first_realtime_frame"
            ),
            joint_position_rad=as_float_tuple(joints, 6),
            joint_velocity_radps=as_float_tuple(joint_speed, 6),
            pose_time_s=state_time,
            joint_time_s=state_time,
            velocity_time_s=state_time if velocity_available else None,
            operation_state=self.robot_mode,
            collision_state=(self._safety_events.snapshot().collision_state
                             if self._safety_events is not None else self._collision_state),
            controller_error=error,
            keypad_state=keypads,
        )

    def get_state(self) -> dict[str, Any]:
        """Compatibility dictionary; new code should consume ``get_state_frame``."""
        frame = self.get_state_frame()
        return {
            "cartesian_pose": list(frame.tcp_position_m or ())
            + list(frame.tcp_orientation_rad or ()),
            "tcp_speed": list(frame.tcp_linear_velocity_mps or ())
            + list(frame.tcp_angular_velocity_radps or ()),
            "joint_angles": list(frame.joint_position_rad or ()),
            "joint_speeds": list(frame.joint_velocity_radps or ()),
            "robot_mode": frame.operation_state,
            "state_time_s": frame.host_monotonic_time_s,
            "valid": frame.valid,
            "invalid_reason": frame.invalid_reason,
        }

    def get_robot_metadata(self) -> dict[str, Any]:
        """Return only values actually supplied by xCoreSDK/the adapter."""
        info = self._robot_info
        try:
            tool_payload = self.get_tool_payload_metadata()
        except Exception as exc:
            tool_payload = {
                "read_error": f"tool_payload_query_error:{type(exc).__name__}:{exc}"
            }
        return {
            "robot_ip": self.ip_address,
            "local_ip": self.local_ip or None,
            "robot_class": self.robot_class,
            "robot_model": getattr(info, "type", None) if info is not None else None,
            "robot_serial_number": getattr(info, "id", None) if info is not None else None,
            "controller_version": getattr(info, "version", None) if info is not None else None,
            "xcore_sdk_version": self._sdk_version,
            "state_interval_ms": self.state_interval_ms,
            "collision_source": self.collision_source,
            "safety_event_status": self.get_safety_event_status(),
            "joint_soft_limits_rad": self._joint_soft_limits_rad,
            "joint_soft_limit_read_error": self._joint_soft_limit_error,
            "sdk_tool_payload": tool_payload,
        }

    def get_tool_payload_metadata(self) -> dict[str, Any]:
        """Read the SDK toolset/load configuration without changing it.

        ``Toolset`` is documented as the SDK motion-control tool/workobject
        configuration, not proof of a separate HMI/RL project's active setup.
        The returned provenance therefore records available names and load data
        while explicitly leaving the active HMI tool/workobject unverified.
        """
        self._require_connected()
        toolset = self._call("toolset", self._robot.toolset)
        load = toolset.load
        result: dict[str, Any] = {
            "toolset_load_mass_kg": float(load.mass),
            "toolset_load_cog_m": [float(value) for value in load.cog],
            "toolset_load_inertia_kg_m2": [float(value) for value in load.inertia],
            "toolset_end_translation_m": [float(value) for value in toolset.end.trans],
            "toolset_end_rpy_rad": [float(value) for value in toolset.end.rpy],
            "toolset_ref_translation_m": [float(value) for value in toolset.ref.trans],
            "toolset_ref_rpy_rad": [float(value) for value in toolset.ref.rpy],
            "active_hmi_tool_workobject_verified": False,
        }
        tools = self._call("toolsInfo", self._robot.toolsInfo)
        wobjs = self._call("wobjsInfo", self._robot.wobjsInfo)
        result["sdk_available_tool_names"] = [str(item.name) for item in tools]
        result["sdk_available_workobject_names"] = [str(item.name) for item in wobjs]
        return result

    def get_robot_setup_metadata(self, *, tool_name: str = "g_tool_2") -> dict[str, Any]:
        """Read stored geometry and current SDK state; never authorize motion.

        Queries have separate host timing, not a common device timestamp. A
        named tool definition and the SDK toolset do not identify the active
        HMI/RL tool. This method neither connects nor changes any setting.
        """
        self._require_connected()
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a nonempty operator-selected name")

        def vector(value, size):
            values = list(value)
            if len(values) != size or any(
                isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) for v in values
            ):
                raise ValueError(f"expected {size} finite numeric values")
            return [float(v) for v in values]

        def matrix(value):
            values = vector(value, 16)
            rows = [values[i:i + 3] for i in (0, 4, 8)]
            determinant = (
                rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
                - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
                + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0])
            )
            if (any(abs(a - b) > 1e-6 for a, b in zip(values[12:], (0., 0., 0., 1.)))
                or any(abs(sum(a * b for a, b in zip(rows[i], rows[j])) - (i == j)) > 1e-5
                       for i in range(3) for j in range(3))
                or abs(determinant - 1.) > 1e-5):
                raise ValueError("invalid row-major rigid homogeneous transform")
            return values

        def components(readers):
            result, errors = {}, {}
            for name, reader in readers.items():
                try:
                    result[name] = reader()
                except Exception as exc:
                    result[name] = None
                    errors[name] = f"{type(exc).__name__}:{exc}"
            result.update(valid=not errors, errors=errors)
            return result

        def frame(value):
            result = components({
                "translation_m": lambda: vector(value.trans, 3),
                "rpy_rad": lambda: vector(value.rpy, 3),
                "matrix_row_major": lambda: matrix(value.pos),
            })
            if result["translation_m"] is not None and result["matrix_row_major"] is not None:
                if any(abs(a - b) > 1e-6 for a, b in zip(
                    result["translation_m"], result["matrix_row_major"][3:12:4]
                )):
                    result["valid"] = False
                    result["errors"]["matrix_translation"] = "matrix and translation fields disagree"
            return result

        def load(value):
            result = components({
                "mass_kg": lambda: vector([value.mass], 1)[0],
                "cog_m": lambda: vector(value.cog, 3),
                "inertia_kg_m2": lambda: vector(value.inertia, 3),
            })
            if result["mass_kg"] is not None and result["mass_kg"] < 0:
                result["errors"]["mass_kg"] = "negative stored mass"
            if result["inertia_kg_m2"] is not None and any(v < 0 for v in result["inertia_kg_m2"]):
                result["errors"]["inertia_kg_m2"] = "negative stored inertia"
            result["valid"] = not result["errors"]
            return result

        def definition(value):
            result = components({
                "name": lambda: str(value.name), "alias": lambda: str(value.alias),
                "robot_held": lambda: value.robotHeld,
                "frame": lambda: frame(value.pos), "load": lambda: load(value.load),
            })
            result["valid"] = (result["valid"] and type(result["robot_held"]) is bool
                               and result["frame"]["valid"] and result["load"]["valid"])
            return result

        report: dict[str, Any] = {
            "schema_version": 1, "success": False,
            "requested_tool_name": tool_name, "requested_tool_found": False,
            "tool_name_source": "operator_selection", "queries": {}, "cached_state": None,
            "ready_for_execution": False, "hmi_active_tool_confirmed": False,
            "synchronized_capture": False, "device_timestamp_available": False,
            "units": {"translation": "m", "orientation": "rad", "joints": "rad",
                      "mass": "kg", "inertia": "kg_m2", "matrix": "row_major_4x4"},
            "timestamp_source": "separate_host_query_times_and_cached_host_receive_time",
        }

        def query(name, reader):
            entry = {"ok": False, "value": None, "error": None,
                     "host_query_start_s": time.perf_counter_ns() / 1e9}
            try:
                entry["value"] = reader()
                entry["ok"] = entry["value"].get("valid", True)
                if not entry["ok"]:
                    entry["error"] = {"type": "InvalidSetupMetadata",
                                      "message": "invalid fields retained in query value"}
            except Exception as exc:
                entry["error"] = {"type": type(exc).__name__, "message": str(exc)}
            entry["host_query_end_s"] = time.perf_counter_ns() / 1e9
            report["queries"][name] = entry
            return entry["value"]

        def tools():
            values = list(self._call("toolsInfo", self._robot.toolsInfo))
            names = [str(v.name) for v in values]
            matches = [v for v in values if str(v.name) == tool_name]
            report["requested_tool_found"] = bool(matches)
            selected = definition(matches[0]) if matches else None
            return {"available_names": names, "requested_tool": selected,
                    "valid": len(matches) <= 1 and (selected is None or selected["valid"])}

        def workobjects():
            values = list(self._call("wobjsInfo", self._robot.wobjsInfo))
            definitions = [definition(v) for v in values]
            return {"available_names": [str(v.name) for v in values], "definitions": definitions,
                    "valid": all(v["valid"] for v in definitions)}

        def toolset():
            value = self._call("toolset", self._robot.toolset)
            result = components({"end_in_flange": lambda: frame(value.end),
                                 "ref_in_world": lambda: frame(value.ref),
                                 "load": lambda: load(value.load)})
            result["valid"] = result["valid"] and all(
                result[name]["valid"] for name in ("end_in_flange", "ref_in_world", "load")
            )
            return result

        def cached_state():
            # Copy one host cache state under its lock; other SDK queries above
            # and below are still separate observations, not synchronized data.
            with self._state_lock:
                pose = list(self.cartesian_pose) if self.cartesian_pose is not None else None
                transform = list(self.cartesian_matrix) if self.cartesian_matrix is not None else None
                joints = list(self.joint_angles) if self.joint_angles is not None else None
                received, sequence = self._last_state_time, self._state_sequence_id
                error, wall_time = self._state_error, self._state_wall_time_iso
                running = self._state_running and self._state_streaming
            result = components({"tcp_pose_base_m_rad": lambda: vector(pose, 6),
                                 "tcp_matrix_base_row_major": lambda: matrix(transform),
                                 "joint_position_rad": lambda: vector(joints, 6),
                                 "host_receive_time_s": lambda: vector([received], 1)[0]})
            now = time.perf_counter_ns() / 1e9
            age = now - received if result["host_receive_time_s"] is not None else None
            result.update(sequence_id=sequence, wall_time_iso=wall_time, state_error=error,
                          state_stream_running=running, state_age_s=age,
                          device_time_s=None, freshness_threshold_applied=False)
            if error or not running or age is None or age < 0:
                result["errors"]["state"] = error or "state cache unavailable or not streaming"
            if type(sequence) is not int or sequence < 1:
                result["sequence_id"] = None
                result["errors"]["sequence_id"] = "missing valid received-state sequence"
            if result["tcp_pose_base_m_rad"] is not None and result["tcp_matrix_base_row_major"] is not None:
                if any(abs(a - b) > 1e-6 for a, b in zip(
                    result["tcp_pose_base_m_rad"][:3], result["tcp_matrix_base_row_major"][3:12:4]
                )):
                    result["errors"]["matrix_translation"] = "cached matrix and pose translation disagree"
            result["valid"] = not result["errors"]
            return result

        query("tools_info", tools)
        query("workobjects_info", workobjects)
        query("sdk_toolset", toolset)
        query("base_in_world", lambda: {"pose_m_rad": vector(
            self._call("baseFrame", self._robot.baseFrame), 6)})
        query("flange_in_base", lambda: frame(self._call(
            "cartPosture", self._robot.cartPosture, self._sdk.CoordinateType.flangeInBase)))
        report["cached_state"] = query("cached_state", cached_state)
        report["success"] = report["requested_tool_found"] and all(
            entry["ok"] for entry in report["queries"].values()
        )
        return report

    def _read_joint_soft_limits_rad(self) -> tuple[tuple[float, float], ...]:
        """Read configured controller soft limits through the normal SDK API."""
        self._require_connected()
        limits_native = self._sdk.PyTypeVectorArrayDouble2()
        self._call("getSoftLimit", self._robot.getSoftLimit, limits_native)
        content = list(limits_native.content())
        if len(content) < 6:
            raise RuntimeError("xCoreSDK returned fewer than six joint soft limits")
        limits: list[tuple[float, float]] = []
        for index, pair in enumerate(content[:6], start=1):
            if len(pair) != 2:
                raise RuntimeError(f"xCoreSDK soft limit q{index} is not [lower, upper]")
            lower, upper = float(pair[0]), float(pair[1])
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise RuntimeError(f"xCoreSDK soft limit q{index} is invalid")
            limits.append((lower, upper))
        return tuple(limits)

    def get_joint_soft_limits_rad(
        self, *, refresh: bool = False
    ) -> tuple[tuple[float, float], ...] | None:
        """Return cached controller soft limits in radians, optionally refreshing."""
        if refresh:
            try:
                self._joint_soft_limits_rad = self._read_joint_soft_limits_rad()
                self._joint_soft_limit_error = None
            except Exception as exc:
                self._joint_soft_limits_rad = None
                self._joint_soft_limit_error = (
                    f"joint_soft_limit_query_error:{type(exc).__name__}:{exc}"
                )
        return self._joint_soft_limits_rad

    def get_base_frame_pose_in_world(self) -> list[float]:
        """Read ``^world T_base`` from xCoreSDK's normal query interface."""
        self._require_connected()
        pose = self._call("baseFrame", self._robot.baseFrame)
        values = self._pose_from_sdk(pose)
        return values

    def get_world_to_base_rotation(self) -> tuple[tuple[float, float, float], ...]:
        """Build ``R_base_from_world`` from SDK ``baseFrame`` orientation.

        The SDK documents baseFrame as the base frame relative to world and its
        Frame RPY as XYZ Euler.  This is an expression rotation only; callers
        must not infer an unverified wrench reference-point translation from it.
        """
        base_pose_in_world = self.get_base_frame_pose_in_world()
        world_from_base = rpy_euler_xyz_rotation_matrix(base_pose_in_world[3:6])
        return transpose_rotation(world_from_base)

    def _invalidate_safety_events(self, reason: str) -> None:
        self._collision_state = None
        if self._safety_events is not None:
            self._safety_events.invalidate(reason)

    def _stop_safety_events(self) -> None:
        """Cancel a native event callback before disconnecting or clearing it."""
        if self._safety_event_callback is None or self._robot is None:
            return
        self._call(
            "setNoneEventWatcher(safety)",
            self._robot.setNoneEventWatcher,
            self._sdk.Event.safety,
        )
        self._safety_event_callback = None

    def start_safety_events(self) -> None:
        """Explicitly subscribe using the vendor signature; never infer clearance.

        The callback has its own cache lock and performs no SDK calls or I/O.
        Re-subscription may recover a transport fault, but cannot clear a
        collision latch or resume an executor that already stopped.
        """
        if self._safety_events is None:
            raise ValueError("collision_source=events is required")
        with self._sdk_lock:
            self._require_connected()
            if self._disconnect_requested:
                raise RuntimeError("cannot subscribe safety events while disconnect is pending")
            if self._rt_active:
                raise RuntimeError("cannot re-subscribe safety events during realtime motion")
            monitor = self._safety_events
            generation = monitor.begin()

            def callback(payload):
                try:
                    monitor.receive(generation, payload)
                except Exception:
                    # Do not let Python exceptions escape a vendor callback.
                    monitor.invalidate("safety_event_callback_error")

            self._safety_event_callback = callback
            try:
                self._call("setEventWatcher(safety)", self._robot.setEventWatcher,
                           self._sdk.Event.safety, callback)
                if self._disconnect_requested:
                    raise RuntimeError("disconnect requested during safety event registration")
                monitor.registered(generation)
                # The SDK documents queryEventInfo as returning the same data
                # as the watcher.  Query only after registration: controllers
                # may reject an unmonitored event, and a watcher is not
                # guaranteed to publish an initial edge by itself.  Failure is
                # diagnostic only; it must never be converted to clear/False,
                # and a later real callback remains able to establish state.
                try:
                    info = self._call(
                        "queryEventInfo(safety)",
                        self._robot.queryEventInfo,
                        self._sdk.Event.safety,
                    )
                    monitor.seed_from_query(generation, info)
                except Exception as exc:
                    monitor.note_initial_query_error(
                        generation,
                        f"{type(exc).__name__}:{exc}",
                    )
            except Exception:
                monitor.invalidate("safety_event_registration_failed")
                raise

    def start_controller_safety_events(self) -> None:
        """Latch controller safety events without requiring an initial value.

        ``collision_source=controller`` deliberately delegates collision
        clearance and stopping to the controller.  The host therefore does
        not turn a missing initial event into invented clearance, but a
        reported collision (or malformed safety event) is still latched as a
        motion fault so the software executor also enters its stop path.
        """
        if self.collision_source != "controller":
            raise ValueError("collision_source=controller is required")
        with self._sdk_lock:
            self._require_connected()
            if self._disconnect_requested:
                raise RuntimeError(
                    "cannot subscribe controller safety events while disconnect is pending"
                )

            def callback(payload):
                try:
                    if not isinstance(payload, dict) or type(payload.get("collided")) is not bool:
                        self._controller_motion_fault = True
                    elif payload["collided"]:
                        self._controller_motion_fault = True
                except Exception:
                    # Never let a Python exception cross the vendor callback.
                    self._controller_motion_fault = True

            self._safety_event_callback = callback
            try:
                self._call(
                    "setEventWatcher(safety)",
                    self._robot.setEventWatcher,
                    self._sdk.Event.safety,
                    callback,
                )
            except Exception:
                self._safety_event_callback = None
                raise

    def get_safety_event_status(self) -> dict[str, Any] | None:
        """Nonblocking local observation; does not poll or re-register the SDK."""
        if self._safety_events is None:
            return None
        if not self.is_connected:
            self._invalidate_safety_events("safety_event_disconnected")
        return self._safety_events.snapshot().to_dict()

    def get_collision_state(self) -> bool | None:
        """Read the configured query or callback source without guessing clearance.

        Collision is not contained in the realtime state frame and has no
        synchronized timestamp in v0.7.0.  ``None`` means unavailable rather
        than a safe/false collision state.
        """
        if self.collision_source == "controller":
            self._collision_error = "delegated_to_controller_no_host_feedback"
            return None
        if self._safety_events is not None:
            status = self.get_safety_event_status()
            self._collision_error = status["invalid_reason"] or None
            return status["collision_state"] if status["valid"] else None
        self._require_connected()
        try:
            event = self._sdk.Event.safety
            info = self._call("queryEventInfo(safety)", self._robot.queryEventInfo, event)
        except Exception as exc:
            self._collision_error = f"collision_query_error:{type(exc).__name__}:{exc}"
            self._collision_state = None
            return None

        collided: bool | None = None
        if isinstance(info, dict):
            for key, value in info.items():
                if str(key).lower().endswith("collided") or str(key).lower() == "collided":
                    if type(value) is bool:
                        collided = value
                    else:
                        self._collision_error = (
                            "collision_query_invalid_boolean_type:"
                            f"{type(value).__name__}"
                        )
                        self._collision_state = None
                        return None
                    break
        self._collision_state = collided
        self._collision_error = (
            None if collided is not None else "collision_query_missing_collided_field"
        )
        return collided

    def get_end_wrench(self, reference_frame: str = "world") -> dict[str, Any]:
        """Query ``forceControl().getEndTorque`` once and retain its provenance.

        The SDK documents the returned joint arrays as measured joint torque and
        model-derived external joint torque (both N·m), and the Cartesian arrays
        as force (N) / torque (N·m) in the requested ``world``, ``flange``, or
        ``tool`` expression frame.  It does *not* document compensation state,
        device time, or synchronization with the realtime pose packet; callers
        must keep the returned host query time and validate those properties on
        the physical robot.
        """
        self._require_connected()
        if self._force_control is None:
            raise RuntimeError("xCoreSDK force-control interface is unavailable")

        frames = {
            "world": self._sdk.FrameType.world,
            "flange": self._sdk.FrameType.flange,
            "tool": self._sdk.FrameType.tool,
        }
        try:
            frame = frames[reference_frame.lower()]
        except KeyError as exc:
            raise ValueError("reference_frame must be world, flange, or tool") from exc

        joint_measured = self._sdk.PyTypeVectorDouble()
        joint_external = self._sdk.PyTypeVectorDouble()
        cart_torque = self._sdk.PyTypeVectorDouble()
        cart_force = self._sdk.PyTypeVectorDouble()
        query_started_s = time.perf_counter_ns() / 1_000_000_000.0
        ec: dict[str, Any] = {}
        with self._wrench_sdk_lock:
            self._force_control.getEndTorque(
                frame,
                joint_measured,
                joint_external,
                cart_torque,
                cart_force,
                ec,
            )
        query_finished_s = time.perf_counter_ns() / 1_000_000_000.0
        self._check_ec("getEndTorque", ec)

        force = [float(value) for value in cart_force.content()]
        torque = [float(value) for value in cart_torque.content()]
        measured = [float(value) for value in joint_measured.content()]
        external = [float(value) for value in joint_external.content()]
        if (
            len(force) < 3
            or len(torque) < 3
            or len(measured) < 6
            or len(external) < 6
            or not all(math.isfinite(value) for value in [*force[:3], *torque[:3], *measured[:6], *external[:6]])
        ):
            raise RuntimeError("xCoreSDK returned an incomplete Cartesian wrench")
        midpoint_s = (query_started_s + query_finished_s) / 2.0
        return {
            "joint_measured_torque_nm": measured[:6],
            "joint_external_torque_nm": external[:6],
            "cartesian_force_raw_n": force[:3],
            "cartesian_torque_raw_nm": torque[:3],
            "raw_force_frame": reference_frame.lower(),
            "force_query_started_s": query_started_s,
            "force_query_finished_s": query_finished_s,
            "host_monotonic_time_s": midpoint_s,
            "wall_time_iso": utc_now_iso(),
            # Compatibility keys.  New collection code consumes the explicit
            # unit/provenance names above.
            "force": force[:3],
            "torque": torque[:3],
            "joint_torque_measured": measured[:6],
            "joint_torque_external": external[:6],
            "reference_frame": reference_frame.lower(),
            "ts": midpoint_s,
        }

    def calibrate_force_sensors(self) -> None:
        """Start calibration of all joint torque sensors.

        The controller toolset/load must already be configured correctly and
        the robot must be unloaded. Normal session startup should use software
        biasing instead of calling this method.
        """
        self._require_connected()
        self._call("calibrateForceSensor", self._robot.calibrateForceSensor, True, 0)

    def start_drag(self) -> None:
        """Enter free Cartesian drag mode, preserving the previous power/mode."""
        self._require_connected()
        power = self._call("powerState", self._robot.powerState)
        mode = self._call("operateMode", self._robot.operateMode)
        self._pre_drag_powered = power == self._sdk.PowerState.on
        self._pre_drag_automatic = mode == self._sdk.OperateMode.automatic

        if self._pre_drag_powered:
            self._call("setPowerState", self._robot.setPowerState, False)
        self._call(
            "setOperateMode", self._robot.setOperateMode, self._sdk.OperateMode.manual
        )
        self.reset()
        ec: dict[str, Any] = {}
        with self._sdk_lock:
            self._robot.enableDrag(1, 2, ec, True)
        self._check_ec("enableDrag", ec)
        self.robot_mode = "DRAG"

    def stop_drag(self) -> None:
        self._require_connected()
        self._call("disableDrag", self._robot.disableDrag)
        if self._pre_drag_automatic:
            self._call(
                "setOperateMode",
                self._robot.setOperateMode,
                self._sdk.OperateMode.automatic,
            )
        if self._pre_drag_powered:
            self._call(
                "setMotionControlMode",
                self._robot.setMotionControlMode,
                self._sdk.MotionControlMode.NrtCommandMode,
            )
            self._call("setPowerState", self._robot.setPowerState, True)
            self.reset()
        self._refresh_operation_state()
