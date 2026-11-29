"""Light, bounded 6D geometry smoothing of a verified drag recording.

Uses a common spatial progress parameter, never the operator's timing. Outputs
remain offline geometry: no device imports, time law, targets or replay gate.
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
from scipy.interpolate import CubicSpline, PPoly
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from scripts.extract_drag_path import _collect_segments, _spatial_points
from scripts.preview_recorded_trajectory import _sha, _verify_inputs


FIELDS = ("point_index", "path_u", "tcp_x", "tcp_y", "tcp_z",
          "tcp_rx", "tcp_ry", "tcp_rz", "quat_x", "quat_y", "quat_z", "quat_w",
          "s_position_m", "s_rotation_rad")


def _positive(value, name, *, zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value < 0 if zero else value <= 0)):
        raise ValueError(name + " must be finite and " + ("nonnegative" if zero else "positive"))
    return float(value)


def _regularize(u, values, anchors, strength):
    """Second-derivative fairness with exact six-dimensional landmark nodes."""
    if len(u) < 3 or strength == 0:
        return values.copy()
    left, right = np.diff(u)[:-1], np.diff(u)[1:]
    coefficients = np.stack((2 / (left * (left + right)), -2 / (left * right),
                             2 / (right * (left + right))), axis=1) * np.median(np.diff(u)) ** 2
    columns = np.stack([np.arange(len(u) - 2) + k for k in range(3)], axis=1)
    difference = coo_matrix((coefficients.ravel(),
                             (np.repeat(np.arange(len(u) - 2), 3), columns.ravel())),
                            shape=(len(u) - 2, len(u))).tocsr()
    system = (eye(len(u), format="csr") + strength * difference.T @ difference).tocsr()
    free = np.setdiff1d(np.arange(len(u)), anchors)
    result = values.copy()
    if len(free):
        result[free] = spsolve(system[free][:, free],
                               values[free] - system[free][:, anchors] @ values[anchors])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite smoothing solution")
    return result


def _position_error(spline, u, original):
    """Max norm difference from the source polyline, solving each degree-5 derivative."""
    maximum, at = 0., 0.
    for index, width in enumerate(np.diff(u)):
        # Scale local coordinates to [0, 1] to avoid conditioning on tiny du.
        coefficient = spline.c[:, index].copy()
        coefficient *= np.array([width ** 3, width ** 2, width, 1.])[:, None]
        coefficient[-1] -= original[index]
        coefficient[-2] -= original[index + 1] - original[index]
        coefficient = coefficient[::-1]
        squared = np.zeros(7)
        for axis in range(3):
            product = np.polynomial.polynomial.polymul(coefficient[:, axis], coefficient[:, axis])
            squared[:len(product)] += product
        derivative = np.polynomial.polynomial.polytrim(
            np.polynomial.polynomial.polyder(squared), tol=1e-28)
        roots = np.polynomial.polynomial.polyroots(derivative) if np.any(derivative) else []
        candidates = [0., 1.] + [float(z.real) for z in roots if abs(z.imag) < 1e-8 and 0 < z.real < 1]
        for local in candidates:
            deviation = np.linalg.norm(np.polynomial.polynomial.polyval(local, coefficient))
            if deviation > maximum:
                maximum, at = float(deviation), float(u[index] + width * local)
    return maximum, at


def _bounds(spline, u):
    lower, upper = [], []
    for axis in range(3):
        component = PPoly(spline.c[:, :, axis], u, extrapolate=False)
        roots = component.derivative().roots(extrapolate=False)
        roots = roots[np.isfinite(roots) & (roots >= 0) & (roots <= 1)]
        values = component(np.r_[u, roots])
        lower.append(float(values.min())); upper.append(float(values.max()))
    return np.asarray(lower), np.asarray(upper)


def _closure(xyz, rotations):
    return {"position_m": float(np.linalg.norm(xyz[-1] - xyz[0])),
            "orientation_deg": float(np.degrees((rotations[0].inv() * rotations[-1]).magnitude()))}


def _plots(output, source, processed, summary):
    u, xyz, rotation = source
    grid, polished, polished_rotation, positional_error, angular_error = processed
    title = "6D GEOMETRY REVIEW | NO TIME ASSIGNED | NOT APPROVED FOR REPLAY"
    paths = []

    def save(fig, name):
        path = output / name
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)

    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    axis = fig.add_subplot(121, projection="3d")
    axis.plot(*xyz.T, color="#a6a6a6", lw=1, label="Recorded")
    axis.plot(*polished.T, color="#007d96", lw=1.5, label="Lightly smoothed")
    axis.scatter(*xyz[0], color="#318a49", s=35, label="Start preserved")
    axis.scatter(*xyz[-1], color="#c24a36", s=35, marker="x", label="End preserved")
    lower = np.minimum(xyz.min(0), polished.min(0)); upper = np.maximum(xyz.max(0), polished.max(0))
    center, half = (lower + upper) / 2, max(float((upper - lower).max()) * .55, .005)
    axis.set(xlim=(center[0]-half, center[0]+half), ylim=(center[1]-half, center[1]+half),
             zlim=(center[2]-half, center[2]+half), xlabel="Base X (m)", ylabel="Base Y (m)", zlabel="Base Z (m)")
    axis.set_box_aspect((1, 1, 1)); axis.legend(fontsize=8)
    projection = fig.add_subplot(122)
    projection.plot(xyz[:, 1], xyz[:, 2], color="#a6a6a6", lw=1, label="Recorded")
    projection.plot(polished[:, 1], polished[:, 2], color="#007d96", lw=1.5, label="Lightly smoothed")
    projection.scatter(xyz[[0, -1], 1], xyz[[0, -1], 2], c=["#318a49", "#c24a36"])
    projection.set(xlabel="Base Y (m)", ylabel="Base Z (m)", title="Projection only; X motion is retained")
    projection.set_aspect("equal", adjustable="box"); projection.grid(alpha=.25); projection.legend(fontsize=8)
    fig.suptitle(title + "\nActual endpoint mismatch retained", fontsize=11)
    save(fig, "shape_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    raw_change = np.degrees((rotation[0].inv() * rotation).magnitude())
    new_change = np.degrees((rotation[0].inv() * polished_rotation).magnitude())
    axes[0].plot(u, raw_change, color="#a6a6a6", label="Recorded")
    axes[0].plot(grid, new_change, color="#007d96", label="Lightly smoothed")
    axes[0].set_ylabel("Rotation from start (deg)"); axes[0].legend()
    raw_total = np.r_[0., np.cumsum((rotation[:-1].inv() * rotation[1:]).magnitude())]
    new_total = np.r_[0., np.cumsum((polished_rotation[:-1].inv() * polished_rotation[1:]).magnitude())]
    axes[1].plot(u, raw_total, color="#a6a6a6")
    axes[1].plot(grid, new_total, color="#007d96")
    axes[1].set(ylabel="Cumulative rotation (rad)", xlabel="Geometric progress u (not time)")
    for axis in axes:
        axis.grid(alpha=.25)
    fig.suptitle(title, fontsize=11)
    save(fig, "orientation_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    axes[0].plot(grid, positional_error * 1000, color="#007d96")
    axes[0].axhline(summary["budgets"]["max_position_change_m"] * 1000, color="#b54b35", ls="--")
    axes[0].set_ylabel("Same-u position edit (mm)")
    axes[1].plot(grid, np.degrees(angular_error), color="#007d96")
    axes[1].axhline(summary["budgets"]["max_orientation_change_deg"], color="#b54b35", ls="--")
    axes[1].set(ylabel="Same-u orientation edit (deg)", xlabel="Geometric progress u (not time)")
    for axis in axes:
        axis.grid(alpha=.25)
    fig.suptitle("Edits relative to recorded pose order; no branch swapping", fontsize=11)
    save(fig, "editing_deviation.png")
    return paths


def polish_path(session, output_dir, *, strength=10., max_position_change_m=.002,
                max_orientation_change_deg=.5, max_envelope_expansion_m=.0001,
                output_samples=4001, validation_samples=20001):
    strength = _positive(strength, "strength", zero=True)
    for name, value in (("max_position_change_m", max_position_change_m),
                        ("max_orientation_change_deg", max_orientation_change_deg),
                        ("max_envelope_expansion_m", max_envelope_expansion_m)):
        _positive(value, name)
    if (type(output_samples) is not int or type(validation_samples) is not int
            or not 2 <= output_samples <= validation_samples <= 100001):
        raise ValueError("2 <= output_samples <= validation_samples <= 100001 required")
    session = Path(session).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, status="FAILED", ok=False, geometry_reviewable=False,
                  ready_for_replay=False, timing_assigned=False, recorded_timing_used_for_motion=False,
                  hardware_accessed=False, source_modified=False, source_session=str(session),
                  created_utc=datetime.now(timezone.utc).isoformat(), generator_sha256=_sha(__file__),
                  strength=strength, forced_closure=False,
                  budgets=dict(max_position_change_m=max_position_change_m,
                               max_orientation_change_deg=max_orientation_change_deg,
                               max_envelope_expansion_m=max_envelope_expansion_m))
    try:
        manifest, status, rows, hashes, config_sha = _verify_inputs(session)
        segments, dropped, breaks = _collect_segments(rows, .1)
        if status["status"] != "COMPLETE" or status.get("partial") is not False or dropped or breaks or len(segments) != 1:
            raise ValueError("requires one complete continuous source segment; never smooth across missing data")
        samples, motion = _spatial_points(segments[0], .001, math.radians(.5))
        if not motion or len(samples) < 2:
            raise ValueError("source has no reviewable geometric motion")
        xyz = np.array([s["pose"][:3] for s in samples])
        rotation = Rotation.from_quat([s["quaternion"] for s in samples])
        angles = (rotation[:-1].inv() * rotation[1:]).magnitude()
        distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        progress = np.hypot(distance / .001, angles / math.radians(.5))
        if np.any(progress <= 0) or not np.isfinite(progress).all():
            raise ValueError("source has zero/invalid consecutive pose progress")
        u = np.r_[0., np.cumsum(progress)]; u /= u[-1]
        source_rotation_spline = Slerp(u, rotation)
        grid = np.unique(np.r_[u, np.linspace(0., 1., validation_samples)])
        baseline_xyz = np.column_stack([np.interp(grid, u, xyz[:, axis]) for axis in range(3)])
        baseline_rotation = source_rotation_spline(grid)
        reference = rotation[0]
        if np.max((reference.inv() * baseline_rotation).magnitude()) >= math.radians(170):
            raise ValueError("orientation leaves the 170-degree relative SO(3) chart; local manifold processing is required")
        rotvec = (reference.inv() * rotation).as_rotvec()
        labels = {0: ["start"], len(u)-1: ["end"]}
        for axis, name in enumerate("xyz"):
            for kind, index in (("minimum", np.argmin(xyz[:, axis])), ("maximum", np.argmax(xyz[:, axis]))):
                labels.setdefault(int(index), []).append(kind + "_base_" + name)
        labels.setdefault(int(np.argmax(np.linalg.norm(rotvec, axis=1))), []).append("maximum_rotation_from_start")
        anchors = np.array(sorted(labels), dtype=int)
        smooth_xyz = _regularize(u, xyz, anchors, strength)
        smooth_rotvec = _regularize(u, rotvec, anchors, strength)
        position_curve = CubicSpline(u, smooth_xyz, axis=0, bc_type="natural")
        rotation_curve = CubicSpline(u, smooth_rotvec, axis=0, bc_type="natural")
        processed_xyz = position_curve(grid)
        processed_rotation = reference * Rotation.from_rotvec(rotation_curve(grid))
        position_error = np.linalg.norm(processed_xyz - baseline_xyz, axis=1)
        orientation_error = (baseline_rotation.inv() * processed_rotation).magnitude()
        exact_position_error, exact_error_u = _position_error(position_curve, u, xyz)
        lower, upper = _bounds(position_curve, u)
        expansion = float(max(np.maximum(xyz.min(0)-lower, 0).max(), np.maximum(upper-xyz.max(0), 0).max()))
        source_arc = float(distance.sum())
        processed_arc = float(np.linalg.norm(np.diff(processed_xyz, axis=0), axis=1).sum())
        raw_xyz = np.array([s["pose"][:3] for s in segments[0]])
        report.update(
            source_point_count=len(samples), source_raw_valid_points=len(segments[0]),
            source_recording_status=status["status"], source_manifest_sha256=_sha(session / "recording_manifest.json"),
            verified_source_sha256=hashes, config_snapshot_sha256=config_sha,
            recorded_source_git=manifest.get("source_git"),
            source_bounds_m={"min": xyz.min(0).tolist(), "max": xyz.max(0).tolist()},
            processed_bounds_m={"min": lower.tolist(), "max": upper.tolist()},
            source_extents_m=np.ptp(xyz, axis=0).tolist(), processed_extents_m=(upper-lower).tolist(),
            extent_change_m=((upper-lower)-np.ptp(xyz, axis=0)).tolist(),
            raw_recorded_extents_m=np.ptp(raw_xyz, axis=0).tolist(),
            extent_change_from_raw_m=((upper-lower)-np.ptp(raw_xyz, axis=0)).tolist(),
            closures={"source": _closure(xyz, rotation), "processed": _closure(processed_xyz, processed_rotation)},
            anchors=[{"source_point_index": int(i), "source_csv_row": samples[i]["index"]+2,
                      "path_u": float(u[i]), "labels": labels[i]} for i in anchors],
            audit=dict(max_position_change_m=exact_position_error,
                       position_error_bound_method="per-source-interval polynomial norm extrema, floating-point roots",
                       position_error_at_u=exact_error_u,
                       max_orientation_change_deg=float(np.degrees(orientation_error.max())),
                       orientation_error_bound_method="sampled at validation grid plus every source node",
                       validation_point_count=len(grid), envelope_expansion_m=expansion,
                       envelope_method="cubic derivative roots and knots",
                       source_position_length_m=source_arc, processed_position_length_m=processed_arc,
                       source_rotation_length_rad=float(angles.sum()),
                       processed_rotation_length_rad=float((processed_rotation[:-1].inv()*processed_rotation[1:]).magnitude().sum())))
        if exact_position_error > max_position_change_m + 1e-10:
            raise ValueError("position editing budget exceeded; reduce strength without relaxing motion limits")
        if np.degrees(orientation_error.max()) > max_orientation_change_deg + 1e-8:
            raise ValueError("orientation editing budget exceeded; reduce strength")
        if expansion > max_envelope_expansion_m + 1e-10:
            raise ValueError("spatial envelope expansion budget exceeded")
        output_u = np.unique(np.r_[np.linspace(0., 1., output_samples), u[anchors]])
        output_xyz = position_curve(output_u)
        output_rotation = reference * Rotation.from_rotvec(rotation_curve(output_u))
        quaternion = output_rotation.as_quat()
        for i in range(1, len(quaternion)):
            if np.dot(quaternion[i-1], quaternion[i]) < 0:
                quaternion[i] *= -1
        rpy = output_rotation.as_euler("xyz")
        position_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(output_xyz, axis=0), axis=1))]
        rotation_arc = np.r_[0., np.cumsum((output_rotation[:-1].inv()*output_rotation[1:]).magnitude())]
        path = output / "processed_path_points.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS); writer.writeheader()
            for i, value in enumerate(output_u):
                row = dict(point_index=i, path_u=float(value), s_position_m=float(position_arc[i]), s_rotation_rad=float(rotation_arc[i]))
                row.update(zip(FIELDS[2:8], [*output_xyz[i], *rpy[i]]))
                row.update(zip(FIELDS[8:12], quaternion[i]))
                writer.writerow(row)
        geometry = dict(schema_version=1, representation="natural cubic XYZ and reference-relative SO3 log spline",
                        parameter="dimensionless mixed spatial progress; not time",
                        parameter_scales={"translation_m": .001, "rotation_rad": math.radians(.5)},
                        u_nodes=u.tolist(), xyz_nodes=smooth_xyz.tolist(), rotvec_nodes=smooth_rotvec.tolist(),
                        reference_quaternion_xyzw=reference.as_quat().tolist(),
                        boundary_condition="natural", orientation_primary="rotation/quaternion; exported Euler may wrap",
                        timing_assigned=False, ready_for_replay=False)
        geometry_path = output / "geometry.json"
        geometry_path.write_text(json.dumps(geometry, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        report.update(status="POLISHED_FOR_REVIEW", ok=True, geometry_reviewable=True,
                      output_point_count=len(output_u), method="constrained second-derivative regularization followed by C2 geometric interpolation",
                      rotation_chart_limit_deg=170., source_timing_used_for_smoothing=False,
                      limitations=["Smoothing does not prove compatibility with the external leg's exact constraint manifold.",
                                   "No time law, velocity, acceleration or robot execution support is assigned.",
                                   "Actual open endpoints are retained; no cycle-closing motion was fabricated."])
        plots = _plots(output, (u, xyz, rotation),
                       (grid, processed_xyz, processed_rotation, position_error, orientation_error), report)
        report["generated_files_sha256"] = {p.name: _sha(p) for p in [path, geometry_path, *plots]}
    except (OSError, ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as exc:
        report.update(status="FAILED", ok=False, geometry_reviewable=False, error=f"{type(exc).__name__}: {exc}")
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=10.)
    parser.add_argument("--max-position-change-mm", type=float, default=2.)
    parser.add_argument("--max-orientation-change-deg", type=float, default=.5)
    args = parser.parse_args(argv)
    report = polish_path(args.session, args.output_dir, strength=args.strength,
                         max_position_change_m=args.max_position_change_mm/1000.,
                         max_orientation_change_deg=args.max_orientation_change_deg)
    print(json.dumps({k: report.get(k) for k in ("status", "source_point_count", "output_point_count", "audit", "closures", "error")}, ensure_ascii=False, indent=2))
    print(str(args.output_dir.resolve() / "summary.json"))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
