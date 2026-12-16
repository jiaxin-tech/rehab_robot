"""Reconstruct the paper's aggregate results. No controller, ADS or replay interface."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LAB = REPO / "results/manual_lab"
sys.path.insert(0, str(REPO))
from scripts.extract_drag_path import _collect_segments, _spatial_points
from scripts.polish_drag_path import _bounds, _position_error, _regularize
from scripts.preview_recorded_trajectory import _verify_inputs
from measurement_validation.wrench_endpoints import load_window

UNLOADED = LAB / "20261122_143700/continuous_empty_01"
STATIC = LAB / "20261122_183143/connected_static_before_lift_10cm"
ADS = LAB / "20261122_152201/connected_static10s/leg/leg.csv"
EARLY = LAB / "drag_path_20261128T135658Z_0cb046a3"
LATE = LAB / "drag_path_20261128T140341Z_48e389b6"
POLISH = LAB / "20261129_drag_path_polished_v1"
SHA = {}


def bound(path):
    SHA[path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(path):
    return json.loads(bound(path).read_text(encoding="utf-8-sig"))


def csv(path):
    return pd.read_csv(bound(path), float_precision="round_trip")


def rms(a):
    return np.sqrt(np.mean(np.square(a), axis=0))


def norm(a):
    return np.linalg.norm(a, axis=-1)


def spatial(session):
    _, status, rows, _, _ = _verify_inputs(session)
    for f in ("recording_manifest.json", "recording_status.json", "config_snapshot.json", "recorded_tcp.csv"):
        bound(session / f)
    segments, dropped, gaps = _collect_segments(rows, .1)
    if (status["status"] != "COMPLETE" or status["partial"] or len(segments) != 1 or dropped or gaps):
        raise ValueError("Complete continuous recording required")
    pts, moved = _spatial_points(segments[0], .001, np.deg2rad(.5))
    if not moved:
        raise ValueError("No spatial excursion")
    x = np.array([p["pose"][:3] for p in pts])
    rot = Rotation.from_quat([p["quaternion"] for p in pts])
    length = norm(np.diff(x, axis=0))
    da = (rot[:-1].inv() * rot[1:]).magnitude()
    u = np.r_[0., np.cumsum(np.hypot(length / .001, da / np.deg2rad(.5)))]
    u /= u[-1]
    center = x - x.mean(axis=0)
    normal = np.linalg.svd(center, full_matrices=False)[2][-1]
    info = dict(valid_samples=len(rows), span_s=segments[0][-1]["time"] - segments[0][0]["time"],
                nodes=len(x), max_z_mm=x[:, 2].max()*1000, max_y_mm=x[:, 1].max()*1000,
                start_mm=x[0]*1000, end_mm=x[-1]*1000, length_m=length.sum(),
                plane_rms_mm=rms(center @ normal)*1000,
                fixed_rotation_max_deg=np.degrees((rot[0].inv()*rot).magnitude().max()),
                end_gap_mm=norm(x[0]-x[-1])*1000,
                end_gap_deg=np.degrees((rot[0].inv()*rot[-1]).magnitude()))
    return x, rot, u, info


def compare_recordings(first, second):
    x, q, _, a = first
    y, r, _, b = second
    return dict(early=a, late=b, start_mm=1000*norm(x[0]-y[0]), end_mm=1000*norm(x[-1]-y[-1]),
                start_deg=np.degrees((q[0].inv()*r[0]).magnitude()),
                end_deg=np.degrees((q[-1].inv()*r[-1]).magnitude()),
                z_difference_mm=b["max_z_mm"]-a["max_z_mm"], y_difference_mm=b["max_y_mm"]-a["max_y_mm"])


def smoothing(demo, *, check_export=False):
    x, r, u, _ = demo
    v = (r[0].inv()*r).as_rotvec()
    anchors = np.unique(np.r_[0, len(u)-1, x.argmax(0), x.argmin(0), norm(v).argmax()])
    if check_export:
        record = read_json(POLISH / "summary.json")
        geo = read_json(POLISH / "geometry.json")
        np.testing.assert_allclose(u, geo["u_nodes"], atol=1e-13, rtol=0)
        assert list(anchors) == [a["source_point_index"] for a in record["anchors"]]
    grid = np.unique(np.r_[u, np.linspace(0., 1., 20001)])
    src_rot = Slerp(u, r)(grid)
    src_xyz = np.column_stack([np.interp(grid, u, col) for col in x.T])
    boundaries = np.r_[0., u[np.argmax(x[:, 2])], u[np.argmax(x[:, 1])], 1.]
    assert np.all(np.diff(boundaries) > 0)
    results, feasible = [], {}
    for strength in (0, 1, 10, 100):
        xp = _regularize(u, x, anchors, strength)
        vp = _regularize(u, v, anchors, strength)
        curve = CubicSpline(u, xp, bc_type="natural")
        rot = r[0] * Rotation.from_rotvec(CubicSpline(u, vp, bc_type="natural")(grid))
        dx = curve(grid)
        dpos, _ = _position_error(curve, u, x)
        drot = np.rad2deg((src_rot.inv()*rot).magnitude())
        low, high = _bounds(curve, u)
        expansion = max(0., (x.min(0)-low).max(), (high-x.max(0)).max())
        # Squared norm of each linear second derivative integrated exactly.
        a = curve(u, 2)
        rough = np.sum(np.diff(u)*(np.sum(a[:-1]**2 + a[1:]**2 + a[1:]*a[:-1], axis=1))/3.)
        results.append(dict(strength=strength, max_edit_mm=1000*dpos, max_edit_deg=drot.max(),
                            expansion_mm=expansion*1000, length_m=norm(np.diff(dx, axis=0)).sum(),
                            bending_integral_m2=rough, within_edit_budget=bool(
                                dpos <= .002 and drot.max() <= .5 and expansion <= .0001)))
        if check_export and strength == 10:
            np.testing.assert_allclose(xp, geo["xyz_nodes"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(vp, geo["rotvec_nodes"], atol=1e-12, rtol=0)
            np.testing.assert_allclose([dpos, drot.max(), results[-1]["length_m"]],
                                       [record["audit"][k] for k in ("max_position_change_m",
                                        "max_orientation_change_deg", "processed_position_length_m")], atol=1e-9)
        if results[-1]["within_edit_budget"]:
            feasible[strength] = (grid, norm(dx-src_xyz)*1000, drot)
    if not feasible:
        raise ValueError("No setting satisfies the three edit budgets")
    best = min((it for it in results if it["within_edit_budget"]),
               key=lambda it:it["bending_integral_m2"])["strength"]
    for row in results:
        row["relative_bending_pct"] = 100*row["bending_integral_m2"]/results[0]["bending_integral_m2"]
    return dict(grid_size=len(grid), anchors=len(anchors), phase_boundaries=boundaries,
                height_change_in_reach_mm=(x[x[:, 1].argmax(), 2]-x[x[:, 2].argmax(), 2])*1000,
                parameter_scan=results,
                selected_strength=best, processed_points=len(csv(POLISH/"processed_path_points.csv"))
                if check_export else None), feasible[best]


def observed():
    state = csv(UNLOADED/"robot/robot_state.csv")
    plan = csv(UNLOADED/"tcp_trajectory.csv")
    dispatch = csv(UNLOADED/"dispatch.csv")
    timing = read_json(UNLOADED/"review_20261122/additional_checks.json")
    origin = read_json(UNLOADED/"robot/metadata.json")["execution_result"]["schedule_origin_host_time_s"]
    assert origin == timing["recorded_schedule_origin_host_time_s"]
    np.testing.assert_allclose(plan.time_s, dispatch.trajectory_time_s)
    t = state.host_time_s.to_numpy() - origin
    inside = (t >= 0) & (t <= plan.time_s.iloc[-1])
    assert state.valid[inside].all()
    t = t[inside]
    x = state.loc[inside, ["tcp_x", "tcp_y", "tcp_z"]].to_numpy()
    ref = np.stack([np.interp(t, plan.time_s, plan["tcp_"+k+"_base"]) for k in "xyz"], axis=1)
    e = (x-ref)*1000
    err = norm(e)
    np.testing.assert_allclose(rms(err), read_json(UNLOADED/"review_20261122/review.json")["tracking_error_mm"]["rms"])
    orientation = Rotation.from_euler("xyz", state.loc[inside, ["tcp_rx","tcp_ry","tcp_rz"]].to_numpy())
    goal = Rotation.from_euler("xyz", plan[["tcp_rx","tcp_ry","tcp_rz"]].to_numpy()[0])
    wrench = csv(UNLOADED/"robot/robot_wrench.csv")
    stamped = .5*(wrench.query_start_s.to_numpy()+wrench.query_end_s.to_numpy())-origin
    valid = wrench.valid.to_numpy()
    gaps = np.flatnonzero((np.diff(stamped)>.05)&(stamped[:-1]<90)&(stamped[1:]>0))
    magnitudes = lambda w: np.stack([norm(w[list(k)].to_numpy()) for k in
                                    (("fx","fy","fz"),("tx","ty","tz"))], axis=1)
    try:
        load_window(stamped, magnitudes(wrench), valid, 0., 90., .05)
    except ValueError as exc:
        rejected = str(exc)
    else:
        raise AssertionError("Archived incomplete trial must not produce a valid load label")
    motion = dict(n_states=len(t), n_dispatch=len(dispatch), rms_mm=rms(err), p95_mm=np.percentile(err,95),
                  max_mm=err.max(), max_orientation_deg=np.degrees((goal.inv()*orientation).magnitude().max()),
                  axis_rms_mm=rms(e), z_squared_share=np.sum(e[:,2]**2)/np.sum(e**2),
                  wrench_gap_ms=np.diff(stamped)[gaps]*1000, gap_start_s=stamped[gaps],
                  force_label_rejected=rejected, wrench_normal_cleanup=timing["wrench_cleanup"]["NORMAL_CLEANUP"])
    stationary = csv(STATIC/"robot/robot_wrench.csv")
    assert stationary.valid.all() and set(stationary.frame_type)=={"world"}
    times = .5*(stationary.query_start_s.to_numpy()+stationary.query_end_s.to_numpy())
    m = magnitudes(stationary)
    baseline = load_window(times, m, stationary.valid, times[0], times[-1], .05)
    static = dict(n=len(times), span_mid_s=np.ptp(times), max_gap_ms=1000*np.diff(times).max(),
                  commands=len(csv(STATIC/"robot/trajectory_command.csv")), raw_mean=m.mean(0),
                  raw_sd=m.std(0, ddof=1), raw_peak=m.max(0), raw_time_rms=baseline["rms"])
    leg = csv(ADS)
    stats = dict(unloaded=motion, static=static, ads=dict(n=len(leg),
                 span_s=float(np.ptp(leg.host_monotonic_ns.to_numpy()))/1e9))
    return stats, (t, err, stamped, gaps)


def clock(tau, theta):
    """Evaluate a dimensionless clock on a dense [0,1] grid. Never emit commands."""
    tau = np.asarray(tau, float)
    if (tau.ndim != 1 or len(tau)<5 or tau[0]!=0 or tau[-1]!=1 or
            not np.all(np.diff(tau)>0) or np.shape(theta)!=(2,) or not np.isfinite(theta).all()):
        raise ValueError("Require a finite pair and an ordered unit grid")
    b1, b2 = 2*tau-1, 6*tau**2-6*tau+1
    z = theta[0]*b1+theta[1]*b2
    density = tau**2*(1-tau)**2*np.exp(z-z.max())
    u = cumulative_trapezoid(density, tau, initial=0)
    if not np.isfinite(u).all() or np.any(np.diff(u)<=0):
        raise ValueError("Unresolved clock")
    return u/u[-1]


def phase_metrics(stamps, values, valid, schedule, progress, edges, max_gap):
    """RMS on measured times and normalized within-stage reference progress.

    Inputs are pre-qualified force and moment magnitudes. The caller must check
    motion tracking, calibration, reference identity and cleanup separately.
    """
    schedule, progress, edges = [np.asarray(z, float) for z in (schedule, progress, edges)]
    stamps, values, valid = np.asarray(stamps, float), np.asarray(values, float), np.asarray(valid)
    if (schedule.ndim!=1 or schedule.shape != progress.shape or len(schedule)<2 or
            not np.isfinite(max_gap) or max_gap<=0 or
            edges.shape!=(4,) or valid.dtype.kind!="b" or
            any(not np.isfinite(z).all() or not np.all(np.diff(z)>0) for z in (schedule, progress, edges))
            or edges[0]!=0 or edges[-1]!=1 or progress[0]!=0 or progress[-1]!=1):
        raise ValueError("Require ordered schedule, normalized progress, three phases and explicit valid flags")
    whole = load_window(stamps, values, valid, schedule[0], schedule[-1], max_gap)
    if np.any(values[whole["source_indices"]]<0):
        raise ValueError("Require nonnegative magnitudes")
    times = np.interp(edges, progress, schedule)
    rt, ru = [], []
    for a, b, u0, u1 in zip(times[:-1], times[1:], edges[:-1], edges[1:]):
        window = load_window(stamps, values, valid, a, b, max_gap)
        raw_times = np.r_[a, stamps[(stamps>a)&(stamps<b)], b]
        y = np.column_stack([np.interp(raw_times, stamps, col) for col in values.T])
        xi = (np.interp(raw_times, schedule, progress)-u0)/(u1-u0)
        xi[0], xi[-1] = 0., 1.
        if not np.all(np.diff(xi)>=0):
            raise ValueError("Reference progress reversed")
        rt.append(window["rms"])
        ru.append(np.sqrt(np.trapezoid(y*y, xi, axis=0)))
    return dict(phase_duration=np.diff(times), time_rms=np.array(rt), progress_rms=np.array(ru),
                whole_rms=whole["rms"], peak=whole["peaks"])


def clock_control(edges, samples=100001):
    tau = np.linspace(0.,1.,samples)
    out, plots = [], []
    # Exact integral of (1 + 3 u^2)^2 for an independent quadrature check.
    primitive = edges + 2*edges**3 + 1.8*edges**5
    exact = np.sqrt(np.diff(primitive)/np.diff(edges))
    for pair in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        u = clock(tau, pair)
        f = 1+3*u**2
        val = phase_metrics(tau, np.column_stack((f, np.zeros_like(f))), np.ones(len(tau),bool),
                            tau, u, edges, 2/(samples-1))
        np.testing.assert_allclose(val["progress_rms"][:,0], exact, atol=1e-8, rtol=0)
        out.append(dict(theta=pair, stage_fractions=val["phase_duration"],
                        phase_time_mean=val["time_rms"][:,0].mean(),
                        phase_progress_mean=val["progress_rms"][:,0].mean(),
                        whole_time=val["whole_rms"][0], peak=val["peak"][0]))
        plots.append((tau,u,f))
    return dict(source="dimensionless f=1+3u^2, no device loads or approved settings",
                grid_size=samples, analytic_progress_rms_by_phase=exact, examples=out),plots


def make_figures(out, first, second, smoothing_plot, data_plot, control, clocks, edges):
    """Figures in each manuscript's own language, with identical data."""
    out.mkdir(exist_ok=True, parents=True)
    from matplotlib import font_manager
    font_files = [Path("C:/Windows/Fonts") / name for name in ("msyh.ttc","simhei.ttf","simsun.ttc")]
    zh_font = next((font_manager.FontProperties(fname=str(f)).get_name() for f in font_files if f.is_file()),
                   "Noto Sans CJK SC")
    navy, teal, orange, gray = "#173C5B", "#087E76", "#B64518", "#4D6171"
    for lang in ("zh", "en"):
        def tr(cn, en):
            return cn if lang=="zh" else en

        plt.rcParams.update({"font.family": tr(zh_font,"DejaVu Sans"), "font.size": 10,
                             "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8D9BA3",
                             "axes.labelcolor":navy,"xtick.color":gray, "ytick.color":gray,
                             "axes.titlesize":10.5, "axes.titleweight":"bold","axes.titlecolor":navy,
                             "axes.unicode_minus":False})
        def finish(fig,name):
            for ax in fig.axes:
                ax.set_axisbelow(True)
                ax.grid(axis='y',color="#E4EBEE",linewidth=.65)
                ax.tick_params(labelsize=8.8)
            fig.savefig(out/f"{name}_{lang}.png",dpi=300,facecolor='white')
            plt.close(fig)

        fg, (left,right)=plt.subplots(1,2,figsize=(7.1,2.85),layout="constrained")
        for (xyz,rot,u,_),lab,col,sty in zip((first,second),("D1","D2"),(gray,teal),("--","-")):
            left.plot(1000*xyz[:,1],1000*xyz[:,2],sty,color=col,lw=1.4,label=lab)
            right.plot(u, np.rad2deg((rot[0].inv()*rot).magnitude()),sty,color=col,lw=1.15)
        p = second[0]
        for idx,marker in [(p[:,2].argmax(),"o"),(p[:,1].argmax(),"s")]:
            left.plot(p[idx,1]*1000,p[idx,2]*1000,marker,color=orange,ms=4)
        left.set(xlabel=tr("基坐标 Y (mm)","Base Y (mm)"),ylabel=tr("基坐标 Z (mm)","Base Z (mm)"),
                 title=tr("a   位置投影","a   Position projection"))
        left.legend(frameon=False,fontsize=9,loc="lower center",ncol=2)
        right.set(xlabel=tr("各自的路径进度 u","Within-path progress u"),
                  ylabel=tr("相对起始转角 (°)","Rotation from start (°)"),
                  xlim=(0,1),ylim=(0,56),title=tr("b   朝向变化","b   Orientation excursion"))
        finish(fg,"demonstrations")
        grid,pe,ae=smoothing_plot
        fg,axes=plt.subplots(2,1,figsize=(7.1,3.25),sharex=True,layout="constrained")
        for axis,values,cap,lab,col in zip(axes,[pe,ae],[2,.5],
                [tr("位置改动 (mm)","Position edit (mm)"),tr("转角改动 (°)","Rotation edit (°)")],[navy,teal]):
            axis.plot(grid,values,color=col,lw=.72)
            axis.axhline(cap,lw=1,ls="--",color=orange)
            axis.set(ylabel=lab,xlim=(0,1),ylim=(0,1.13*cap))
            for edge in edges[1:-1]:
                axis.axvline(edge,ls=":",color=gray,lw=.8)
        axes[-1].set_xlabel(tr("D2 的路径进度 u","Progress u along D2"))
        finish(fg,"edits")
        t,err,w,gaps=data_plot
        fg,axes=plt.subplots(2,1,figsize=(7.1,3.35),sharex=True,layout="constrained")
        axes[0].plot(t,err,color=navy,lw=.65)
        axes[0].set(ylabel=tr("位置误差 (mm)","Error (mm)"),xlim=(0,90),ylim=(0,3.3))
        idx=(w[:-1]>=0)&(w[1:]<=90)
        axes[1].plot(w[:-1][idx],1000*np.diff(w)[idx],lw=.65,color=teal)
        axes[1].axhline(50,color=orange,ls="--",lw=1)
        for k,offset in zip(gaps,[(-38,-14),(6,-14)]):
            val=(w[k+1]-w[k])*1000
            axes[1].scatter(w[k],val,color=orange,s=13)
            axes[1].annotate(f"{val:.1f}",(w[k],val),xytext=offset,textcoords="offset points",color=orange,fontsize=8)
        axes[1].set(ylabel=tr("受力间隔 (ms)","Wrench gap (ms)"),xlabel=tr("空载运动时间 (s)","Time in unloaded trial (s)"),
                    ylim=(0,270),xticks=np.arange(0,91,10))
        finish(fg,"tracking")

        fg,(left,right)=plt.subplots(1,2,figsize=(7.1,2.9),layout="constrained")
        for i,color,style in [(1,orange,'--'),(0,gray,':'),(2,teal,'-')]:
            tau,u,f=clocks[i]
            left.plot(tau,u,style,color=color,lw=1.45,label=str(control["examples"][i]["theta"]))
        left.legend(loc='upper left',frameon=False,fontsize=8.2)
        left.set(xlabel=tr("归一时间","Normalized time"),ylabel=tr("路径进度 u","Progress u"),
                 xlim=(0,1),ylim=(0,1),title=tr("a   同一任务的三种节奏","a   Three timing profiles"))
        x=np.arange(5)
        for field,lab,color,mk in [("whole_time",tr("整轮时间","Whole trial"),navy,"s"),
                                    ("phase_time_mean",tr("分段时间","Phase time"),orange,"o"),
                                    ("phase_progress_mean",tr("分段进度","Phase progress"),teal,"^")]:
            right.scatter(x,[a[field] for a in control["examples"]],label=lab,color=color,marker=mk,s=25)
        right.set_xticks(x,["0,0","−1,0","1,0","0,−1","0,1"],fontsize=8)
        right.set(xlabel=tr("节奏参数对","Timing parameter pair"),ylabel=tr("无量纲 RMS","Dimensionless RMS"),
                  xlim=(-.35,4.35),ylim=(1.72,3.19),title=tr("b   力随进度的函数不变","b   Fixed load vs. progress"))
        right.legend(loc="upper right",frameon=False,fontsize=8.2,ncol=1,borderaxespad=.1)
        finish(fg,"timing")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    records,plotdata=observed()
    a,b=spatial(EARLY),spatial(LATE)
    early_check,_=smoothing(a)
    smooth,edits=smoothing(b,check_export=True)
    control,clocks=clock_control(smooth["phase_boundaries"])
    result=dict(scope="Recorded geometry, independent acquisition checks and analytic control only",
                hardware_accessed=False, replay_authorized=False, loaded_dynamic_trials_analysed=0,
                observations=records,demonstrations=compare_recordings(a,b),smoothing=smooth,
                second_geometry_check_D1=early_check,
                numerical_control=control,input_sha256=SHA)
    make_figures(args.out/"figures",a,b,edits,plotdata,control,clocks,smooth["phase_boundaries"])
    (args.out/"results.json").write_text(json.dumps(result,default=lambda z:z.tolist(),allow_nan=False,
                                                  indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Reproduced the observations, four smoothing levels on each demonstration and five analytic cases.")


if __name__=="__main__":
    main()
