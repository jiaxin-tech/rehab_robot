"""Offline sensitivity of the two archived demonstrations. No motion export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import reanalyse as paper
else:
    import reanalyse as paper


def summit_band(mm, rotation, peak, band_mm):
    """Contiguous component containing max Z, excluding separate visits."""
    good = mm[:, 2] >= mm[peak, 2] - band_mm
    a = b = int(peak)
    while a and good[a-1]:
        a -= 1
    while b+1 < len(good) and good[b+1]:
        b += 1
    delta = (rotation[peak].inv() * rotation[a:b+1]).magnitude()
    return dict(band_mm=band_mm, first_node=a, last_node=b,
                y_span_mm=float(np.ptp(mm[a:b+1, 1])),
                max_rotation_from_peak_deg=float(np.degrees(delta.max())))


def perturbations(x, rot, u, strength):
    """Paired perturbations with fixed u, anchor indices and smoothing strength."""
    turn = (rot[0].inv() * rot).magnitude()
    peak = int(x[:, 2].argmax())
    pins = np.unique(np.r_[0, len(u)-1, x.argmax(0), x.argmin(0), turn.argmax()])
    z = x[:, 2] * 1000
    if not 0 < u[peak] < 1:
        raise ValueError("Expected interior lift maximum")
    scale = np.where(u <= u[peak], u/u[peak], (1-u)/(1-u[peak]))
    broad = 20 * np.sin(0.5*np.pi*scale)**2
    z_cases = {"short_4": .5*np.cos(2*np.pi*(np.arange(len(u))-peak)/4),
               "short_8": .5*np.cos(2*np.pi*(np.arange(len(u))-peak)/8),
               "short_16": .5*np.cos(2*np.pi*(np.arange(len(u))-peak)/16),
               "broad": broad}
    observations = np.column_stack([z, *(z+d for d in z_cases.values())])
    # Each RHS is independently smoothed. The algorithm is linear on this fixed grid.
    smoothed = paper._regularize(u, observations, pins, strength)
    np.testing.assert_allclose(smoothed[pins], observations[pins], rtol=0, atol=1e-10)
    output = {}
    for j, (key, bias) in enumerate(z_cases.items(), 1):
        diff = smoothed[:, j]-smoothed[:, 0]
        output[key] = dict(input_rms_mm=float(paper.rms(bias)), output_rms_mm=float(paper.rms(diff)),
                           retained_rms_pct=float(100*paper.rms(diff)/paper.rms(bias)),
                           input_at_top_mm=float(bias[peak]), output_at_top_mm=float(diff[peak]))
    return output


def analyse():
    index = json.loads((paper.HERE/"results.json").read_text(encoding="utf-8"))
    records, profiles = {}, []
    inputs = {}
    for tag, path, field in [("D1", paper.EARLY, "second_geometry_check_D1"),
                             ("D2", paper.LATE, "smoothing")]:
        x, rot, u, info = paper.spatial(path)
        for f in ("recording_manifest.json", "recording_status.json", "config_snapshot.json", "recorded_tcp.csv"):
            key = (path/f).relative_to(paper.REPO).as_posix()
            inputs[key] = paper.SHA[key]
            if index["input_sha256"][key] != inputs[key]:
                raise ValueError(f"Archived input differs from paper reference: {key}")
        top = int(x[:, 2].argmax())
        reach = int(x[:, 1].argmax())
        np.testing.assert_allclose(u[[0, top, reach, -1]], index[field]["phase_boundaries"],
                                   rtol=0, atol=1e-10)
        lam = index[field]["selected_strength"]
        mm = x * 1000
        records[tag] = dict(
            spatial_nodes=len(x), smoothing_strength=lam,
            lift_mm=float(mm[top, 2]-mm[0, 2]), y_travel_mm=float(mm[reach, 1]-mm[0, 1]),
            fall_until_max_y_mm=float(mm[top, 2]-mm[reach, 2]),
            end_gap_mm=float(info["end_gap_mm"]), end_gap_deg=float(info["end_gap_deg"]),
            summit_bands=[summit_band(mm, rot, top, b) for b in (1, 2, 5)],
            synthetic_z_only=perturbations(x, rot, u, lam))
        profiles.append((tag, u, mm[:, 2]-mm[0, 2], top, reach))
    differences = {k: records["D2"][k] - records["D1"][k]
                   for k in ("lift_mm", "y_travel_mm", "fall_until_max_y_mm")}
    return dict(scope="Offline only. No estimated ground truth, validated trajectory or measured noise model.",
                source_sha256=inputs, measured_and_synthetic=records, D2_minus_D1_mm=differences), profiles

def plot(report, profiles, out):
    from matplotlib import font_manager
    plt = paper.plt
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    zh = font_manager.FontProperties(fname=str(font_path)).get_name() if font_path.exists() else "Noto Sans CJK SC"
    ink, grey, navy, teal = "#142F42", "#516779", "#426389", "#067964"
    with plt.rc_context({"font.family": zh, "font.size": 10, "axes.unicode_minus": False,
                         "text.color": ink, "axes.labelcolor": grey, "axes.edgecolor": "#BDC9D0",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "xtick.color": grey, "ytick.color": grey}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.65), gridspec_kw={"width_ratios": [1.38, 1]})
        fig.subplots_adjust(left=.077, right=.97, top=.735, bottom=.235, wspace=.37)
        fig.text(.035, .905, "两次想抬到同样的高度，实际抬升差了 %.2f 厘米" %
                 (report["D2_minus_D1_mm"]["lift_mm"]/10), fontsize=16, weight="bold")
        fig.text(.035, .831, "左图根据两次示教的空间采样点计算，右图用第二条示教测试高度平滑对不同扰动的响应。", color=grey)
        for a, title in [(ax, "实测   |   相对各自起点的高度（厘米）"),
                         (bx, "模拟   |   平滑后还剩多少扰动")]:
            a.set_title(title, loc="left", color=ink, fontsize=11, pad=11, weight="bold")
            a.tick_params(length=0)
            a.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E8EB")
        for (tag, u, z, i, _), color, dy in zip(profiles, [navy, teal], [-21, 7]):
            ax.plot(u*100, z/10, color=color, lw=2)
            ax.scatter([u[i]*100], [z[i]/10], c=color, s=30, zorder=3)
            ax.annotate(f"{tag}  {z[i]/10:.2f}", (u[i]*100, z[i]/10), xytext=(4, dy),
                        textcoords="offset points", color=color, fontsize=10, weight="bold")
        ax.set(xlim=(0,100), ylim=(-5,68), yticks=[0,20,40,60], xlabel="各自的路径进度（%）")
        data = report["measured_and_synthetic"]["D2"]["synthetic_z_only"]
        values = [d["retained_rms_pct"] for d in data.values()]
        ys = np.arange(len(values))
        bx.barh(ys, values, height=.48, color=[teal, teal, teal, "#B35722"])
        bx.set(yticks=ys, yticklabels=["每 4 点一周期", "每 8 点一周期", "每 16 点一周期", "整段抬偏"],
               xlim=(0,123), xticks=[0,25,50,75,100], xlabel="扰动均方根保留比例（%）")
        bx.grid(axis="x", color="#E1E8EB")
        bx.invert_yaxis()
        for y, v in zip(ys, values):
            bx.text(v+2, y, f"{v:.1f}%", va="center", weight="bold", fontsize=9.5)
        fig.text(.035, .045, "模拟仅改变高度。周期扰动幅度为 0.5 毫米，整段偏差峰值为 20 毫米。模拟值不代表实际手抖或示教误差。", fontsize=9, color=grey)
        fig.savefig(out, dpi=170, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    report, curves = analyse()
    args.out.mkdir(exist_ok=False, parents=True)
    plot(report, curves, args.out/"demo_sensitivity_zh.png")
    (args.out/"demo_sensitivity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
