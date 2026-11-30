#!/usr/bin/env python3
"""Paper figure for the infeasible-across-charts experiment: the start chart
and the chart across the transition, cut at v = v0, with the walls of the
proof tree (run_recursive.py --save-geometry).

    python3 scripts/fig_two_chart.py --geometry out/two_chart.pkl --out docs/fig_two_chart.pdf

Panel (a): W1 on the start chart encloses the start and the transition d, so
the proof splits at d. Panel (b): W2 on the partner chart separates d from
the goal; on the start chart d -/-> goal reuses W1.
"""

from __future__ import annotations

import argparse
import dataclasses
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fig_eight_pages import classify_slice, page_name, path_page_coords, slice_mesh  # noqa: E402
from run_recursive import CASES  # noqa: E402
from zzy_rss.arm import SrsArm  # noqa: E402
from zzy_rss.chart import SrsChart  # noqa: E402
from zzy_rss.doorset import find_doorset  # noqa: E402
from zzy_rss.page3 import choose_start_theta  # noqa: E402
from zzy_rss.params import Config, Page3Params, SceneParams  # noqa: E402
from zzy_rss.scene import Scene  # noqa: E402
from zzy_rss.weld import WeldSurface  # noqa: E402

WALL = {"W1": "#1d4ed8", "W2": "#be185d"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="two-chart")
    ap.add_argument("--geometry", default="out/two_chart.pkl")
    ap.add_argument("--v0", type=float, default=None)
    ap.add_argument("--grid", type=int, default=301)
    ap.add_argument("--out", default="docs/fig_two_chart.pdf")
    args = ap.parse_args()

    sp, obstacles, start_signs, _ = CASES[args.case]
    cfg = dataclasses.replace(Config(), scene=SceneParams(gap_open=True, obstacles=tuple(obstacles)))
    arm, p3, scene, surf = SrsArm(cfg.arm), Page3Params(), None, WeldSurface(sp)
    scene = Scene(cfg.arm, cfg.scene)
    v0 = p3.start_v if args.v0 is None else args.v0
    ds = find_doorset(SrsChart.for_surface(arm, surf, p3), p3.tube_radius)
    th0 = choose_start_theta(cfg, arm, surf, scene, start_signs, p3)

    g = pickle.load(open(args.geometry, "rb"))
    built = [w for w in g["walls"] if not w.get("reused_from")]
    names = {w["node"]: f"W{k + 1}" for k, w in enumerate(built)}
    start_pg = page_name(start_signs)
    # Second panel: the chart across the q6 transition (flip s6).
    pages = [start_pg, start_pg[:2] + ("-" if start_pg[2] == "+" else "+")]
    path = None
    if g.get("path_q") is not None:
        path = path_page_coords(arm, surf, np.asarray(g["path_q"]))

    U, T = np.meshgrid(np.linspace(0, 1, args.grid), np.linspace(-np.pi, np.pi, args.grid))
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    cmap = ListedColormap(["#ffffff", "#c7cdd4"])
    for k, (ax, pg) in enumerate(zip(axs, pages)):
        sg = tuple(1 if c == "+" else -1 for c in pg)
        code = classify_slice(cfg, arm, scene, surf, sg, U, T, v0)
        ax.pcolormesh(U, np.degrees(T), (code > 0).astype(int), cmap=cmap, vmin=-0.5, vmax=1.5,
                      shading="auto", rasterized=True)
        ax.axvline(1.0, color="#c1121f", lw=2.5)
        for w in built:
            if w["page"] != pg:
                continue
            nm = names[w["node"]]
            for a, b in slice_mesh(w["vertices"], w["simplices"], v0):
                ax.plot([a[0], b[0]], np.degrees([a[2], b[2]]), c=WALL[nm], lw=1.6)
        # The transition the proof split at (the one inside W1), and the other one.
        for d in ds.doors:
            pts = np.concatenate([cv.pts for cv in d.curves])
            near = pts[np.argmin(np.abs(pts[:, 1] - v0))]
            ax.plot(near[0], np.degrees(near[2]), "o", ms=5, mfc="#f59e0b", mec="k", mew=0.6)
        if path is not None:
            on = path["page"] == pg
            ax.plot(path["u"][on], np.degrees(path["theta"][on]), ".", ms=1.0, c="#047857",
                    zorder=4)
        if pg == start_pg and th0 is not None:
            ax.plot([p3.start_u], [np.degrees(th0)], "*", ms=12, mfc="#ffd60a", mec="k",
                    clip_on=False, zorder=5)
        title = r"$\mathcal{P}_{" + pg + "}$" + (" (start chart)" if pg == start_pg else "")
        ax.set_title(f"({'ab'[k]}) " + title)
        ax.set_xlim(0, 1)
        ax.set_ylim(-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlabel(r"$u$ (along the seam)")
    axs[0].set_ylabel(r"arm angle $\theta$ (deg)")

    # Annotations: the proof tree in two lines.
    d0 = min(ds.doors, key=lambda d: abs(np.concatenate([c.pts for c in d.curves])[:, 0].mean()
                                         - 0.2))
    p = np.concatenate([c.pts for c in d0.curves])
    p = p[np.argmin(np.abs(p[:, 1] - v0))]
    for ax in axs:
        ax.annotate(r"$d$", (p[0], np.degrees(p[2])), xytext=(p[0] + 0.07, np.degrees(p[2]) + 30),
                    fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.6))
        ax.text(0.985, 160, r"$\mathcal{G}$", color="#c1121f", ha="right", fontsize=10)
    if len(built) > 1:
        handles = [plt.Line2D([], [], c=WALL["W1"], lw=1.6, label=r"$W_1$: start $\nrightarrow"
                              r"\mathcal{G}$ (reused for $d\nrightarrow\mathcal{G}$)"),
                   plt.Line2D([], [], c=WALL["W2"], lw=1.6, label=r"$W_2$: $d\nrightarrow\mathcal{G}$")]
    else:
        handles = [plt.Line2D([], [], c=WALL["W1"], lw=1.6,
                              label=r"$W_1$: start $\nrightarrow\mathcal{G}$ on the start chart")]
    if path is not None:
        handles.append(plt.Line2D([], [], ls="", marker=".", c="#047857", ms=6,
                                  label="verified path (projected)"))
    handles += [plt.Line2D([], [], ls="", marker="o", mfc="#f59e0b", mec="k", ms=5,
                          label="transition"),
               plt.Line2D([], [], ls="", marker="*", mfc="#ffd60a", mec="k", ms=9, label="start"),
               matplotlib.patches.Patch(fc="#c7cdd4", label="invalid")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
               handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    fig.savefig(str(Path(args.out).with_suffix(".png")), dpi=200)
    print(f"[fig2c] saved {args.out}")


if __name__ == "__main__":
    main()
