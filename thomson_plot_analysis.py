#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot every fitted / derived parameter versus fiber number for one shot, using the files written by the
Bayesian Thomson-scattering script (fiber{N}_run{R}_summary.csv, *_chain.npz, *_priors_used.json).

Figures (one PNG each, saved in <shot output dir>/vs_fiber/):
  1. physical   : n_e, T_e, T_i,Ne, T_i,H/Xe, v_Ne, v_H, v_Xe, v_e, f_Ne
  2. derived    : log10 n_e, Z_Ne, Z_Xe, Ti/Te ratios, Ne-ion minus electron drift
  3. nuisance   : noise level + systematics (probe shift, dispersion, Voigt widths, Z scale)

Each point = posterior median, error bars = 68 % interval (asymmetric, from the percentiles).
  * hollow marker  -> that fiber's chain did NOT pass the convergence test
  * grey/colour band (optional) -> the prior box actually used for that fiber (CNN-narrowed / adapted)
  * nuisance panels show the nominal value (dashed) and the +/-1 sigma Gaussian prior (shaded)
A long-format table of everything plotted is also saved (all_fibers_summary.csv).

Usage:   python plot_params_vs_fiber.py            (uses the shot below)
         python plot_params_vs_fiber.py 7232       (override the shot from the command line)
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# ================================================================
#  USER INPUTS
# ================================================================
shot    = 7232
TS_ROOT = '/Users/orenyang/Documents/UCSD_Lab/cornell_bz_paper/TS_analysis'

# Sub-folders of  {TS_ROOT}/output/{shot}/  to read. Give several to overlay them
# (e.g. ["bayes", "bayes_cnn"] compares the full-prior and CNN-prior analyses).
SUBDIRS = ["bayes_cnn"]

RUN_IDS = None          # None = every run found;  or e.g. [1]  /  [1, 2]
FIBERS  = None          # None = every fiber found; or e.g. list(range(0, 19))

SHOW_PRIOR_BOX = True   # shade the prior box used for each fiber
SHOW_MAP       = False  # also plot the MAP value (small cross)
SHOW_PLOTS     = True   # False = only save PNGs (no windows)
DPI            = 200
# ================================================================
#  END OF USER INPUTS
# ================================================================

# nuisance priors, copied from the analysis script: (nominal, sigma)
NUISANCE_PRIOR = {
    "d_lambda_nm": (0.0, 0.02),
    "disp_scale":  (1.0, 0.015),
    "sigma_scale": (1.0, 0.20),
    "gamma_scale": (1.0, 0.20),
    "z_scale":     (1.0, 0.10),
}


def _ne(x):                      # log10 n[m^-3] -> n_e [1e18 cm^-3]
    return 10.0 ** x * 1e-6 / 1e18


# Each item: name in the summary csv, axis label, display scale, key in priors_used.json (+ transform).
PHYSICAL = [
    dict(name="n_e_1e18_cm3",    label=r"$n_e$ [$10^{18}$ cm$^{-3}$]", prior_key="log10_n", prior_fn=_ne),
    dict(name="T_e_0",           label=r"$T_e$ [eV]",                  prior_key="T_e_0"),
    dict(name="T_i_0",           label=r"$T_{i,Ne}$ [eV]",             prior_key="T_i_0"),
    dict(name="T_i_1",           label=r"$T_{i,H/Xe}$ [eV]",           prior_key="T_i_1"),
    dict(name="ion_speed_0",     label=r"$v_{Ne}$ [km/s]",             scale=1e-3, prior_key="ion_speed_0"),
    dict(name="ion_speed_1",     label=r"$v_{H}$ [km/s]",              scale=1e-3, prior_key="ion_speed_1"),
    dict(name="ion_speed_2",     label=r"$v_{Xe}$ [km/s]",             scale=1e-3, prior_key="ion_speed_2"),
    dict(name="electron_speed_0", label=r"$v_e$ [km/s]",               scale=1e-3, prior_key="electron_speed_0"),
    dict(name="ifract_0",        label=r"$f_{Ne}$",                    prior_key="ifract_0"),
]
DERIVED = [
    dict(name="log10_n",                   label=r"$\log_{10}\,n_e$ [m$^{-3}$]", prior_key="log10_n"),
    dict(name="Z_Ne",                      label=r"$Z_{Ne}$"),
    dict(name="Z_Xe",                      label=r"$Z_{Xe}$"),
    dict(name="Ti0_over_Te",               label=r"$T_{i,Ne}/T_e$"),
    dict(name="Ti1_over_Te",               label=r"$T_{i,H/Xe}/T_e$"),
    dict(name="ion_drift_Ne_minus_e_kms",  label=r"$v_{Ne}-v_e$ [km/s]"),
]
NUIS = [
    dict(name="log10_noise", label=r"$\log_{10}\,\sigma_{noise}$", prior_key="log10_noise"),
    dict(name="d_lambda_nm", label=r"$\Delta\lambda_{probe}$ [nm]", ref=NUISANCE_PRIOR["d_lambda_nm"]),
    dict(name="disp_scale",  label="disp. scale",                   ref=NUISANCE_PRIOR["disp_scale"]),
    dict(name="sigma_scale", label=r"$\sigma_{Voigt}$ scale",       ref=NUISANCE_PRIOR["sigma_scale"]),
    dict(name="gamma_scale", label=r"$\gamma_{Voigt}$ scale",       ref=NUISANCE_PRIOR["gamma_scale"]),
    dict(name="z_scale",     label=r"$Z$ scale",                    ref=NUISANCE_PRIOR["z_scale"]),
]
GROUPS = [("physical", "Physical parameters", PHYSICAL, 3),
          ("derived", "Derived quantities", DERIVED, 3),
          ("nuisance", "Noise and systematics (nuisance parameters)", NUIS, 3)]

_FILE_RE = re.compile(r"fiber(\d+)_run(\d+)_summary\.csv$")


# ----------------------------------------------------------------
# Loading
# ----------------------------------------------------------------
def load_all(shot_dir, subdirs, run_ids, fibers):
    """Returns (long DataFrame, priors dict {series: {fiber: {name: [lo, hi]}}}, ordered list of series labels)."""
    frames, priors, series_order = [], {}, []
    for sub in subdirs:
        folder = os.path.join(shot_dir, sub)
        files = sorted(glob.glob(os.path.join(folder, "fiber*_run*_summary.csv")))
        if not files:
            print(f"[warn] no summary files in {folder}")
            continue
        found = []
        for f in files:
            m = _FILE_RE.search(os.path.basename(f))
            if m is None:
                continue
            fib, run = int(m.group(1)), int(m.group(2))
            if (run_ids is not None and run not in run_ids) or (fibers is not None and fib not in fibers):
                continue
            found.append((fib, run, f))
        runs_here = sorted({r for _, r, _ in found})
        for fib, run, f in found:
            label = sub if (len(subdirs) > 1 and len(runs_here) == 1) else \
                (f"run {run}" if len(subdirs) == 1 else f"{sub}, run {run}")
            if label not in series_order:
                series_order.append(label)
            d = pd.read_csv(f)
            d["fiber"], d["series"] = fib, label
            prefix = f[:-len("_summary.csv")]
            d["converged"] = True
            npz = prefix + "_chain.npz"
            if os.path.exists(npz):
                try:
                    with np.load(npz) as z:
                        d["converged"] = bool(z["converged"])
                except Exception as e:
                    print(f"[warn] could not read {npz}: {e}")
            pj = prefix + "_priors_used.json"
            if os.path.exists(pj):
                try:
                    priors.setdefault(label, {})[fib] = json.load(open(pj))
                except Exception as e:
                    print(f"[warn] could not read {pj}: {e}")
            frames.append(d)
    if not frames:
        raise SystemExit("No summary files found - check shot / TS_ROOT / SUBDIRS.")
    long = pd.concat(frames, ignore_index=True)
    return long, priors, series_order


# ----------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------
def draw_panel(ax, it, long, series, priors, offsets, colors):
    name, scale = it["name"], it.get("scale", 1.0)
    ys, any_data = [], False
    for s in series:
        d = long[(long.series == s) & (long.parameter == name)].sort_values("fiber")
        if d.empty:
            continue
        any_data = True
        fib = d["fiber"].to_numpy(float)
        x = fib + offsets[s]
        y = d["median"].to_numpy(float) * scale
        lo = d["minus_68"].to_numpy(float) * scale
        hi = d["plus_68"].to_numpy(float) * scale
        c = colors[s]

        # prior box actually used
        pk = it.get("prior_key")
        if SHOW_PRIOR_BOX and pk is not None and s in priors:
            fn = it.get("prior_fn", lambda v: v)
            bx, blo, bhi = [], [], []
            for fb in fib:
                b = priors[s].get(int(fb), {}).get(pk)
                if b is not None:
                    bx.append(fb)
                    blo.append(fn(b[0]) * scale)
                    bhi.append(fn(b[1]) * scale)
            if bx:
                ax.fill_between(bx, blo, bhi, step="mid", color=c, alpha=0.10, lw=0, zorder=1)

        ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.0, capsize=2, zorder=2)
        face = [c if ok else "white" for ok in d["converged"]]
        ax.scatter(x, y, s=28, facecolors=face, edgecolors=c, linewidths=1.2, zorder=3)
        if SHOW_MAP and "MAP" in d and d["MAP"].notna().any():
            ax.scatter(x, d["MAP"].to_numpy(float) * scale, marker="x", s=18, color="k", lw=0.8, zorder=4)
        ys += [y - lo, y + hi]

    if not any_data:
        ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center", va="center", color="0.5")
        ax.set_ylabel(it["label"])
        return

    ref = it.get("ref")
    if ref is not None:                                     # nuisance: nominal value and +/-1 sigma prior
        ax.axhline(ref[0], color="k", ls="--", lw=0.8, zorder=0)
        ax.axhspan(ref[0] - ref[1], ref[0] + ref[1], color="0.5", alpha=0.12, lw=0, zorder=0)
        ys.append(np.array([ref[0]]))
    allv = np.concatenate(ys)
    allv = allv[np.isfinite(allv)]
    if allv.size:
        a, b = allv.min(), allv.max()
        pad = 0.1 * (b - a) if b > a else max(abs(a) * 0.1, 1e-3)
        ax.set_ylim(a - pad, b + pad)        # limits from the data only, so a wide prior box does not squash them
    ax.set_ylabel(it["label"])
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_group(tag, title, items, ncols, long, series, priors, out_prefix):
    if not long.parameter.isin([i["name"] for i in items]).any():
        print(f"[info] nothing to plot for '{tag}'")
        return
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.9 * nrows + 0.6), squeeze=False)
    cmap = plt.get_cmap("tab10")
    colors = {s: cmap(i % 10) for i, s in enumerate(series)}
    step = 0.16
    offsets = {s: (i - (len(series) - 1) / 2) * step for i, s in enumerate(series)} if len(series) > 1 \
        else {series[0]: 0.0}

    for k, ax in enumerate(axes.ravel()):
        if k >= len(items):
            ax.axis("off")
            continue
        draw_panel(ax, items[k], long, series, priors, offsets, colors)
        if k // ncols == nrows - 1 or k + ncols >= len(items):
            ax.set_xlabel("Fiber number")

    handles = [Line2D([], [], marker="o", ls="", color=colors[s], label=s) for s in series]
    if (~long["converged"]).any():
        handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", color="0.3",
                              label="not converged"))
    if SHOW_PRIOR_BOX and any(i.get("prior_key") for i in items):
        handles.append(Line2D([], [], marker="s", ls="", color="0.7", label="prior box used"))
    if len(handles) > 1 or (~long["converged"]).any():
        fig.legend(handles=handles, loc="upper right", fontsize=8, ncol=min(len(handles), 4))
    fig.suptitle(f"Shot {shot}: {title} vs fiber   (median, 68 % interval)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = f"{out_prefix}_{tag}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"saved {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def main():
    global shot
    if len(sys.argv) > 1:
        shot = int(sys.argv[1])
    if not SHOW_PLOTS:
        plt.switch_backend("Agg")

    shot_dir = f"{TS_ROOT}/output/{shot}"
    long, priors, series = load_all(shot_dir, SUBDIRS, RUN_IDS, FIBERS)
    out_dir = os.path.join(shot_dir, "vs_fiber")
    os.makedirs(out_dir, exist_ok=True)
    out_prefix = os.path.join(out_dir, f"shot{shot}_" + "+".join(SUBDIRS))

    fibers = sorted(long.fiber.unique())
    print(f"shot {shot}: {len(fibers)} fibers {fibers}; series: {series}")
    n_bad = long[~long.converged].drop_duplicates(["series", "fiber"])
    if len(n_bad):
        print("[warn] not converged: " + ", ".join(f"fiber {r.fiber} ({r.series})" for r in n_bad.itertuples()))

    keep = ["series", "fiber", "parameter", "median", "minus_68", "plus_68", "mean", "std", "MAP", "converged"]
    long[[c for c in keep if c in long.columns]].sort_values(["series", "fiber", "parameter"]).to_csv(
        os.path.join(out_dir, "all_fibers_summary.csv"), index=False)

    for tag, title, items, ncols in GROUPS:
        plot_group(tag, title, items, ncols, long, series, priors, out_prefix)


if __name__ == "__main__":
    main()
