"""Paper figures for the fitted model: re-simulates best_params.json (or the checkpoint of a running fit)."""
import os
import re
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.integrate import solve_ivp

from camp_model import (camp_model, rate_constants, Params, literature_params, literature_ic,
                                         base, bound, pde_forms, long_isoforms, all_isoforms)

# Settings
# True: figures from the fit in the paper (paper_results/), no fitting needed.
# False: figures from your own fit (results/, written by fit_model.py).
use_paper_results = True
run_dir = "paper_results" if use_paper_results else "results"
figure_dir = os.path.join("results", "figures")
gebr_dose = 3.0
show_t0_anchor = True      # open (0, 1) point on the fit figure; plotting only
knockdown_mode = "adapted"  # "adapted": re-equilibrate under vehicle after removal; "acute": remove at t = 0
ko_eq_max_time = 20000.0   # cap for re-equilibrating a knockout (min)
t_90 = np.linspace(0.0, 90.0, 500)
t_360 = np.linspace(0.0, 360.0, 600)

idx_camp, idx_erk_dimer, idx_pka_cat1, idx_inhib, idx_creb, idx_pcreb = 0, 8, 13, 86, 80, 81
pka_p_pde4d = [base[i] + 2 for i in long_isoforms]
erk_p_pde4d = [base[i] + 1 for i in all_isoforms]
display_order = sorted(all_isoforms, key=lambda s: int(s[1:]))
# groups, including the two that keep PDE4D5
isoform_groups = {"All Supershort": ["D6", "D2"], "All Short": ["D1"],
                  "All Long except D5": ["D7", "D4", "D3", "D8", "D9"],
                  "All Long": ["D7", "D4", "D5", "D3", "D8", "D9"],
                  "All PDE4D except D5": [i for i in all_isoforms if i != "D5"],
                  "All PDE4D": list(all_isoforms)}
state_names = {0: "cAMP", 1: "AMP", 8: "ERK dimer", 9: "C1", 13: "PKA_cat1", 80: "CREB", 81: "pCREB", 86: "Gebr-32a"}

# calibration data (3 µM, fold vs DMSO), as in fit_model.py
elisa_t = np.array([5.0, 15.0, 30.0, 60.0])
elisa_fold = np.array([1.440, 2.124, 4.632, 1.586])
pcreb_t = np.array([15.0, 30.0, 60.0])
pcreb_fold = np.array([1.689, 1.415, 1.138])
camp_amplitude = float(np.max(np.abs(elisa_fold - 1.0)))
pcreb_amplitude = float(np.max(np.abs(pcreb_fold - 1.0)))

# The fitted model
# same parameterisation, starting state and equilibration as fit_model.py
# Gebr-32a IC50 from Ricciarelli et al. 2017; D4, D6, D8 and D9 take the mean of the measured five
isoform_ic50 = {"D1": 4.97, "D2": 2.89, "D3": 2.43, "D4": 2.922, "D5": 3.18,
                "D6": 2.922, "D7": 1.14, "D8": 2.922, "D9": 2.922}
gebr_km = 1000.0  # far above the doses used, so binding is linear in concentration


def build_rates(fv):
    """Rate constants for one set of the 25 fitted values (fv); everything else
    stays at its literature value."""
    p = Params()
    vars(p).update(literature_params)
    ov = {"k_on_C1": fv["k_on_C1"], "k_deg_C1": fv["k_deg_C1"], "k_deg_1": fv["k_deg_1"],
          "k_on_PKA": fv["k_on_PKA"], "k_off_PKA": fv["k_off_PKA"], "k_m_PKA": fv["k_m_PKA"],
          "AMP_BASAL": fv["AMP_BASAL"],
          "k_creb_PKA": fv["k_creb_PKA"], "k_creb_ERK": fv["k_creb_ERK"], "k_creb_d": fv["k_creb_d"],
          "Ki_A_inhibitor": 0.0, "Ki_B_inhibitor": 0.0}  # Gebr-32a does not bind PDE4A/B
    for iso in all_isoforms:
        ov[f"k_c_ERK_{iso}"] = fv["k_c_ERK"]
    for iso in long_isoforms:  # same PKA rates for every long isoform, no dual phosphorylation
        ov[f"k_c_PKA_{iso}"] = fv["k_c_PKA"]
        ov[f"K_m_PKA_{iso}"] = fv["Km_PKA_PDE"]
        ov[f"k_c_ERK_PKA_{iso}"] = 0.0
        ov[f"k_c_PKA_ERK_{iso}"] = 0.0
        ov[f"kcat_{iso}_PKA"] = getattr(p, f"kcat_{iso}") * fv["PDE_PKA_kcat_mult"]
    for iso, s, _, _ in pde_forms:  # isoform identity enters only through the IC50
        ov[f"Ki_{iso}{s}_inhibitor"] = gebr_km * fv["k_off_GEBR"] / (isoform_ic50[iso] * fv["IC50_scale"])
        ov[f"Km_{iso}{s}_inhibitor"] = gebr_km
        ov[f"k_{iso}_deg_inhibitor{s}"] = fv["k_off_GEBR"]
    for k, v in ov.items():
        setattr(p, k, v)

    # ERK cascade
    for iso in all_isoforms:
        setattr(p, f"k_deg_ERK_{iso}", getattr(p, f"k_deg_ERK_{iso}") * fv["k_deg_ERK_mult"])
        setattr(p, f"K_m_deg_ERK_{iso}", fv["Km_dephospho_ERK"])
        setattr(p, f"K_m_ERK_{iso}", fv["Km_ERK_PDE"])
    for iso in long_isoforms:
        setattr(p, f"k_deg_PKA_{iso}", getattr(p, f"k_deg_PKA_{iso}") * fv["k_deg_PKA_mult"])
        setattr(p, f"K_m_deg_PKA_{iso}", fv["Km_dephospho_PKA"])
    for name in ("k_on_dimer", "k_off_dimer", "k_on_ERK", "k_off_ERK"):
        setattr(p, name, fv[name])
    return rate_constants(p)


def initial_state(frac, knockout=()):
    """Literature initial conditions with PDE4D scaled to `frac` of the PDE pool (1.0)
    and PDE4A/B to the rest; `knockout` empties every state of the listed isoforms."""
    y = literature_ic.copy()
    y[86] = 0.0
    free_pde4d = [base[iso] for iso in all_isoforms]
    y[free_pde4d] *= frac / y[free_pde4d].sum()
    y[[82, 84]] *= (1.0 - frac) / (y[82] + y[84])
    for iso in knockout:
        y[base[iso]:base[iso] + 4] = 0.0
        n_bound = 4 if iso in long_isoforms else 2
        y[bound[iso]:bound[iso] + n_bound] = 0.0
    return y


# vehicle steady state before treatment: 1000-min chunks until no state changes by more
# than eq_tol (relative), at most eq_max_time
eq_chunk, eq_tol, eq_floor, eq_max_time = 1000.0, 1e-4, 1e-6, 4000.0
solver_kw = dict(method="LSODA", rtol=1e-6, atol=1e-9)


def steady_state(r, y):
    """Returns (state, time, converged, trace), or None if the solver fails."""
    t_eq, trace = 0.0, []
    while t_eq < eq_max_time:
        sol = solve_ivp(camp_model, (0.0, eq_chunk), y, args=(r,), t_eval=[eq_chunk], **solver_kw)
        if not sol.success:
            return None
        y_new = sol.y[:, -1]
        change = float(np.max(np.abs(y_new - y) / (np.abs(y) + eq_floor)))
        y = y_new
        t_eq += eq_chunk
        trace.append((t_eq, change))
        if change < eq_tol:
            return y, t_eq, True, trace
    return y, t_eq, False, trace


# Plot style
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14, "axes.labelsize": 15, "axes.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12, "legend.frameon": False,
    "figure.dpi": 120, "savefig.dpi": 350, "savefig.bbox": "tight",
    "lines.linewidth": 2.0, "errorbar.capsize": 3,
})
camp_color, pcreb_color, data_color = "#1a5b8c", "#a6192e", "#111111"
gebr_color, vehicle_color, rail_color = "#1a1a1a", "#8c8c8c", "#c0392b"
iso_colors = {"D7": "#264653", "D4": "#2a9d8f", "D5": "#457b9d", "D3": "#1d3557", "D8": "#6a4c93",
              "D9": "#3a86ff", "D1": "#e76f51", "D2": "#f4a261", "D6": "#e63946"}
group_colors = {"All Supershort": "#f2c6b4", "All Short": "#e9967a", "All Long except D5": "#8ecae6",
                "All Long": "#e76f51", "All PDE4D except D5": "#457b9d", "All PDE4D": "#a6192e"}

dose_order = ["DMSO", "0.1μM", "1μM", "3μM"]
elisa_dose_colors = dict(zip(dose_order, ["#595959"] + list(plt.cm.Blues(np.linspace(0.45, 0.95, 3)))))
wb_dose_colors = dict(zip(dose_order, ["#595959"] + list(plt.cm.Reds(np.linspace(0.45, 0.95, 3)))))

# GraphPad statistics: times, mean fold vs DMSO, SEM, AUC ratio, 95% CI, p vs DMSO
graphpad = {
    "elisa": {
        "DMSO": ([5, 15, 30, 60], [1.00, 1.00, 1.00, 1.00], [0.265, 0.110, 0.155, 0.105], 1.00, None, None, None),
        "0.1μM": ([5, 15, 30, 60], [1.198, 2.283, 2.575, 1.124], [0.324, 0.594, 1.210, 0.162], 6.020, -6.068, 0.02829, 0.0523),
        "1μM": ([5, 15, 30, 60], [1.105, 1.049, 2.759, 1.081], [0.148, 0.084, 0.263, 0.385], 4.901, -4.949, 1.147, 0.2688),
        "3μM": ([5, 15, 30, 60], [1.440, 2.124, 4.632, 1.586], [0.227, 1.084, 1.426, 0.174], 8.628, -8.316, -2.220, 0.0016),
    },
    "wb": {
        "DMSO": ([15, 30, 60], [1.00, 1.00, 1.00], [0.043, 0.060, 0.053], 1.00, None, None, None),
        "0.1μM": ([15, 30, 60], [2.023, 1.064, 1.497], [0.665, 0.048, 0.173], 4.336, -2.095, -0.5775, 0.007),
        "1μM": ([15, 30, 60], [1.461, 0.9951, 1.009], [0.128, 0.044, 0.081], 3.461, -1.221, 0.2958, 0.3062),
        "3μM": ([15, 30, 60], [1.689, 1.415, 1.138], [0.208, 0.106, 0.081], 4.173, -1.932, -0.4145, 0.0023),
    },
}


# time points that differ significantly from DMSO (two-way mixed-effects model, Dunnett's test, GraphPad);
# marked with an asterisk above the error bar in the colour of the dose
timepoint_sig = {
    "elisa": {"3μM": [30]},
    "wb": {"1μM": [15, 30], "3μM": [15]},
}


def _log_label(v, pos=None):
    """Plain numbers from 0.001 to 1000, powers of ten outside that range."""
    if v <= 0:
        return ""
    if 1e-3 <= v < 1e4:
        return f"{v:g}"
    e = np.log10(v)
    return rf"$10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-6 else ""


def log_axis(ax, axis="y"):
    """Readable tick labels on a log axis (no '0.00' or '1e6' offset labels). Call after
    the axis limits are final. Minor ticks are labelled only when the axis spans less
    than one decade."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    a.set_major_formatter(FuncFormatter(_log_label))
    if lo > 0 and hi / lo < 10:
        a.set_minor_formatter(FuncFormatter(lambda v, pos=None: f"{v:.3g}"))
    else:
        a.set_minor_formatter(NullFormatter())


def label_panels(axes, letters, x=-0.16):
    for ax, letter in zip(np.ravel(axes), letters):
        ax.text(x, 1.10, letter, transform=ax.transAxes, fontsize=20, fontweight="bold", va="top", ha="left")


# file name for each figure, after its number in the paper
figure_numbers = {
    "Fit_Data_And_Model": "Figure_2",
    "Mechanism_cAMP_Decline": "Figure_3",
    "Isoform_Knockdown_GEBR": "Figure_4",
    "Group_Knockout_GEBR": "Figure_5",
    "Optimiser_Convergence": "Figure_S3",
    "Fit_Literature_vs_Fitted": "Figure_S4",
    "Fitted_Parameters_vs_Literature": "Figure_S5",
    "Equilibration_And_Normalisation_Check": "Figure_S6",
    "Vehicle_Check_Raw_cAMP": "Figure_S7",
    "Isoform_Knockdown_Vehicle": "Figure_S8",
    "Isoform_Knockdown_GEBR_without_D5": "Figure_S9",
    "Group_Knockout_Vehicle": "Figure_S10",
    "Raw_Trajectories_6h": "Figure_S11",
    "Inhibition_vs_Removal": "Figure_S12",
}


def save_fig(fig, stem):
    path = os.path.join(figure_dir, f"{figure_numbers.get(stem, stem)}.png")
    fig.savefig(path)
    print(f"  wrote {path}")
    plt.close(fig)


def plot_t0_anchor(ax, label="t = 0 (fold = 1"):
    # not a measurement: the fold is 1 at the moment of treatment
    ax.scatter([0.0], [1.0], s=45, facecolors="white", edgecolors=data_color, linewidths=1.4, zorder=6, label=label)


def plot_3um_data(ax, times, values, readout):
    sem = dict(zip(graphpad[readout]["3μM"][0], graphpad[readout]["3μM"][2]))
    ax.errorbar(times, values, yerr=[sem[t] for t in times], fmt="o", ms=6, color=data_color,
                elinewidth=1.2, capsize=3, zorder=5, label="Data (3 µM)")


def plot_dose_response(ax, readout, colors, ylabel):
    ax.axhline(1.0, color="0.6", ls="--", lw=1, zorder=0)
    for cond in dose_order:
        times, means, sems = graphpad[readout][cond][:3]
        start = ([0.0], [1.0]) if show_t0_anchor else ([], [])
        ax.plot(start[0] + times, start[1] + means, color=colors[cond], lw=1.8)
        ax.errorbar(times, means, yerr=sems, fmt="o", ms=5, capsize=3, color=colors[cond], label=cond)
        for t in timepoint_sig[readout].get(cond, []):
            k = times.index(t)
            dx = {"0.1μM": -9, "1μM": -9, "3μM": 9}[cond]  # side by side when two doses share a time point
            ax.annotate("*", (t, means[k] + sems[k]), textcoords="offset points", xytext=(dx, 2),
                        ha="center", va="bottom", fontsize=18, fontweight="bold", color=colors[cond])
    if show_t0_anchor:
        plot_t0_anchor(ax, label="t = 0")
    ax.set(xlabel="Time (min)", ylabel=ylabel)
    ax.legend(title="Gebr-32a")


def species(sol, idx):
    return sol.y[np.atleast_1d(idx), :].sum(0)


ko_cache = {}


def knockout_start(knockout):
    """WT steady state with the isoforms removed, run under vehicle until nothing but AMP
    (which only accumulates) changes by more than eq_tol per chunk, at most ko_eq_max_time.
    Returns (state, time, converged); cached per knockout."""
    key = tuple(sorted(knockout))
    if key in ko_cache:
        return ko_cache[key]
    y = y_ss.copy()
    for iso in knockout:
        y[base[iso]:base[iso] + 4] = 0.0
        y[bound[iso]:bound[iso] + (4 if iso in long_isoforms else 2)] = 0.0
    if knockdown_mode != "adapted":
        ko_cache[key] = (y, 0.0, True)
        return ko_cache[key]
    t_eq, converged = 0.0, False
    while t_eq < ko_eq_max_time:
        sol = solve_ivp(camp_model, (0.0, eq_chunk), y, args=(r,), t_eval=[eq_chunk], **solver_kw)
        if not sol.success:
            break
        change = np.abs(sol.y[:, -1] - y) / (np.abs(y) + eq_floor)
        change[1] = 0.0  # AMP
        y, t_eq = sol.y[:, -1], t_eq + eq_chunk
        if change.max() < eq_tol:
            converged = True
            break
    print(f"      re-equilibrated without {'+'.join(key)}: {t_eq:.0f} min, "
          f"{'steady' if converged else 'NO steady state'}, cAMP {y[idx_camp]:.3g} uM (WT {y_ss[idx_camp]:.3g})")
    ko_cache[key] = (y, t_eq, converged)
    return ko_cache[key]


def run(t_eval, dose=gebr_dose, knockout=()):
    """Gebr-32a (or vehicle) and vehicle arms from the vehicle steady state (of the knockout)."""
    y_start, _, steady = knockout_start(knockout) if knockout else (y_ss, 0.0, True)
    arms = {}
    for arm, d in (("gebr", dose), ("veh", 0.0)):
        y0 = y_start.copy()
        y0[idx_inhib] = d
        arms[arm] = solve_ivp(camp_model, (0.0, float(t_eval[-1])), y0, args=(r,), t_eval=t_eval, **solver_kw)
    sol, veh = arms["gebr"], arms["veh"]
    out = dict(sol=sol, veh=veh, camp=sol.y[idx_camp], camp_v=veh.y[idx_camp],
               pcreb=sol.y[idx_pcreb] / sol.y[idx_creb], pcreb_v=veh.y[idx_pcreb] / veh.y[idx_creb])
    out["camp_fold"] = out["camp"] / out["camp_v"]
    out["pcreb_fold"] = out["pcreb"] / out["pcreb_v"]
    out["steady"] = steady
    return out


readouts = [("camp", "cAMP (µM)"), ("pcreb", "pCREB/CREB"), ("pka", "PKA_cat1 (µM)"), ("erk", "ERK dimer (µM)")]


def levels(y):
    """cAMP, pCREB/CREB, PKA_cat1 and ERK dimer from a state vector or a solution array."""
    return dict(camp=y[idx_camp], pcreb=y[idx_pcreb] / y[idx_creb], pka=y[idx_pka_cat1], erk=y[idx_erk_dimer])


def knockout_numbers(t_eval, dose, knockout=()):
    """Steady state before treatment, and with Gebr-32a the peak and peak / steady state."""
    out = run(t_eval, dose, knockout)
    ss = {k: float(v) for k, v in levels(out["sol"].y[:, 0]).items()}
    if dose == 0:
        return dict(ss=ss, steady=out["steady"], out=out)
    peak = {k: float(np.max(v)) for k, v in levels(out["sol"].y).items()}
    return dict(ss=ss, peak=peak, peak_over_ss={k: peak[k] / ss[k] for k in ss}, steady=out["steady"], out=out)


def bar_panel(ax, labels, vals, ylab, ref, ref_label, log_scale=False, value_fmt="{:.3g}", colors=None, steady=None,
              tick_labels=None):
    # one grey for every bar unless colours are given (groups);
    # hatched: knockout without a steady state (value at the end of re-equilibration)
    vals = np.asarray(vals, float)
    if colors is None:
        colors = ["#8c8c8c"] * len(vals)
    bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(tick_labels if tick_labels is not None else labels)
    if steady is not None and not all(steady):
        for b, ok in zip(bars, steady):
            if not ok:
                b.set_hatch("///")
        ax.bar([0], [0], color="white", edgecolor="black", hatch="///", label="no steady state")
    ax.axhline(ref, color="black", ls="--", lw=1.6, label=ref_label)
    ymax = float(np.nanmax(np.append(vals, ref)))
    positive = np.append(vals, ref)[np.append(vals, ref) > 0]
    # values spanning more than 100-fold (e.g. a knockout without a steady state) on a log axis
    if not log_scale and positive.size and positive.max() / positive.min() > 100:
        log_scale = True
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(bottom=float(positive.min()) * 0.3, top=ymax * 3.0)
        log_axis(ax)
    else:
        ax.set_ylim(top=ymax * 1.2)
    ax.set_ylabel(ylab)
    # legend above the axes (right-aligned, clear of the panel letter) so it never covers bars
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2,
              handlelength=1.6, columnspacing=1.0)


def knockout_bars(axes_rows, labels, wt, ko, dose, colors=None, log_camp=False, tick_labels=None):
    """Vehicle: one row of steady state / WT steady state. Gebr-32a: per readout, the raw
    peak and the peak divided by the knockout's own steady state."""
    steady = [ko[n]["steady"] for n in labels]
    for row, (key, name) in zip(axes_rows, readouts):
        log = log_camp and key == "camp"
        if dose == 0:
            bar_panel(row, labels, [ko[n]["ss"][key] / wt["ss"][key] for n in labels],
                      f"{name.split(' (')[0]} steady state\n(relative to WT)", 1.0,
                      "WT", log_scale=log, colors=colors, steady=steady, tick_labels=tick_labels)
        else:
            bar_panel(row[0], labels, [ko[n]["peak"][key] for n in labels], f"{name}\npeak with Gebr-32a",
                      wt["peak"][key], "WT", log_scale=log, colors=colors, steady=steady, tick_labels=tick_labels)
            bar_panel(row[1], labels, [ko[n]["peak_over_ss"][key] for n in labels],
                      f"{name.split(' (')[0]}\npeak / own steady state", wt["peak_over_ss"][key],
                      "WT", colors=colors, steady=steady, tick_labels=tick_labels)


def knockout_summary(wt, ko, dose):
    keep = ("ss", "steady") if dose == 0 else ("ss", "peak", "peak_over_ss", "steady")
    return dict(mode=knockdown_mode, wt={k: wt[k] for k in keep if k != "steady"},
                knockouts={n: {k: v[k] for k in keep} for n, v in ko.items()})


def knockdown_figure(dose, stem, condition):
    """Single-isoform knockdowns, each re-equilibrated under vehicle first."""
    wt = knockout_numbers(t_90, dose)
    ko = {iso: knockout_numbers(t_90, dose, [iso]) for iso in display_order}
    for iso in display_order:
        msg = ", ".join(f"{k} {ko[iso]['ss'][k] / wt['ss'][k]:.4f}" for k in wt["ss"])
        if dose:
            msg += " | peak/ss " + ", ".join(f"{k} {ko[iso]['peak_over_ss'][k]:.3f}" for k in wt["ss"])
        print(f"    [{condition}] {iso}: steady state x WT {msg}")
    if dose == 0:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        rows = list(axes.flat)
    else:
        fig, axes = plt.subplots(4, 2, figsize=(13, 19))
        rows = list(axes)
    knockout_bars(rows, display_order, wt, ko, dose)
    for ax in np.ravel(axes):
        ax.set_xlabel("Isoform knocked down")
    label_panels(axes, "ABCDEFGH")
    fig.tight_layout()
    save_fig(fig, stem)
    summary[f"knockdown_{condition}"] = knockout_summary(wt, ko, dose)


group_ticks = {"All Supershort": "Super-\nshort", "All Short": "Short",
               "All Long except D5": "Long\nexcl. D5", "All Long": "Long",
               "All PDE4D except D5": "PDE4D\nexcl. D5", "All PDE4D": "All\nPDE4D"}
group_legend = {"All Supershort": "KO supershort", "All Short": "KO short",
                "All Long except D5": "KO long excl. D5", "All Long": "KO long",
                "All PDE4D except D5": "KO PDE4D excl. D5", "All PDE4D": "KO all PDE4D"}
group_style = {"font.size": 17, "axes.labelsize": 18, "xtick.labelsize": 13, "ytick.labelsize": 15,
               "legend.fontsize": 14}


def group_knockout_figure(dose, stem, condition, groups=isoform_groups, colors=group_colors):
    wt = knockout_numbers(t_360, dose)
    ko = {name: knockout_numbers(t_360, dose, isoforms) for name, isoforms in groups.items()}
    for name in groups:
        msg = ", ".join(f"{k} {ko[name]['ss'][k] / wt['ss'][k]:.3g}" for k in wt["ss"])
        if dose:
            msg += " | peak/ss " + ", ".join(f"{k} {ko[name]['peak_over_ss'][k]:.3g}" for k in wt["ss"])
        print(f"    [{condition}] {name}: steady state x WT {msg}")
    labels, cols = list(groups), [colors[g] for g in groups]
    ticks = [group_ticks.get(g, g) for g in labels]
    with plt.rc_context(group_style):
        if dose == 0:
            fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
            knockout_bars(list(axes.flat), labels, wt, ko, dose, cols, log_camp=True, tick_labels=ticks)
            letters = "ABCD"
        else:
            # time courses on top, then raw peak and peak / steady state for each readout
            fig, axes = plt.subplots(5, 2, figsize=(13, 22))
            for ax, key, ylab, log in [(axes[0, 0], "camp", "cAMP (µM)", True),
                                       (axes[0, 1], "pcreb", "pCREB/CREB", False)]:
                ax.plot(t_360, wt["out"][key], color=gebr_color, lw=2.6, label="WT")
                for name in groups:
                    ax.plot(t_360, ko[name]["out"][key], color=colors[name], lw=2.2,
                            label=group_legend.get(name, name))
                if log:
                    ax.set_yscale("log")
                    log_axis(ax)
                ax.set(xlabel="Time (min)", ylabel=ylab)
            # one legend for both panels (same colours), above the top row so it covers no lines
            h, l = axes[0, 0].get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
            knockout_bars(list(axes[1:]), labels, wt, ko, dose, cols, log_camp=True, tick_labels=ticks)
            letters = "ABCDEFGHIJ"
        for ax in np.ravel(axes)[(0 if dose == 0 else 2):]:
            ax.tick_params(axis="x", labelrotation=0)
        for ax in np.ravel(axes)[-2:]:
            ax.set_xlabel("Isoform group removed (KO)")
        label_panels(axes, letters, x=-0.26)    # clear of the two-line axis labels
        fig.tight_layout(h_pad=2.5, w_pad=4.0)
        save_fig(fig, stem)
    summary[f"group_knockout_{condition}"] = knockout_summary(wt, ko, dose)


# Load the fit and the wild-type steady state
params_path = os.path.join(run_dir, "best_params.json")
source = "final"
if not os.path.exists(params_path):
    params_path, source = os.path.join(run_dir, "checkpoint.json"), "checkpoint"
with open(params_path) as f:
    raw = json.load(f)
# run information is stored under "_" keys; older fits wrote them in capitals
raw = {(k.lower() if k.startswith("_") else k): v for k, v in raw.items()}
if "_lit_default" in raw:
    raw.setdefault("_start", raw["_lit_default"])
params = {k: v for k, v in raw.items() if not k.startswith("_")}
frac = raw.get("_frac_pde4d", 0.24)
camp_weight = raw.get("_camp_weight", 1.0)
os.makedirs(figure_dir, exist_ok=True)
print(f"Figures from {params_path} ({source}), frac {frac:.2f}, cAMP weight {camp_weight:g} -> {figure_dir}\n")

r = build_rates(params)
y_ss, eq_time, eq_ok, eq_trace = steady_state(r, initial_state(frac))
summary = {"source": source, "frac": frac, "camp_weight": camp_weight,
           "equilibration": dict(t_min=eq_time, converged=eq_ok)}

# which states are still moving after equilibration (one more chunk)
y_next = solve_ivp(camp_model, (0.0, eq_chunk), y_ss, args=(r,), t_eval=[eq_chunk], **solver_kw).y[:, -1]
rel = np.abs(y_next - y_ss) / (np.abs(y_ss) + eq_floor)
print(f"Equilibration {'converged' if eq_ok else 'stopped at the cap'} at {eq_time:.0f} min; still moving:")
for i in np.argsort(rel)[::-1][:5]:
    print(f"  state {i:>2} ({state_names.get(int(i), '')}): relative change {rel[i]:.3g} per {eq_chunk:g} min")
print()

# Figure 2: dose-response data and the calibrated model
print("Fit: data and model...")
fit_out = run(t_90)
fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
plot_dose_response(axes[0, 0], "elisa", elisa_dose_colors, "cAMP fold (vs DMSO)")
plot_dose_response(axes[0, 1], "wb", wb_dose_colors, "pCREB/CREB fold (vs DMSO)")
for ax, key, color, t_d, y_d, readout, ylabel in [
        (axes[1, 0], "camp_fold", camp_color, elisa_t, elisa_fold, "elisa", "cAMP fold (vs vehicle)"),
        (axes[1, 1], "pcreb_fold", pcreb_color, pcreb_t, pcreb_fold, "wb", "pCREB/CREB fold (vs vehicle)")]:
    ax.axhline(1.0, color="0.6", ls=":", lw=1.2, zorder=0)
    ax.plot(t_90, fit_out[key], color=color, label="Model, 3 µM Gebr-32a")
    plot_3um_data(ax, t_d, y_d, readout)
    if show_t0_anchor:
        plot_t0_anchor(ax)
    ax.set(xlabel="Time (min)", ylabel=ylabel)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.45 * (hi - lo))  # room for the legend above the data
    ax.legend(loc="upper right")
    model_at = np.interp(t_d, t_90, fit_out[key])
    summary[f"fit_{key}"] = [dict(t=float(t), model=float(m), data=float(d)) for t, m, d in zip(t_d, model_at, y_d)]
    i_pk = int(np.argmax(fit_out[key]))
    summary[f"peak_{key}"] = dict(value=float(fit_out[key][i_pk]), t=float(t_90[i_pk]))
label_panels(axes, "ABCD")
fig.tight_layout()
save_fig(fig, "Fit_Data_And_Model")

# literature defaults against the fitted values, 3 µM data with SEM (as fit_quality.png of the fit script)
lit_values = raw.get("_start")
if lit_values:
    print("Fit: literature defaults vs fitted...")
    r_lit = build_rates(lit_values)
    y_lit_ss = steady_state(r_lit, initial_state(frac))[0]
    lit_fold = {}
    for key, idx in (("camp_fold", "camp"), ("pcreb_fold", "pcreb")):
        arms = {}
        for arm, d in (("gebr", gebr_dose), ("veh", 0.0)):
            y0 = y_lit_ss.copy()
            y0[idx_inhib] = d
            sol = solve_ivp(camp_model, (0.0, float(t_90[-1])), y0, args=(r_lit,), t_eval=t_90, **solver_kw)
            arms[arm] = sol.y[idx_camp] if idx == "camp" else sol.y[idx_pcreb] / sol.y[idx_creb]
        lit_fold[key] = arms["gebr"] / arms["veh"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, color, t_d, y_d, readout, ylabel in [
            (axes[0], "camp_fold", camp_color, elisa_t, elisa_fold, "elisa", "cAMP fold (vs vehicle)"),
            (axes[1], "pcreb_fold", pcreb_color, pcreb_t, pcreb_fold, "wb", "pCREB/CREB fold (vs vehicle)")]:
        ax.axhline(1.0, color="0.6", ls=":", lw=1.2, zorder=0)
        ax.plot(t_90, fit_out[key], color=color, label="Fitted")
        plot_3um_data(ax, t_d, y_d, readout)
        ax.set(xlabel="Time (min)", ylabel=ylabel)
        ax.legend()
    label_panels(axes, "AB")
    fig.tight_layout()
    save_fig(fig, "Fit_Literature_vs_Fitted")

# Raw trajectories, 3 µM Gebr-32a and vehicle, 0-6 h
print("Raw trajectories, 6 h...")
gebr_bound_pde4d = [bound[i] + j for i in all_isoforms for j in range(4 if i in long_isoforms else 2)]
long_out = run(t_360)
panels = [("cAMP (µM)", idx_camp), ("pCREB/CREB", "ratio"), ("CREB (µM)", idx_creb),
          ("PKA_cat1 (µM)", idx_pka_cat1), ("C1, cAMP-bound PKA (µM)", 9), ("Epac_ON (µM)", 3),
          ("RAP1-GTP (µM)", 5), ("ERK dimer (µM)", idx_erk_dimer), ("PKA-P PDE4D, total (µM)", pka_p_pde4d),
          ("ERK-P PDE4D, total (µM)", erk_p_pde4d), ("Gebr-32a-bound PDE4D, total (µM)", gebr_bound_pde4d),
          ("Free Gebr-32a (µM)", idx_inhib)]
fig, axes = plt.subplots(4, 3, figsize=(14, 14), sharex=True)
for ax, (label, idx) in zip(axes.flat, panels):
    for sol, color, ls, name in [(long_out["sol"], gebr_color, "-", "3 µM Gebr-32a"),
                                 (long_out["veh"], vehicle_color, "--", "Vehicle")]:
        y = sol.y[idx_pcreb] / sol.y[idx_creb] if idx == "ratio" else species(sol, idx)
        ax.plot(t_360, y, color=color, ls=ls, lw=2.2 if ls == "-" else 1.8, label=name)
    ax.axvline(90, color=pcreb_color, ls=":", lw=1.2, label="end of data window (90 min)")
    ax.set(ylabel=label)
for ax in axes[-1]:
    ax.set(xlabel="Time (min)")
axes[0, 0].legend()
label_panels(axes, "ABCDEFGHIJKL")
fig.tight_layout()
save_fig(fig, "Raw_Trajectories_6h")
summary["raw_trajectories_6h"] = {label: dict(
    gebr_start=float((long_out["sol"].y[idx_pcreb] / long_out["sol"].y[idx_creb])[0] if idx == "ratio" else species(long_out["sol"], idx)[0]),
    gebr_peak=float(np.max(long_out["sol"].y[idx_pcreb] / long_out["sol"].y[idx_creb] if idx == "ratio" else species(long_out["sol"], idx))),
    gebr_end=float((long_out["sol"].y[idx_pcreb] / long_out["sol"].y[idx_creb])[-1] if idx == "ratio" else species(long_out["sol"], idx)[-1]))
    for label, idx in panels}

# Knockdowns
print("Isoform knockdown, 3 µM Gebr-32a...")
knockdown_figure(gebr_dose, "Isoform_Knockdown_GEBR", "gebr")
print("Isoform knockdown, vehicle...")
knockdown_figure(0.0, "Isoform_Knockdown_Vehicle", "vehicle")
print("Group knockout, vehicle...")
group_knockout_figure(0.0, "Group_Knockout_Vehicle", "vehicle")
print("Group knockout, 3 µM Gebr-32a...")
group_knockout_figure(gebr_dose, "Group_Knockout_GEBR", "gebr")

# check: raw cAMP without Gebr-32a, from each (re-equilibrated) steady state, should stay flat
print("Vehicle check: raw cAMP without Gebr-32a...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
drift = {}
for ax, cases, colors, title in [
        (axes[0], {iso: [iso] for iso in display_order}, iso_colors, "Single-isoform knockdowns"),
        (axes[1], isoform_groups, group_colors, "Group knockouts")]:
    wt_v = run(t_360, 0.0)["camp"]
    ax.plot(t_360, wt_v, color=gebr_color, lw=2.6, label=f"WT (max drift {np.ptp(wt_v) / wt_v[0]:.1e})")
    drift["WT"] = float(np.ptp(wt_v) / wt_v[0])
    for name, isoforms in cases.items():
        out = run(t_360, 0.0, knockout=isoforms)
        c = out["camp"]
        drift[name] = float(np.ptp(c) / c[0])
        flag = "" if out["steady"] else ", no steady state"
        ax.plot(t_360, c, color=colors[name], ls="-" if out["steady"] else "--",
                label=f"{name} (max drift {drift[name]:.1e}{flag})")
    ax.set_yscale("log")
    ax.set(xlabel="Time (min), vehicle only", title=title)
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[0].set_ylabel("Whole-cell cAMP (µM), log scale")
for ax in axes:
    log_axis(ax)
label_panels(axes, "AB")
fig.tight_layout()
save_fig(fig, "Vehicle_Check_Raw_cAMP")
summary["vehicle_check_camp_relative_drift_0_360"] = drift
for name, d in drift.items():
    if d > 1e-3:
        print(f"    cAMP moves without Gebr-32a: {name}, relative change {d:.2e} over 360 min")

# Equilibration and normalisation check
print("Equilibration check...")
fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
for ax, g, v, ylabel in [(axes[0, 0], fit_out["camp"], fit_out["camp_v"], "Whole-cell cAMP (µM)"),
                         (axes[0, 1], fit_out["pcreb"], fit_out["pcreb_v"], "Whole-cell pCREB/CREB")]:
    ax.plot(t_90, g, color=gebr_color, lw=2.2, label="3 µM Gebr-32a")
    ax.plot(t_90, v, color=vehicle_color, ls="--", label="Vehicle")
    ax.set(xlabel="Time (min)", ylabel=ylabel)
    ax.legend()
# convergence of every state except AMP (a sink that only accumulates hydrolysed cAMP)
y_chk, trace_no_amp = initial_state(frac), []
for k in range(int(eq_max_time / eq_chunk)):
    y_next = solve_ivp(camp_model, (0.0, eq_chunk), y_chk, args=(r,), t_eval=[eq_chunk], **solver_kw).y[:, -1]
    rel = np.abs(y_next - y_chk) / (np.abs(y_chk) + eq_floor)
    rel[1] = 0.0
    trace_no_amp.append(((k + 1) * eq_chunk, float(rel.max())))
    y_chk = y_next
t_eq, change = zip(*trace_no_amp)
summary["equilibration_no_amp"] = trace_no_amp
axes[1, 0].semilogy(t_eq, change, "o-", color=gebr_color)
axes[1, 0].axhline(1e-4, color=rail_color, ls="--", lw=1.4, label="Tolerance (1e-4)")
axes[1, 0].set(xlabel="Pre-treatment equilibration time (min)", ylabel="Max relative change per 1000 min\n(all states except AMP)")
axes[1, 0].legend()
axes[1, 1].axhline(1.0, color="0.6", ls="--", lw=1.2, zorder=0)
axes[1, 1].plot(t_90, fit_out["camp_fold"], color=camp_color, lw=2.2, label="Fold vs vehicle at t (fitted)")
axes[1, 1].plot(t_90, fit_out["camp"] / fit_out["camp"][0], color=camp_color, lw=1.8, ls=":", label="Fold vs own t = 0")
plot_3um_data(axes[1, 1], elisa_t, elisa_fold, "elisa")
axes[1, 1].set(xlabel="Time (min)", ylabel="cAMP fold")
axes[1, 1].legend()
label_panels(axes, "ABCD")
fig.tight_layout()
save_fig(fig, "Equilibration_And_Normalisation_Check")

# Fitted parameters against starting values and bounds
print("Fitted parameters vs literature...")
lit, bound_fold = raw.get("_start"), raw.get("_bound_fold")
if lit and bound_fold:
    names = [n for n in lit if n in params]
    log_fold = np.array([np.log10(params[n] / lit[n]) for n in names])
    half = np.log10([bound_fold[n] for n in names])
    # same rule as the fit: within 2% of the log-range from either bound
    railed = [n for n, lf, h in zip(names, log_fold, half) if (lf + h) / (2 * h) <= 0.02 or (lf + h) / (2 * h) >= 0.98]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(names) + 1.5))
    y = np.arange(len(names))[::-1]
    ax.barh(y, 2 * half, left=-half, color="0.92", edgecolor="0.75", height=0.7, label="Search bounds")
    ax.barh(y, log_fold, color=[rail_color if n in railed else camp_color for n in names], height=0.45,
            label="Fitted value (red: at a bound)")
    ax.axvline(0, color="black", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("log10(fitted / literature value)")
    # legend under the x-axis, so it does not cover any bar
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    fig.tight_layout()
    save_fig(fig, "Fitted_Parameters_vs_Literature")
    summary["parameters"] = {n: dict(fitted=params[n], literature=lit[n], low=lit[n] / bound_fold[n],
                                     high=lit[n] * bound_fold[n], railed=n in railed) for n in names}
    summary["railed"] = railed
else:
    print("  no starting values or bound folds in the parameter file (a checkpoint?), so Figure S5 was skipped")

# Optimiser convergence (from convergence.csv, or read from run_log.txt)
print("Optimiser convergence...")
conv_csv, log_txt = os.path.join(run_dir, "convergence.csv"), os.path.join(run_dir, "run_log.txt")
gens, hours, obj, sse_c_g, sse_p_g, before = [], [], [], [], [], None
if os.path.exists(conv_csv):
    with open(conv_csv) as f:
        for row in csv.DictReader(f):
            gens.append(int(row["generation"]))
            hours.append(float(row["hours"]))
            obj.append(float(row["objective"]))
            sse_c_g.append(float(row["sse_cAMP"]))
            sse_p_g.append(float(row["sse_pCREB"]))
if os.path.exists(log_txt):
    with open(log_txt) as f:
        text = f.read()
    m = re.search(r"Literature defaults: SSE cAMP ([\d.]+), pCREB ([\d.]+)", text)
    if m:
        before = camp_weight * float(m.group(1)) + float(m.group(2))
    if not gens:  # older runs only logged the best objective
        for g, o, h in re.findall(r"generation (\d+)/\d+, best objective ([\d.]+).*?, ([\d.]+) h", text):
            gens.append(int(g))
            obj.append(float(o))
            hours.append(float(h))
if gens:
    fig, ax0 = plt.subplots(figsize=(7.5, 5.0))
    axes = [ax0]
    for ax, x, xlabel in [(ax0, gens, "Generation")]:
        ax.step(x, obj, where="post", color="black", lw=2, label=f"Objective (cAMP + pCREB)")
        ax.set_yscale("log")
        log_axis(ax)
        ax.tick_params(axis="y", which="minor", labelsize=8)
        ax.set(xlabel=xlabel, ylabel="SSE (best member)")
    axes[0].annotate(f"{obj[-1]:.4f}", (gens[-1], obj[-1]), textcoords="offset points", xytext=(-10, 8),
                     ha="right")
    axes[0].legend()
    fig.tight_layout()
    save_fig(fig, "Optimiser_Convergence")
    summary["convergence"] = dict(generations=len(gens), final_objective=obj[-1], hours=hours[-1] if hours else None,
                                  literature_objective=before,
                                  last_improvement_generation=int(gens[int(np.argmin(obj))]))
else:
    print(f"  no {conv_csv} or generation lines in {log_txt}, so Figure S3 was skipped")

# Numbers quoted in the Results
e = np.interp(elisa_t, t_90, fit_out["camp_fold"])
pc = np.interp(pcreb_t, t_90, fit_out["pcreb_fold"])
sse_c = float(np.mean(((e - elisa_fold) / camp_amplitude) ** 2))
sse_p = float(np.mean(((pc - pcreb_fold) / pcreb_amplitude) ** 2))
summary["sse"] = dict(cAMP=sse_c, pCREB=sse_p, weighted=camp_weight * sse_c + sse_p, equal_weight=sse_c + sse_p)
summary_path = os.path.join(figure_dir, "summary_numbers.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(f"\n  wrote {summary_path}")
print(f"  SSE cAMP {sse_c:.5f}, pCREB {sse_p:.5f} (file: {raw.get('_sse_camp', float('nan')):.5f}, "
      f"{raw.get('_sse_pcreb', float('nan')):.5f})")
for key, label in [("fit_camp_fold", "cAMP"), ("fit_pcreb_fold", "pCREB")]:
    print(f"  {label}: " + ", ".join(f"{x['model']:.2f} vs {x['data']:.2f} at {x['t']:g} min" for x in summary[key]))
print(f"  railed parameters: {', '.join(summary.get('railed', [])) or 'none'}")
# Mechanism, knockdowns that keep PDE4D5, inhibition vs removal
print("\nMechanism of the cAMP decline...")
t_mech = np.linspace(0.0, 120.0, 481)
mech = run(t_mech)
pde4d_free_forms = [k for k, (iso, s, _, _) in enumerate(pde_forms)]
pka_forms = [k for k, (iso, s, _, _) in enumerate(pde_forms) if s == "_PKA"]


def hydrolysis(sol_y, forms):
    """cAMP hydrolysis (uM/min) by the listed PDE forms: kcat * PDE * cAMP / (Km + cAMP)"""
    c = sol_y[idx_camp]
    return sum(r.kcat[k] * sol_y[r.pde[k]] * c / (r.km[k] + c) for k in forms)


all_forms = list(range(len(r.pde)))
bound_pde4d = [bound[i] + j for i in all_isoforms for j in range(4 if i in long_isoforms else 2)]
pde4d_total = float(sum(y_ss[base[i] + j] for i in all_isoforms for j in range(4)) + sum(y_ss[k] for k in bound_pde4d))
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
g, v = mech["sol"].y, mech["veh"].y
panels = [
    (axes[0, 0], g[idx_camp], v[idx_camp], "cAMP (µM)"),
    (axes[0, 1], 100 * species(mech["sol"], bound_pde4d) / pde4d_total, 100 * species(mech["veh"], bound_pde4d) / pde4d_total,
     "Gebr-32a-bound PDE4D\n(% of PDE4D pool)"),
    (axes[0, 2], 1e3 * g[idx_pka_cat1], 1e3 * v[idx_pka_cat1], "Active PKA, PKA_cat1 (nM)"),
    (axes[1, 0], 1e3 * species(mech["sol"], pka_p_pde4d), 1e3 * species(mech["veh"], pka_p_pde4d),
     "PKA-phosphorylated PDE4D,\nfree (nM)"),
]
for ax, yg, yv, ylab in panels:
    ax.plot(t_mech, yg, color=gebr_color, label="3 µM Gebr-32a")
    ax.plot(t_mech, yv, color=vehicle_color, ls="--", label="Vehicle")
    ax.set(xlabel="Time (min)", ylabel=ylab)
axes[0, 0].legend()
ax = axes[1, 1]
ax.plot(t_mech, hydrolysis(g, pka_forms), color=pcreb_color, label="PKA-phosphorylated PDE4D")
ax.plot(t_mech, hydrolysis(g, pde4d_free_forms) - hydrolysis(g, pka_forms), color=camp_color, label="Other PDE4D forms")
ax.plot(t_mech, hydrolysis(v, pka_forms), color=pcreb_color, ls="--", lw=1.4)
ax.plot(t_mech, hydrolysis(v, pde4d_free_forms) - hydrolysis(v, pka_forms), color=camp_color, ls="--", lw=1.4)
ax.set(xlabel="Time (min)", ylabel="cAMP hydrolysis by PDE4D\n(µM/min)")
ax.legend()
ax = axes[1, 2]
ax.plot(t_mech, hydrolysis(g, all_forms), color=gebr_color, label="Total hydrolysis, Gebr-32a")
ax.plot(t_mech, hydrolysis(v, all_forms), color=vehicle_color, ls="--", label="Total hydrolysis, vehicle")
ax.axhline(r.AMP_BASAL, color=rail_color, ls=":", lw=1.8, label="Basal synthesis")
ax.set(xlabel="Time (min)", ylabel="cAMP flux (µM/min)")
ax.legend()
label_panels(axes, "ABCDEF")
fig.tight_layout()
save_fig(fig, "Mechanism_cAMP_Decline")
i5 = int(np.searchsorted(t_mech, 5.0))
summary["mechanism"] = dict(
    bound_pct_max=float(np.max(100 * species(mech["sol"], bound_pde4d) / pde4d_total)),
    pka_p_nM_start=float(1e3 * species(mech["sol"], pka_p_pde4d)[0]),
    pka_p_nM_min=float(np.min(1e3 * species(mech["sol"], pka_p_pde4d))),
    t_pka_p_min=float(t_mech[int(np.argmin(species(mech["sol"], pka_p_pde4d)))]),
    pka_p_nM_end=float(1e3 * species(mech["sol"], pka_p_pde4d)[-1]),
    hyd_pde4d_start=float(hydrolysis(g, pde4d_free_forms)[0]), hyd_pde4d_5min=float(hydrolysis(g, pde4d_free_forms)[i5]),
    hyd_pde4d_end=float(hydrolysis(g, pde4d_free_forms)[-1]),
    pka_share_end=float(hydrolysis(g, pka_forms)[-1] / hydrolysis(g, pde4d_free_forms)[-1]),
    camp_peak=float(np.max(g[idx_camp])), t_camp_peak=float(t_mech[int(np.argmax(g[idx_camp]))]),
    pka_cat1_fold_max=float(np.max(g[idx_pka_cat1]) / g[idx_pka_cat1][0]))
print("  ", {k: round(x, 4) for k, x in summary["mechanism"].items()})

print("Isoform knockdown without PDE4D5, 3 µM Gebr-32a...")
no_d5 = [i for i in display_order if i != "D5"]
wt = knockout_numbers(t_90, gebr_dose)
ko = {iso: knockout_numbers(t_90, gebr_dose, [iso]) for iso in no_d5}
fig, axes = plt.subplots(4, 2, figsize=(13, 19))
knockout_bars(list(axes), no_d5, wt, ko, gebr_dose)
for ax in np.ravel(axes):
    ax.set_xlabel("Isoform knocked down")
label_panels(axes, "ABCDEFGH")
fig.tight_layout()
save_fig(fig, "Isoform_Knockdown_GEBR_without_D5")

print("Inhibition versus removal of PDE4D...")
# (1) Gebr-32a doses: PDE4D bound and cAMP relative to vehicle at 6 h (new steady state)
# finer steps between 3 and 10 uM locate the dose above which cAMP no longer reaches a steady state
doses = [0.03, 0.1, 0.3, 1.0, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0]
i300 = int(np.searchsorted(t_360, 300.0))
inh_frac, inh_camp, inh_steady = [], [], []
for dose in doses:
    out = run(t_360, dose)
    inh_frac.append(float(species(out["sol"], bound_pde4d)[-1] / pde4d_total))
    inh_camp.append(float(out["camp"][-1] / out["camp_v"][-1]))
    # steady if cAMP changed by less than 0.1% over the last hour (300-360 min)
    inh_steady.append(bool(abs(out["camp"][-1] / out["camp"][i300] - 1.0) < 1e-3))
# (2) removal of a fraction of every PDE4D state, then a new vehicle steady state (as for the knockouts)
pde4d_states = [base[i] + j for i in all_isoforms for j in range(4)] + bound_pde4d
rem_frac, rem_camp, rem_steady = [], [], []
for f in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.64, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97]:
    y = y_ss.copy()
    y[pde4d_states] *= (1.0 - f)
    t_eq, converged = 0.0, False
    while t_eq < ko_eq_max_time:
        sol = solve_ivp(camp_model, (0.0, eq_chunk), y, args=(r,), t_eval=[eq_chunk], **solver_kw)
        change = np.abs(sol.y[:, -1] - y) / (np.abs(y) + eq_floor)
        change[1] = 0.0
        y, t_eq = sol.y[:, -1], t_eq + eq_chunk
        if change.max() < eq_tol:
            converged = True
            break
    rem_frac.append(f)
    rem_camp.append(float(y[idx_camp] / y_ss[idx_camp]))
    rem_steady.append(converged)
fig, ax = plt.subplots(figsize=(8, 5.6))
inf, inc, ins_ = np.array(inh_frac), np.array(inh_camp), np.array(inh_steady)
ax.plot(inf, inc, "-", color=gebr_color, lw=1.6)
ax.plot(inf[ins_], inc[ins_], "o", color=gebr_color, label="Inhibited by Gebr-32a (0.03–10 µM)")
if (~ins_).any():
    ax.plot(inf[~ins_], inc[~ins_], "o", mfc="white", color=gebr_color, label="Inhibited, no steady state by 6 h")
rf, rc, rs = np.array(rem_frac), np.array(rem_camp), np.array(rem_steady)
ax.plot(rf[rs], rc[rs], "s-", color=pcreb_color, label="Removed (knockdown)")
if (~rs).any():
    ax.plot(rf[~rs], rc[~rs], "s", mfc="white", color=pcreb_color, label="Removed, no steady state")
ax.axvline(inh_frac[doses.index(3.0)], color="0.6", ls=":", lw=1.4, label="3 µM Gebr-32a")
ax.set_yscale("log")
log_axis(ax)
ax.set(xlabel="Fraction of the PDE4D pool inhibited or removed", ylabel="cAMP at steady state\n(relative to WT vehicle)")
ax.legend(fontsize=11)
fig.tight_layout()
save_fig(fig, "Inhibition_vs_Removal")
summary["inhibition_vs_removal"] = dict(doses=doses, inhibited_fraction=inh_frac, camp_inhibited=inh_camp,
                                       inhibited_steady=inh_steady,
                                       removed_fraction=rem_frac, camp_removed=rem_camp, removed_steady=rem_steady)
for dz, fr, cc in zip(doses, inh_frac, inh_camp):
    print(f"  dose {dz:g} uM: {100 * fr:.1f}% bound, cAMP x{cc:.3g}")
for fr, cc, ok in zip(rem_frac, rem_camp, rem_steady):
    print(f"  removed {100 * fr:.0f}%: cAMP x{cc:.3g}{'' if ok else ' (no steady state)'}")

# steady state against the literature initial conditions
y0 = initial_state(frac)
print("\nVehicle steady state vs literature initial conditions:")
for name, idx in [("cAMP", 0), ("Epac", 2), ("Epac_ON", 3), ("RAP1_GDP", 4), ("RAP1_GTP", 5), ("ERK", 6), ("pERK", 7),
                  ("ERK dimer", 8), ("C1", 9), ("PKA_tet", 10), ("PKA_reg", 11), ("PKA_cat", 12), ("PKA_cat1", 13),
                  ("CREB", 80), ("pCREB", 81)]:
    print(f"  {name:10s} literature {y0[idx]:.4g}  steady state {y_ss[idx]:.4g}")
summary["steady_vs_literature"] = {str(i): [float(y0[i]), float(y_ss[i])] for i in range(n_states if 'n_states' in dir() else 87)}
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2, default=float)