"""Fit the 25 free parameters to the 3 µM Gebr-32a time courses (differential evolution)."""
import os
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution

from camp_model import (camp_model, rate_constants, Params, literature_params,
                                         literature_ic, long_isoforms, all_isoforms)

# Settings
frac = 0.24              # PDE4D share of the PDE4 pool (Human Protein Atlas, hippocampus)
n_generations = 1500
popsize = 12             # times 25 parameters gives a population of 300
camp_weight = 1
seed = 0
gebr_dose = 3.0          # µM
out_dir = "results"      # all results are written here
solver_kw = dict(method="LSODA", rtol=1e-6, atol=1e-9)

# The data are fold-changes, so nothing pins down the absolute resting levels.
# This soft penalty keeps resting cAMP and the resting pCREB fraction in a plausible range.
use_baseline_penalty = True
camp_rest_window = (0.1, 2.0)    # µM
pcreb_frac_max = 0.5             # pCREB / (pCREB + CREB)
baseline_weight = 1.0

# before every simulation the model is run under vehicle until it stops changing
eq_chunk = 1000.0        # min per step
eq_tol = 1e-4            # largest relative change allowed between steps
eq_floor = 1e-6
eq_max_time = 4000.0


# State indices we need here (full layout in the model file)
idx_camp, idx_inhib = 0, 86
idx_creb, idx_pcreb = 80, 81
pde4d_idx = [14, 18, 22, 26, 30, 34, 38, 42, 46]
pde4a_idx, pde4b_idx = 82, 84

# Calibration data: 3 µM Gebr-32a, fold-change over DMSO
elisa_t = np.array([5.0, 15.0, 30.0, 60.0])
elisa_fold = np.array([1.440, 2.124, 4.632, 1.586])
pcreb_t = np.array([15.0, 30.0, 60.0])
pcreb_fold = np.array([1.689, 1.415, 1.138])
elisa_sem = np.array([0.227, 1.084, 1.426, 0.174])     # only for the error bars in fit_quality.png
pcreb_sem = np.array([0.208, 0.106, 0.081])

# each readout's residuals are divided by its own amplitude, so cAMP doesn't dominate
camp_amplitude = float(np.max(np.abs(elisa_fold - 1.0)))
pcreb_amplitude = float(np.max(np.abs(pcreb_fold - 1.0)))

t_union = np.unique(np.concatenate([elisa_t, pcreb_t]))
elisa_idx = [int(np.where(t_union == t)[0][0]) for t in elisa_t]
pcreb_idx = [int(np.where(t_union == t)[0][0]) for t in pcreb_t]

# Gebr-32a binding. IC50s from Ricciarelli et al. 2017; D4, D6, D8 and D9 were not measured
# and get the mean of the other five.
isoform_ic50 = {"D1": 4.97, "D2": 2.89, "D3": 2.43, "D4": 2.922, "D5": 3.18,
                "D6": 2.922, "D7": 1.14, "D8": 2.922, "D9": 2.922}
gebr_km = 1000.0         # far above the doses used, so binding is linear in concentration

# names in the Excel sheet that the fitted values overwrite
gebr_ki_keys, gebr_km_keys, gebr_koff_keys = [], [], []
for iso in all_isoforms:
    forms = ["", "_ERK", "_PKA", "_DP"] if iso in long_isoforms else ["", "_ERK"]
    for form in forms:
        gebr_ki_keys.append((f"Ki_{iso}{form}_inhibitor", iso))
        gebr_km_keys.append(f"Km_{iso}{form}_inhibitor")
        gebr_koff_keys.append(f"k_{iso}_deg_inhibitor{form}")
erk_kc_keys = [f"k_c_ERK_{iso}" for iso in all_isoforms]
pka_kc_keys = [f"k_c_PKA_{iso}" for iso in long_isoforms]
km_pka_keys = [f"K_m_PKA_{iso}" for iso in long_isoforms]
dual_keys = [f"k_c_ERK_PKA_{iso}" for iso in long_isoforms] + [f"k_c_PKA_ERK_{iso}" for iso in long_isoforms]

# Initial conditions: PDE4D gets `frac` of the PDE4 pool (total 1 µM), PDE4A and PDE4B the rest
y_lit = literature_ic.copy()
y_lit[idx_inhib] = 0.0
y_lit[pde4d_idx] *= frac / y_lit[pde4d_idx].sum()
ab_sum = y_lit[pde4a_idx] + y_lit[pde4b_idx]
y_lit[pde4a_idx] *= (1.0 - frac) / ab_sum
y_lit[pde4b_idx] *= (1.0 - frac) / ab_sum

# Free parameters. Each search range is centred on the literature value (Table S1).
# Basal cAMP synthesis, the Gebr-32a off-rate and IC50_scale have no literature value.
lp = literature_params
start = {
    "k_m_PKA": lp["k_m_PKA"],
    "k_deg_C1": lp["k_deg_C1"],
    "k_on_PKA": lp["k_on_PKA"],
    "k_off_PKA": lp["k_off_PKA"],
    "k_c_ERK": lp["k_c_ERK_D7"],
    "Km_PKA_PDE": lp["K_m_PKA_D7"],
    "k_c_PKA": lp["k_c_PKA_D7"],
    "IC50_scale": 1.0,                           # 1 = the published IC50s
    "k_off_GEBR": 0.05,
    "k_creb_PKA": lp["k_creb_PKA"],
    "k_creb_ERK": lp["k_creb_ERK"],
    "k_creb_d": lp["k_creb_d"],
    "PDE_PKA_kcat_mult": lp["kcat_D7_PKA"] / lp["kcat_D7"],   # 1620 / 600 = 2.7
    "AMP_BASAL": 18.0,                           # µM/min
    "k_on_C1": lp["k_on_C1"],
    "k_deg_1": lp["k_deg_1"],
    "Km_ERK_PDE": lp["K_m_ERK_D7"],
    "k_on_dimer": lp["k_on_dimer"],
    "k_off_dimer": lp["k_off_dimer"],
    "k_on_ERK": lp["k_on_ERK"],
    "k_off_ERK": lp["k_off_ERK"],
    "Km_dephospho_ERK": lp["K_m_deg_ERK_D7"],
    "Km_dephospho_PKA": lp["K_m_deg_PKA_D7"],
    "k_deg_ERK_mult": 1.0,                       # multiplies k_deg_ERK from the sheet
    "k_deg_PKA_mult": 1.0,                       # multiplies k_deg_PKA from the sheet
}
start = {k: float(v) for k, v in start.items()}

# search range = start value divided and multiplied by this factor
fold = {
    "k_m_PKA": 10.0, "k_deg_C1": 10.0, "k_on_PKA": 30.0, "k_off_PKA": 30.0,
    "k_c_ERK": 15.0, "Km_PKA_PDE": 20.0, "k_c_PKA": 20.0, "IC50_scale": 10.0,
    "k_off_GEBR": 15.0, "k_creb_PKA": 20.0, "k_creb_ERK": 5.0, "k_creb_d": 10.0,
    "PDE_PKA_kcat_mult": 100.0, "AMP_BASAL": 10.0,
    "k_on_C1": 10.0, "k_deg_1": 30.0,
    "Km_ERK_PDE": 10.0, "k_on_dimer": 10.0, "k_off_dimer": 15.0, "k_on_ERK": 10.0, "k_off_ERK": 15.0,
    "Km_dephospho_ERK": 10.0, "Km_dephospho_PKA": 10.0, "k_deg_ERK_mult": 10.0, "k_deg_PKA_mult": 10.0,
}
names = list(start)
assert set(fold) == set(names)
bounds = [(np.log10(start[n] / fold[n]), np.log10(start[n] * fold[n])) for n in names]


def simulate(fv, t_eval):
    """Bring the model to its vehicle steady state, then run Gebr-32a and vehicle from there.
    Returns the fold-changes over vehicle, or None if the solver fails."""
    p = Params()
    vars(p).update(literature_params)
    for name in ("k_on_C1", "k_deg_C1", "k_deg_1", "k_on_PKA", "k_off_PKA", "k_m_PKA", "AMP_BASAL",
                 "k_creb_PKA", "k_creb_ERK", "k_creb_d", "k_on_dimer", "k_off_dimer", "k_on_ERK", "k_off_ERK"):
        setattr(p, name, fv[name])
    p.Ki_A_inhibitor = p.Ki_B_inhibitor = 0.0    # Gebr-32a doesn't bind PDE4A or PDE4B

    # one phosphorylation rate and Km shared by all isoforms; no dual phosphorylation
    for k in erk_kc_keys:
        setattr(p, k, fv["k_c_ERK"])
    for k in pka_kc_keys:
        setattr(p, k, fv["k_c_PKA"])
    for k in km_pka_keys:
        setattr(p, k, fv["Km_PKA_PDE"])
    for k in dual_keys:
        setattr(p, k, 0.0)

    # binding constant chosen so that each isoform's dissociation constant is IC50 * IC50_scale
    for k, iso in gebr_ki_keys:
        setattr(p, k, gebr_km * fv["k_off_GEBR"] / (isoform_ic50[iso] * fv["IC50_scale"]))
    for k in gebr_km_keys:
        setattr(p, k, gebr_km)
    for k in gebr_koff_keys:
        setattr(p, k, fv["k_off_GEBR"])

    # PKA-phosphorylated long isoforms hydrolyse faster by PDE_PKA_kcat_mult
    for iso in long_isoforms:
        setattr(p, f"kcat_{iso}_PKA", getattr(p, f"kcat_{iso}") * fv["PDE_PKA_kcat_mult"])

    # dephosphorylation by PP1
    for iso in all_isoforms:
        setattr(p, f"k_deg_ERK_{iso}", getattr(p, f"k_deg_ERK_{iso}") * fv["k_deg_ERK_mult"])
        setattr(p, f"K_m_deg_ERK_{iso}", fv["Km_dephospho_ERK"])
        setattr(p, f"K_m_ERK_{iso}", fv["Km_ERK_PDE"])
    for iso in long_isoforms:
        setattr(p, f"k_deg_PKA_{iso}", getattr(p, f"k_deg_PKA_{iso}") * fv["k_deg_PKA_mult"])
        setattr(p, f"K_m_deg_PKA_{iso}", fv["Km_dephospho_PKA"])
    r = rate_constants(p)

    y = y_lit.copy()
    t_eq, eq_ok = 0.0, False
    while t_eq < eq_max_time:
        sol = solve_ivp(camp_model, (0.0, eq_chunk), y, args=(r,), t_eval=[eq_chunk], **solver_kw)
        if not sol.success:
            return None
        y_new = sol.y[:, -1]
        change = float(np.max(np.abs(y_new - y) / (np.abs(y) + eq_floor)))
        y = y_new
        t_eq += eq_chunk
        if change < eq_tol:
            eq_ok = True
            break

    out = {}
    for arm, dose in (("gebr", gebr_dose), ("veh", 0.0)):
        y0 = y.copy()
        y0[idx_inhib] = dose
        sol = solve_ivp(camp_model, (0.0, float(t_eval[-1])), y0, args=(r,), t_eval=t_eval, **solver_kw)
        if not sol.success:
            return None
        out[f"camp_{arm}"] = sol.y[idx_camp]
        out[f"pcreb_{arm}"] = sol.y[idx_pcreb] / sol.y[idx_creb]

    if np.any(out["camp_veh"] <= 0) or np.any(out["pcreb_veh"] <= 0):
        return None
    out["camp_rest"] = float(y[idx_camp])
    out["pcreb_frac_rest"] = float(y[idx_pcreb] / (y[idx_pcreb] + y[idx_creb]))
    out["elisa"] = out["camp_gebr"] / out["camp_veh"]
    out["pcreb"] = out["pcreb_gebr"] / out["pcreb_veh"]
    out["eq_time"], out["eq_ok"] = t_eq, eq_ok
    return out


def sse_parts(out):
    sse_c = float(np.mean(((out["elisa"][elisa_idx] - elisa_fold) / camp_amplitude) ** 2))
    sse_p = float(np.mean(((out["pcreb"][pcreb_idx] - pcreb_fold) / pcreb_amplitude) ** 2))
    return sse_c, sse_p


def baseline_penalty(out):
    # zero inside the windows, squared log10 distance outside them
    if not use_baseline_penalty:
        return 0.0
    lo, hi = camp_rest_window
    c = out["camp_rest"]
    d_camp = np.log10(lo / c) if c < lo else (np.log10(c / hi) if c > hi else 0.0)
    f = out["pcreb_frac_rest"]
    d_creb = np.log10(f / pcreb_frac_max) if f > pcreb_frac_max else 0.0
    return baseline_weight * (d_camp ** 2 + d_creb ** 2)


def objective(theta, names):
    fv = dict(zip(names, 10.0 ** np.asarray(theta, float)))
    try:
        out = simulate(fv, t_union)
    except Exception:
        return 1e6
    if out is None or not (np.all(np.isfinite(out["elisa"])) and np.all(np.isfinite(out["pcreb"]))):
        return 1e6
    sse_c, sse_p = sse_parts(out)
    return camp_weight * sse_c + sse_p + baseline_penalty(out)


# The __main__ guard matters on Windows: the worker processes re-import this file,
# and without it each of them would start its own fit.
if __name__ == "__main__":
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run_log.txt")

    def log(msg):
        # file first: on a long run the console can disappear and print() then fails
        try:
            with open(log_path, "a") as f:
                f.write(msg + "\n")
        except OSError:
            pass
        try:
            print(msg, flush=True)
        except OSError:
            pass

    log(f"{len(names)} free parameters, frac {frac:.2f}, cAMP weight {camp_weight:g}, "
        f"population {popsize * len(names)}, {n_generations} generations")
    for n, (lo, hi) in zip(names, bounds):
        log(f"  {n:18s} start {start[n]:<10.4g} range [{10 ** lo:.4g}, {10 ** hi:.4g}]")
    log(f"baseline penalty {'on' if use_baseline_penalty else 'off'}: resting cAMP {camp_rest_window} µM, "
        f"resting pCREB fraction <= {pcreb_frac_max}, weight {baseline_weight:g}")

    # quick check that the model solves with the starting values
    out_before = simulate(start, t_union)
    if out_before is None:
        raise SystemExit("The model does not solve with the starting values, so the fit was not started.")
    sse_before = sse_parts(out_before)
    log(f"\nstarting values: SSE cAMP {sse_before[0]:.5f}, pCREB {sse_before[1]:.5f}, "
        f"resting cAMP {out_before['camp_rest']:.3g} µM, resting pCREB fraction {out_before['pcreb_frac_rest']:.3f}\n")

    # the best member is saved after every generation, so the fit can be inspected while it runs
    checkpoint_path = os.path.join(out_dir, "checkpoint.json")
    convergence_path = os.path.join(out_dir, "convergence.csv")
    with open(convergence_path, "w", newline="") as f:
        csv.writer(f).writerow(["generation", "hours", "objective", "sse_cAMP", "sse_pCREB",
                                "equal_weight", "de_convergence"])
    t0 = time.time()
    gen = [0]

    def save_checkpoint(xk, convergence):
        gen[0] += 1
        best_now = dict(zip(names, (10.0 ** np.asarray(xk)).tolist()))
        hours_now = (time.time() - t0) / 3600.0
        out_now = simulate(best_now, t_union)
        sse_c_now, sse_p_now = sse_parts(out_now) if out_now is not None else (np.nan, np.nan)
        pen_now = baseline_penalty(out_now) if out_now is not None else np.nan
        obj_now = camp_weight * sse_c_now + sse_p_now + pen_now
        try:
            with open(checkpoint_path, "w") as f:
                json.dump({**best_now, "_generation": gen[0], "_elapsed_hours": hours_now}, f, indent=4)
            with open(convergence_path, "a", newline="") as f:
                csv.writer(f).writerow([gen[0], f"{hours_now:.4f}", obj_now, sse_c_now, sse_p_now,
                                        sse_c_now + sse_p_now, convergence])
        except OSError as e:
            log(f"could not write the checkpoint: {e}")
        log(f"generation {gen[0]}/{n_generations}, best objective {obj_now:.5f} "
            f"(cAMP {sse_c_now:.5f}, pCREB {sse_p_now:.5f}), {hours_now:.2f} h")
        return False

    res = differential_evolution(
        objective, bounds, args=(names,), maxiter=n_generations, popsize=popsize,
        init="latinhypercube", seed=seed, tol=1e-7, workers=-1, updating="deferred",
        disp=False, polish=False, callback=save_checkpoint)
    hours = (time.time() - t0) / 3600.0

    best = dict(zip(names, (10.0 ** res.x).tolist()))
    out_after = simulate(best, t_union)
    if out_after is None:
        raise SystemExit("The best parameter set failed when simulated again.")
    sse_c, sse_p = sse_parts(out_after)
    log(f"\ndone in {hours:.2f} h. SSE cAMP {sse_c:.5f}, pCREB {sse_p:.5f}, "
        f"weighted {camp_weight * sse_c + sse_p:.5f}, equal weight {sse_c + sse_p:.5f}")
    log(f"resting cAMP {out_after['camp_rest']:.3g} µM, resting pCREB fraction {out_after['pcreb_frac_rest']:.3f}, "
        f"baseline penalty {baseline_penalty(out_after):.5f}")
    log(f"equilibration {'converged' if out_after['eq_ok'] else 'stopped at the time cap'} "
        f"after {out_after['eq_time']:.0f} min")

    # parameters that ended within 2% (in log space) of a bound
    railed = []
    for n, (lo, hi) in zip(names, bounds):
        pos = (np.log10(best[n]) - lo) / (hi - lo)
        log(f"  {n:18s} {best[n]:<10.4g} (start {start[n]:.4g})")
        if pos <= 0.02 or pos >= 0.98:
            railed.append(n)
    log(f"at a bound: {', '.join(railed) if railed else 'none'}")

    # fitted values plus run information; keys starting with "_" are not parameters
    result = dict(best)
    result.update({
        "_frac_pde4d": frac, "_camp_weight": camp_weight,
        "_sse_camp": sse_c, "_sse_pcreb": sse_p,
        "_objective": camp_weight * sse_c + sse_p + baseline_penalty(out_after),
        "_sse_camp_start": sse_before[0], "_sse_pcreb_start": sse_before[1],
        "_n_generations": n_generations, "_popsize": popsize, "_seed": seed,
        "_wall_time_hours": hours, "_eq_time_min": out_after["eq_time"],
        "_eq_converged": bool(out_after["eq_ok"]), "_railed": railed,
        "_start": start, "_bound_fold": fold,
        "_baseline_penalty": {"on": use_baseline_penalty, "camp_rest_window_um": list(camp_rest_window),
                              "pcreb_frac_max": pcreb_frac_max, "weight": baseline_weight,
                              "value": baseline_penalty(out_after)},
        "_rest_camp_um": out_after["camp_rest"], "_rest_pcreb_fraction": out_after["pcreb_frac_rest"],
    })
    params_path = os.path.join(out_dir, "best_params.json")
    with open(params_path, "w") as f:
        json.dump(result, f, indent=4)
    log(f"wrote {params_path}")

    # quick look at the fit against the data
    t_plot = np.linspace(0.0, 90.0, 400)
    fitted = simulate(best, t_plot)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, t_d, y_d, sem, label in [(axes[0], "elisa", elisa_t, elisa_fold, elisa_sem, "cAMP fold (vs vehicle)"),
                                          (axes[1], "pcreb", pcreb_t, pcreb_fold, pcreb_sem, "pCREB/CREB fold (vs vehicle)")]:
        ax.axhline(1.0, color="0.6", ls=":")
        ax.plot(t_plot, fitted[key], color="#1a5b8c", label="Fitted")
        ax.errorbar(t_d, y_d, yerr=sem, fmt="o", color="black", capsize=3, zorder=5, label="Data (3 µM)")
        ax.set(xlabel="Time (min)", ylabel=label)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = os.path.join(out_dir, "fit_quality.png")
    fig.savefig(fig_path, dpi=300)
    log(f"wrote {fig_path}")

    # error of the best member per generation
    with open(convergence_path) as f:
        rows = list(csv.DictReader(f))
    g = np.array([int(row["generation"]) for row in rows])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, label, color in [("objective", "Objective", "black"),
                              ("sse_cAMP", "cAMP error", "#1a5b8c"), ("sse_pCREB", "pCREB error", "#a6192e")]:
        ax.plot(g, [float(row[key]) for row in rows], color=color, label=label)
    ax.set_yscale("log")
    ax.set(xlabel="Generation", ylabel="Error of the best member")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = os.path.join(out_dir, "convergence.png")
    fig.savefig(fig_path, dpi=300)
    log(f"wrote {fig_path}")
