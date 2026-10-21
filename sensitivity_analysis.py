"""Sobol sensitivity analysis of the fitted model, with a convergence check. Run after the fit."""
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from multiprocessing import Pool
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

# the model, parameter ranges and equilibration come from the fit script,
# so the analysis always uses exactly the same settings as the fit
import fit_model as fit

# Settings
# True: only redraw Figures 6 and S13 from the indices in the paper (paper_results/), which takes seconds.
# False: run the full analysis (55,296 model runs) on your own fit in results/.
use_paper_results = True
paper_dir = "paper_results"
run_dir = fit.out_dir                    # your own fit and the output of this script ("results")
n_max = 2048                             # base sample size: n_max * (d + 2) = 55,296 runs
n_check = [256, 512, 1024, 2048]         # base sizes for the convergence check
seed = 0
n_resamples = 100                        # bootstrap resamples for the 95% confidence intervals
t_eval = np.linspace(0.0, 90.0, 361)     # 0.25 min steps, for the time to peak
n_workers = None                         # None uses all cores
# Peak folds are analysed on a log10 scale: parameter sets where cAMP never settles give folds
# of 10^3-10^6, which would otherwise swamp the variance.
log_peaks = True
metrics = ["cAMP peak fold", "pCREB/CREB peak fold", "cAMP time to peak (min)", "pCREB/CREB time to peak (min)"]

names = fit.names
d = len(names)
problem = {"num_vars": d, "names": names, "bounds": [list(b) for b in fit.bounds]}


def readouts(theta):
    """One model run: the peak of each fold-change and when it happens. NaN if anything fails."""
    failed = [np.nan] * len(metrics)
    try:
        out = fit.simulate(dict(zip(names, 10.0 ** np.asarray(theta, float))), t_eval)
    except Exception:
        return failed
    if out is None:
        return failed
    camp_fold, pcreb_fold = out["elisa"], out["pcreb"]
    if not (np.all(np.isfinite(camp_fold)) and np.all(np.isfinite(pcreb_fold))):
        return failed
    i_c, i_p = int(np.argmax(camp_fold)), int(np.argmax(pcreb_fold))
    return [camp_fold[i_c], pcreb_fold[i_p], t_eval[i_c], t_eval[i_p]]


def analyse(y_all, n):
    """Sobol indices from the first n base points. The first n * (d + 2) rows of a Saltelli
    sample of size n_max are exactly the sample of size n, so no extra runs are needed.
    Failed runs get the mean of the successful ones (zero would add artificial variance)."""
    y = y_all[:n * (d + 2)].copy()
    if log_peaks:
        y[:, :2] = np.log10(y[:, :2])
    y = np.where(np.isnan(y), np.nanmean(y, axis=0), y)
    res = {"S1": [], "S1_conf": [], "ST": [], "ST_conf": []}
    for j in range(len(metrics)):
        si = sobol.analyze(problem, y[:, j], calc_second_order=False, num_resamples=n_resamples,
                           conf_level=0.95, seed=seed)
        for key in res:
            res[key].append(si[key].tolist())
    # stored as parameters x metrics
    return {key: np.array(v).T.tolist() for key, v in res.items()}


# The __main__ guard matters on Windows: the worker processes re-import this file.
if __name__ == "__main__":
    out_dir = os.path.join(run_dir, "sensitivity")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "sensitivity_log.txt")

    def log(msg):
        try:
            with open(log_path, "a") as f:
                f.write(msg + "\n")
        except OSError:
            pass
        try:
            print(msg, flush=True)
        except OSError:
            pass

    if use_paper_results:
        with open(os.path.join(paper_dir, "sobol_convergence.json")) as f:
            conv = json.load(f)
        final = conv["indices"][str(n_max)]
        log(f"drawing the figures from the indices in {paper_dir}")
    else:
        params_path = os.path.join(run_dir, "best_params.json")
        if not os.path.exists(params_path):
            raise SystemExit(f"No best_params.json in {run_dir}, so run the fit first.")
        with open(params_path) as f:
            fitted = json.load(f)

        x = sobol_sample.sample(problem, n_max, calc_second_order=False, seed=seed)
        log(f"{d} parameters, N = {n_max}, {len(x)} model runs, from {run_dir}; "
            f"peak folds analysed as {'log10(fold)' if log_peaks else 'fold'}")
        # sanity check: the fitted parameters should give the fitted curves
        best = [np.log10(fitted[n]) for n in names]
        log("fitted parameters: " + ", ".join(f"{m} {v:.3g}" for m, v in zip(metrics, readouts(best))))

        # pick up where a stopped run left off, if the saved runs belong to the same sample
        partial_path = os.path.join(out_dir, "sobol_outputs_partial.npy")
        progress_path = os.path.join(out_dir, "sobol_progress.json")
        y = np.full((len(x), len(metrics)), np.nan)
        first = 0
        if os.path.exists(partial_path) and os.path.exists(progress_path):
            with open(progress_path) as f:
                progress = json.load(f)
            if progress.get("n_runs") == len(x) and progress.get("seed") == seed:
                y = np.load(partial_path)
                first = int(progress["done"])
                log(f"resuming after {first} finished runs")

        t0 = time.time()
        with Pool(n_workers) as pool:
            for i, res in enumerate(pool.imap(readouts, x[first:], chunksize=8), start=first):
                y[i] = res
                if (i + 1) % 500 == 0 or i + 1 == len(x):     # save every 500 runs
                    np.save(partial_path, y)
                    with open(progress_path, "w") as f:
                        json.dump({"done": i + 1, "n_runs": len(x), "seed": seed}, f)
                    log(f"  {i + 1}/{len(x)} runs, {(time.time() - t0) / 60:.1f} min, "
                        f"{int(np.isnan(y[:i + 1, 0]).sum())} failed")
        np.save(os.path.join(out_dir, "sobol_inputs.npy"), x)
        np.save(os.path.join(out_dir, "sobol_outputs.npy"), y)
        failed = np.isnan(y).any(axis=1)
        log(f"\n{int(failed.sum())} of {len(y)} runs failed ({100 * failed.mean():.2f}%), replaced by the mean")

        # indices at every base size
        conv = {"names": names, "metrics": metrics, "log_peaks": log_peaks, "n": n_check,
                "n_runs": [n * (d + 2) for n in n_check], "indices": {}}
        for n in n_check:
            conv["indices"][str(n)] = analyse(y, n)
        final = conv["indices"][str(n_max)]

        # how much did the total-order indices still move in the last doubling?
        log("\nconvergence of the total-order index ST:")
        st_last = np.array(final["ST"])
        st_prev = np.array(conv["indices"][str(n_check[-2])]["ST"])
        ci_last = np.array(final["ST_conf"])
        conv["max_abs_change_ST_last_step"] = np.max(np.abs(st_last - st_prev), axis=0).tolist()
        for j, m in enumerate(metrics):
            top = np.argsort(st_last[:, j])[::-1][:5]
            log(f"  {m}: largest change {n_check[-2]} -> {n_max} = {conv['max_abs_change_ST_last_step'][j]:.3f}; "
                f"top 5 at N = {n_max}: "
                + ", ".join(f"{names[k]} {st_last[k, j]:.2f} +/- {ci_last[k, j]:.2f}" for k in top))
        with open(os.path.join(out_dir, "sobol_convergence.json"), "w") as f:
            json.dump(conv, f, indent=2)

        result = {"names": names, "metrics": metrics, "N": n_max, "n_runs": len(x), "log_peaks": log_peaks,
                  "n_failed": int(failed.sum()), "ranges_log10": problem["bounds"], **final}
        with open(os.path.join(run_dir, "sensitivity_sobol.json"), "w") as f:
            json.dump(result, f, indent=2)
        log(f"\nwrote {os.path.join(run_dir, 'sensitivity_sobol.json')}")

    # Figure 6: heatmaps of S1 and ST, cAMP readouts in blues, pCREB readouts in reds
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11, "axes.labelsize": 12, "axes.linewidth": 1.1,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "savefig.dpi": 350, "savefig.bbox": "tight"})
    blues = LinearSegmentedColormap.from_list("camp", ["#ffffff", "#7fb9da", "#2e7ebc", "#083c7d"])
    reds = LinearSegmentedColormap.from_list("pcreb", ["#ffffff", "#fb7a5a", "#d92523", "#7e0610"])
    shown = ["cAMP peak fold", "cAMP time to peak (min)", "pCREB/CREB peak fold", "pCREB/CREB time to peak (min)"]
    cols = [metrics.index(m) for m in shown]
    column_cmap = [blues, blues, reds, reds]
    norm = Normalize(0.0, 1.0)      # values outside 0-1 are sampling noise; only the colour is clipped

    st, s1 = np.array(final["ST"]), np.array(final["S1"])
    order = np.argsort(st.max(axis=1))[::-1]      # most influential parameter on top
    pk = "log peak fold" if log_peaks else "peak fold"
    short = [f"cAMP\n{pk}", "cAMP\ntime to peak", f"pCREB/CREB\n{pk}", "pCREB/CREB\ntime to peak"]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 0.38 * d + 2.2),
                             gridspec_kw=dict(width_ratios=[1, 1, 0.06, 0.06], wspace=0.2))
    axes[1].sharey(axes[0])
    for ax, mat, title in [(axes[0], s1[:, cols], "First order (S1)"), (axes[1], st[:, cols], "Total order (ST)")]:
        rgb = np.zeros((len(order), len(cols), 4))
        for j in range(len(cols)):
            rgb[:, j] = column_cmap[j](norm(np.clip(mat[order, j], 0.0, 1.0)))
        ax.imshow(rgb, aspect="auto")
        for i, k in enumerate(order):
            for j in range(len(cols)):
                ax.text(j, i, f"{mat[k, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if mat[k, j] > 0.55 else "black")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(short, fontsize=9)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
        ax.grid(which="minor", color="white", lw=1.0)
        ax.tick_params(which="minor", length=0)
        ax.set_title(title)
    axes[0].set_yticks(range(d))
    axes[0].set_yticklabels([names[k] for k in order], fontsize=9)
    axes[1].tick_params(labelleft=False)
    for cax, cmap, label in [(axes[2], blues, "cAMP"), (axes[3], reds, "pCREB")]:
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cax.set_title(label, fontsize=8)
        if cax is axes[2]:
            cb.ax.tick_params(labelright=False)
    axes[3].set_ylabel("Sobol index")
    fig.savefig(os.path.join(out_dir, "Figure_6.png"))
    plt.close(fig)

    # Figure S13: the five largest indices per readout against the base sample size
    colours = ["#1a5b8c", "#a6192e", "#2e8b57", "#d17a00", "#6a3d9a"]
    titles = {"cAMP peak fold": f"cAMP {pk}", "cAMP time to peak (min)": "cAMP time to peak",
              "pCREB/CREB peak fold": f"pCREB/CREB {pk}",
              "pCREB/CREB time to peak (min)": "pCREB/CREB time to peak"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m, letter in zip(axes.flat, shown, "ABCD"):
        j = metrics.index(m)
        top = np.argsort(st[:, j])[::-1][:5]
        for c, k in zip(colours, top):
            st_n = [conv["indices"][str(n)]["ST"][k][j] for n in n_check]
            ci_n = [conv["indices"][str(n)]["ST_conf"][k][j] for n in n_check]
            s1_n = [conv["indices"][str(n)]["S1"][k][j] for n in n_check]
            ax.errorbar(n_check, st_n, yerr=ci_n, color=c, marker="o", ms=5, capsize=3, lw=1.6, label=names[k])
            ax.plot(n_check, s1_n, color=c, marker="o", ms=4, mfc="white", ls="--", lw=1.0)
        ax.axhline(0.0, color="0.6", lw=0.8, ls=":")
        ax.set_ylim(-0.25, 1.25)
        ax.set_xscale("log", base=2)
        ax.set_xlim(n_check[0] / 1.3, n_check[-1] * 1.3)
        ax.minorticks_off()
        ax.set_xticks(n_check)
        ax.set_xticklabels([str(n) for n in n_check])
        ax.set_title(titles[m], fontsize=12)
        ax.set_xlabel("Base sample size N")
        ax.set_ylabel("Sobol index")
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
        ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=15, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, -0.01, "Solid: total order (ST) with 95% bootstrap confidence interval; "
             "dashed, open symbols: first order (S1)", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "Figure_S13.png"))
    plt.close(fig)
    log(f"wrote {out_dir}")
