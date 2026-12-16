"""Task 3: where do the real samples sit in parameter space? Same inversion engine, different statistics.

Differences from task 2 (pseudo-experiments):
  * real maps carry noise: the objective is chi^2 with a noise level estimated from the data (high-pass residual),
    per channel; the current is used when the panel has it, dI/dV otherwise (--channel);
  * instrument parameters get Gaussian priors Omega(eta) from the panel's meta.json (gate calibration read off the
    paper, temperature, lock-in amplitude), so that a good fit cannot hide behind impossible instrument settings;
  * the output is a table over all cascades (chi^2/dof, fitted instrument parameters, the prior penalty) and a
    residual map (V, nu) of the best fit, not a single label. A large residual is not by itself "missing physics":
    digitisation, the bias window and unmodelled instrument effects can cause it; read the map, not the number.
  * The twist angle measured by the authors (`twist_angle_deg`) is only compared with the fit afterwards.

    python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res --out explore/wong_fig1c
    python -m cascade_hunters.hunt.explore oh2021 fig1c --channel didv --out explore/oh_fig1c

Check the IPT bias first (pinned windows narrower, resets earlier than QMC): run the same command on the QMC
reference cascades before reading eps off the IPT fit.
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from ..io import theory_index, load_theory, load_experiment, gate_to_nu as nominal_nu
from .render import Operator
from .nuisance import KEYS, SCALE, LO, HI, CONT, STARTS, DV, to_params
from .objective import chi2_vector, misfit_columns
from . import gatemap
from .fit import GAMMA_STARTS

# Real data need wider bounds than the pseudo-experiments (nuisance.LO/HI cover the official generator only): with
# them, the Wong 2020 fit put sigma_E, V_mod, T and dE0 on their bounds and paid ~400 of prior penalty for a lock-in
# amplitude of 7.5 mV, because the measured peaks are much broader than the IPT ones. The unmodelled broadening
# (lifetime, disorder, strain) belongs in sigma_E and the filling smear, not in the measured T and lock-in.
LO_R, HI_R = LO.copy(), HI.copy()
LO_R[3], HI_R[3] = -10.0, 10.0          # dE0: +-10 meV
LO_R[4], HI_R[4] = -8.0, 8.0            # tip gating: +-8 meV per nu (the fit sat on -3 for Wong 2020)
LO_R[[5, 6, 7]], HI_R[[5, 6, 7]] = -10.0, 10.0   # transmission background kappa, c1, c2
HI_R[10] = 10.0                         # sigma_E up to 20 meV
HI_R[11] = 6.0                          # sigma_nu up to 0.3


def noise_level(y):
    """Robust noise estimate: MAD of the 4th difference along bias / sqrt(70) (white noise)."""
    d4 = np.diff(np.asarray(y, float), 4, axis=0)
    return float(1.4826 * np.median(np.abs(d4 - np.median(d4))) / np.sqrt(70.0))


def _num(x):
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"[-+]?\d+(\.\d+)?", str(x or ""))
    return float(m.group()) if m else None


def priors(panel_meta):
    """Gaussian priors (mean, sd) in physical units for the instrument parameters, from the panel meta."""
    cal = panel_meta.get("gate_to_filling") or {}
    pr = {}
    if "V_per_nu" in cal or ("V_g_nu_minus4" in cal and "V_g_nu_plus4" in cal):
        dv = cal.get("V_per_nu") or (cal["V_g_nu_plus4"] - cal["V_g_nu_minus4"]) / 8
        vc = cal.get("V_g_cnp", 0.5 * (cal.get("V_g_nu_plus4", 0) + cal.get("V_g_nu_minus4", 0)))
        pr["dV_per_nu"] = (float(dv), 0.05 * float(dv))       # reading accuracy about +-0.5 V over 8 units of nu
        pr["V_cnp"] = (float(vc), 0.5)
    T = _num(panel_meta.get("temperature_K"))
    if T is not None:
        pr["T_exp"] = (T, max(1.0, 0.3 * T))
    lk = panel_meta.get("lockin")
    vrms = _num(re.search(r"V_rms\s*=\s*([\d.]+)", str(lk or "")).group(1)) if lk and "V_rms" in str(lk) else None
    if vrms is not None:
        pr["V_mod"] = (vrms * np.sqrt(2), 0.3 * vrms)            # peak amplitude
    return pr


def _prior_residuals(q, pr):
    p = to_params(q); out = []
    for k, (m, s) in pr.items():
        out.append((p[k] - m) / s)
    return np.array(out)


def fit_real(op, y, gate, channel, sigma, pr, nfev=80, gamma_starts=True):
    """Gate map by table search (misfit), then least squares on chi^2 + priors; two broadening starts, and with
    gamma_starts also both from tip gating +-1.2 meV per nu (task 2: from gamma = 0 the fit can stall in a wrong
    (gamma, gate map) basin; the Wong 2020 meta notes tip-induced gating in the real data)."""
    best = None
    starts = dict(STARTS)
    if gamma_starts:
        starts.update({k: v for k, v in GAMMA_STARTS.items() if k.startswith("strong")})
    for q0 in starts.values():
        q = q0.copy()
        if "dV_per_nu" in pr:
            q[1] = (pr["dV_per_nu"][0] / DV - 1) / SCALE["dV"]
        if "V_cnp" in pr:
            q[0] = pr["V_cnp"][0] / SCALE["V_cnp"]
        grid = dict(V_cnp=q[0] * SCALE["V_cnp"] + np.arange(-2.0, 2.0001, 0.1),
                    lever=(1 + SCALE["dV"] * q[1]) * (1 + np.arange(-8.0, 8.0001, 0.5) / 100) - 1,
                    c_nl=np.arange(-0.16, 0.16001, 0.02))
        cands = gatemap.table_search(op, y, gate, q, grid=grid, keep=3, channel=channel)
        _, q = gatemap.refine(op, y, gate, q, cands, channel=channel)
        free = np.array(CONT)

        def f(x, q=q, free=free):
            qq = q.copy(); qq[free] = x
            m = op.render(to_params(qq), gate)[channel]
            return np.concatenate([chi2_vector(y, m, sigma), _prior_residuals(qq, pr)])

        # gate map also enters the priors: refit it jointly by a final small local refinement after LS
        r = least_squares(f, np.clip(q[free], LO_R[free], HI_R[free]), bounds=(LO_R[free], HI_R[free]), diff_step=1e-4,
                          max_nfev=nfev)
        q[free] = r.x
        chi = float((chi2_vector(y, op.render(to_params(q), gate)[channel], sigma) ** 2).sum())
        pen = float((_prior_residuals(q, pr) ** 2).sum())
        if best is None or chi + pen < best[0] + best[1]:
            best = (chi, pen, q)
    return best


def _fit_one(job):
    name, bias, y, gate, channel, sigma, pr = job
    op = Operator(load_theory(name), bias=bias)
    chi, pen, q = fit_real(op, y, gate, channel, sigma, pr)
    mis = float(misfit_columns(y, op.render(to_params(q), gate)[channel]).mean())
    return chi, pen, q, mis


def run(dataset, panel, channel=None, out=None, names=None, workers=1, nu_window=3.9, emax=None):
    """nu_window: keep only the gate columns with |nu| <= nu_window under the panel's nominal calibration. The
    theory covers the flat bands (|nu| <= 4) only; beyond, the remote bands are the brightest features of the maps
    and, kept, they drag the gate map and the broadening (Wong 2020 fig. 1c spans nu = -5.4..5.2).
    emax: keep only |bias| <= emax mV (None: all)."""
    ex = load_experiment(dataset, panel)
    pm = ex["panel_meta"]
    bias, gate = np.asarray(ex["bias"], float), np.asarray(ex["gate"], float)
    channel = channel or ("current" if "current" in ex else "didv")
    y = np.asarray(ex[channel], float)
    if y.shape != (len(bias), len(gate)):
        raise ValueError(f"{dataset}/{panel}: {channel} has shape {y.shape}, expected (n_bias, n_gate)")
    if nu_window is not None and (pm.get("gate_to_filling") or {}):
        keep = np.abs(nominal_nu(gate, pm)) <= nu_window
        gate, y = gate[keep], y[:, keep]
    if emax is not None:
        rows = np.abs(bias) <= emax
        bias, y = bias[rows], y[rows]
    sigma = noise_level(y)
    pr = priors(pm)
    idx = [r for r in theory_index() if names is None or r["name"] in names]
    jobs = [(r["name"], bias, y, gate, channel, sigma, pr) for r in idx]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            fits = pool.map(_fit_one, jobs, chunksize=1)
    else:
        fits = [_fit_one(j) for j in jobs]
    rows, best = [], None
    dof = y.size - len(KEYS)
    for r, (chi, pen, q, mis) in zip(idx, fits):
        rows.append(dict(cascade=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], chi2_dof=chi / dof,
                         prior_penalty=pen, misfit_col=mis, **{k: v for k, v in to_params(q).items() if k in
                                               ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip", "T_exp", "V_mod",
                                                "sigma_E", "sigma_nu", "r_cf", "kappa")}))
        if best is None or chi + pen < best[0]:
            best = (chi + pen, r["name"], q, None)
        print(f"{r['name']}: chi2/dof {chi / dof:.3f}  prior {pen:.1f}  misfit/col {mis:.2e}", flush=True)
    best = best[:3] + (Operator(load_theory(best[1]), bias=bias),)
    rows.sort(key=lambda r: r["chi2_dof"] * (y.size - len(KEYS)) + r["prior_penalty"])
    res = dict(dataset=dataset, panel=panel, channel=channel, noise_sigma=sigma, priors=pr, nu_window=nu_window,
               emax=emax, n_cols=int(len(gate)), n_bias=int(len(bias)),
               measured_twist_deg=pm.get("twist_angle_deg"), best=rows[0], top5=rows[:5])
    if out:
        o = Path(out); o.mkdir(parents=True, exist_ok=True)
        with open(o / "cascades.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        _, name, q, op = best
        m = op.render(to_params(q), gate)
        mm = m[channel]
        a = (y * mm).sum(0) / np.maximum((mm * mm).sum(0), 1e-30)
        np.savez_compressed(o / "best_fit.npz", bias=bias, gate=gate, nu=m["nu"], data=y, model=a * mm,
                            residual=y - a * mm, misfit_per_column=misfit_columns(y, mm))
        (o / "summary.json").write_text(json.dumps(res, indent=1, default=float))
        _plot(o / "best_fit.png", bias, m["nu"], y, a * mm, name, channel)
    return res


def _plot(path, bias, nu, y, m, name, channel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    ext = [bias[0], bias[-1], nu[0], nu[-1]]
    v = np.percentile(np.abs(y), 99)
    for a, z, t in zip(ax, (y, m, y - m), ("data", f"best fit: {name}", "residual")):
        im = a.imshow(z.T, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r" if t == "residual" else "magma",
                      vmin=-v / 4 if t == "residual" else None, vmax=v / 4 if t == "residual" else v)
        a.set_title(t); a.set_xlabel("bias (mV)")
        fig.colorbar(im, ax=a)
    ax[0].set_ylabel("filling nu (fitted gate map)")
    fig.suptitle(f"{channel}"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset"); ap.add_argument("panel")
    ap.add_argument("--channel", choices=["current", "didv"], default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nu_window", type=float, default=3.9)
    ap.add_argument("--emax", type=float, default=None)
    a = ap.parse_args(argv)
    res = run(a.dataset, a.panel, a.channel, a.out or f"explore/{a.dataset}_{a.panel}", workers=a.workers,
              nu_window=a.nu_window, emax=a.emax)
    print(json.dumps(dict(best=res["best"], measured_twist_deg=res["measured_twist_deg"]), indent=1, default=float))


if __name__ == "__main__":
    main()
