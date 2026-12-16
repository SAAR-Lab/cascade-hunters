"""Task 3 helpers: the IPT solver bias against the CT-QMC reference, measured with the task-2 engine.

Two complementary checks, both blind to any measured twist angle:

1. Features (`features`): ridge, pinned windows and resets (cascade_hunters.features) of the QMC reference
   cascade (theory/qmc/cascade_plot_2: THF model, no strain, T = 11.6 K, symmetric phase, the same model and
   temperature as the IPT grid) against every IPT node, on the same broadening. Gives, per integer interval of nu,
   the width of the pinned window and the position of the reset, and which IPT eps reproduces them.

2. Blind fit (`blind`): pseudo-experiments drawn from the QMC cascade with the official generator, then fitted by
   the task-2 Hunter on the 86 IPT cascades. The node it returns is "where IPT puts a QMC sample": the solver bias
   in (theta, eps, w0/w1) that a fit of real data inherits.

The parameters of the QMC run are not stated in its README or in for_ai.pdf; the THF set of Rai, Crippa et al.
(PRX 14, 031045, 2024) is theta ~ 1.05 deg, w0/w1 = 0.8. Read the bias as relative, not absolute.

    python -m cascade_hunters.hunt.task3 features --out explore/qmc_features.json
    python -m cascade_hunters.hunt.task3 blind --n 8 --workers 8 --out explore/qmc_blind.json
"""
import argparse, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .._pseudoexp import TheoryCascade, Grid, make_pseudo
from ..io import data_dir, theory_index, load_theory
from .. import features as F

QMC = "cascade_plot_2"


def load_qmc(folder=QMC):
    """QMC local spectral function as a TheoryCascade (total A in Af, Ac = 0), nu sorted, w uniform."""
    d = data_dir() / "theory/qmc" / folder
    f = next(p for p in d.iterdir() if p.suffix in (".dat",) and p.name.lower().startswith("aw"))
    a = np.loadtxt(f)
    nu = np.round(a[:, 0] - 12.0, 4)
    nus = np.unique(nu)
    w = np.unique(a[:, 1])
    A = np.zeros((len(nus), len(w)))
    iu = np.searchsorted(nus, nu); iw = np.searchsorted(w, a[:, 1])
    A[iu, iw] = a[:, 2]
    return TheoryCascade(w, nus, A, np.zeros_like(A), dict(name=f"qmc/{folder}", solver="DMFT CT-HYB", T=11.6))


def _on_grid(c, nu_grid, w_grid, smear):
    """A(w, nu) of cascade c on common grids, nearest theory filling, Gaussian smear `smear` meV in w."""
    i = np.array([int(np.argmin(np.abs(c.nu - n))) for n in nu_grid])
    L = np.array([np.interp(w_grid, c.w, c.Af[k] + c.Ac[k]) for k in i])        # total (f + c), as the QMC file
    dw = w_grid[1] - w_grid[0]
    return gaussian_filter1d(L, smear / dw, axis=1).T                                    # (n_w, n_nu)


def describe(M, E, nu, tol=4.0, jump=8.0, emax=60.0):
    """Pinned width and resets per integer interval [k, k+1) of nu >= 0."""
    pin = F.pinned(M, E, tol, emax)
    res = F.resets(M, E, nu, jump, emax)
    out = {}
    for k in range(4):
        sel = (nu >= k) & (nu < k + 1)
        if sel.sum() < 2:
            continue
        step = np.median(np.diff(nu[sel]))
        out[k] = dict(pinned_width=float(pin[sel].sum() * step),
                      resets=[float(r) for r in res if k <= r < k + 1])
    return out


def features(smear=2.0, out=None):
    nu = np.round(np.arange(0.0, 3.95, 0.05), 3)
    E = np.arange(-60.0, 60.0001, 0.5)
    q = load_qmc()
    ref = describe(_on_grid(q, nu, E, smear), E, nu)
    rows = []
    for r in theory_index():
        c = load_theory(r["name"])
        d = describe(_on_grid(c, nu, E, smear), E, nu)
        dist = sum(abs(d.get(k, {}).get("pinned_width", 0) - ref[k]["pinned_width"]) for k in ref)
        rows.append(dict(cascade=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], features=d,
                         pinned_distance=dist))
    rows.sort(key=lambda x: x["pinned_distance"])
    res = dict(qmc=ref, smear_meV=smear, closest_ipt=rows[:8],
               ipt_total_pinned={x["cascade"]: sum(v["pinned_width"] for v in x["features"].values()) for x in rows},
               qmc_total_pinned=sum(v["pinned_width"] for v in ref.values()))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ blind fit of QMC pseudo-experiments
_H = None


def _init():
    global _H
    from .pipeline import Hunter
    _H = Hunter(calibration="models/calibration.json")


def load_source(src):
    """'qmc' (the CT-QMC reference) or a tbg-ipt sweep folder of nu_*.npz files (mirrored to nu < 0)."""
    if src == "qmc":
        return load_qmc()
    from .._pseudo_set import mirrored
    c = TheoryCascade.load(src)
    return mirrored(c) if c.nu.min() >= 0 else c


def _blind_one(job):
    seed, prof, level, src = job
    from ..forward import params_for, PROFILES, LEVELS
    c = load_source(src)
    r = np.random.default_rng(seed)
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    if src == "qmc":
        p["r_cf"] = 0.0                               # QMC gives the total A only
    pe = make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    a = _H.predict(pe["current"].astype(np.float32).astype(float), pe["gate"])
    mis = a["misfit"]
    top = sorted(mis, key=mis.get)[:5]
    return dict(source=src, seed=seed, profile=prof, level=level, answer=dict(theta=a["theta"], eps=a["eps"], w0w1=a["w0w1"]),
                best_misfit=mis[top[0]], top5=[(n, mis[n]) for n in top], fitted_params=a["fitted_params"])


def blind(n=8, workers=1, seed=7, out=None, source="qmc"):
    profs = ["noisy-tip", "warm-broad", "miscalibrated", "mixed"]
    jobs = [(seed + k, profs[k % 4], "easy" if k < n // 2 else "medium", source) for k in range(n)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init) as pool:
            res = pool.map(_blind_one, jobs, chunksize=1)
    else:
        _init(); res = [_blind_one(j) for j in jobs]
    for r in res:
        print(f"{r['profile']:13s} {r['level']:6s} -> theta {r['answer']['theta']:.2f} eps {r['answer']['eps']:.0f} "
              f"w0w1 {r['answer']['w0w1']:.1f}  best misfit {r['best_misfit']:.1e}  top {r['top5'][:3]}", flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1, default=float))
    return res


def compare(sources, smear=2.0, nodes=("th1.04_xi10_eps6", "th1.06_xi10_eps6"), out=None):
    """Pinned windows and resets of the QMC reference, of tbg-ipt runs (e.g. the IPT twin of the QMC point) and of
    grid nodes, on the same grids and broadening."""
    nu = np.round(np.arange(0.0, 3.95, 0.05), 3)
    E = np.arange(-60.0, 60.0001, 0.5)
    cs = {"qmc": load_qmc()}
    cs.update({s: load_source(s) for s in sources})
    cs.update({n: load_theory(n) for n in nodes})
    res = {k: describe(_on_grid(c, nu, E, smear), E, nu) for k, c in cs.items()}
    for k, d in res.items():
        tot = sum(v["pinned_width"] for v in d.values())
        print(f"{k:28s} total pinned {tot:.2f} | " + " | ".join(
            f"[{i},{i + 1}) pin {v['pinned_width']:.2f} resets {','.join(f'{r:.2f}' for r in v['resets']) or '-'}"
            for i, v in d.items()))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(dict(smear_meV=smear, cascades=res), indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["features", "blind", "compare"])
    ap.add_argument("--source", nargs="*", default=None,
                    help="blind: 'qmc' or a tbg-ipt sweep folder; compare: tbg-ipt sweep folders to add")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smear", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.what == "features":
        r = features(a.smear, a.out)
        print("QMC:", json.dumps(r["qmc"]))
        for x in r["closest_ipt"]:
            print(f"{x['cascade']:24s} pinned distance {x['pinned_distance']:.2f}  " + json.dumps(x["features"]))
    elif a.what == "compare":
        compare(a.source or [], a.smear, out=a.out)
    else:
        blind(a.n, a.workers, out=a.out, source=(a.source or ["qmc"])[0])


if __name__ == "__main__":
    main()
