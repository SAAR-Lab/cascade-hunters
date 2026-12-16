"""One Markdown report of a full run (task 2 and task 3), for the CI summary and the results artifact.

    python -m cascade_hunters.hunt.report --out results/REPORT.md

Reads what the pipeline wrote: results/g0_*.json, results/g1.json, .hunt_cache/{dev,test}, submissions/*.csv,
models/calibration.json, explore/*/summary.json, explore/qmc_features.json, explore/qmc_blind.json. Missing pieces
are reported as missing, not skipped silently.
"""
import argparse, csv, glob, json
from pathlib import Path
import numpy as np


def _load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _cache(split):
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(f".hunt_cache/{split}/*.json"))]


def task2(lines):
    lines.append("## Task 2: identify the generating cascade\n")
    for split in ("test", "dev"):
        g0 = _load(f"results/g0_{split}.json")
        if g0:
            q = lambda x: f"median {np.median(x):.1e}, max {np.max(x):.1e}"
            lines.append(f"- **G0 ({split})**: current roughness {q(g0['observed'])}; generator without current noise "
                         f"{q(g0['ref_noise_free'])}, with 0.005 nA {q(g0['ref_noisy'])} -> **{g0['verdict']}**")
    g1 = _load("results/g1.json")
    if g1:
        lines.append(f"- **G1**: operator vs generator {g1['max_rel_diff']:.1e}; misfit at the true parameters "
                     f"{g1['max_misfit']:.1e}")
    cal = _load("models/calibration.json")
    if cal:
        lines.append(f"- **Calibration**: tau = {cal['tau']:.3f} ({cal.get('source', '')})")
    dev = _cache("dev")
    if dev:
        from ..io import dev_answers, theory_index
        from ..score import score, report
        from .decide import probabilities, decide, near_matrix
        ans = dev_answers(); idx = theory_index(); A = near_matrix(idx)
        tau = cal["tau"] if cal else 0.5
        sub = {r["id"]: decide(probabilities(r["misfit"], tau), idx, A) for r in dev}
        res = score(sub, {r["id"]: ans[r["id"]] for r in dev})
        true_best = sum(min(r["misfit"], key=r["misfit"].get) == ans[r["id"]]["cascade"] for r in dev)
        lines.append(f"- **Dev ({len(dev)} maps, answers known)**: true cascade has the lowest misfit on "
                     f"{true_best}/{len(dev)}\n\n```\n{report(res)}\n```")
    test = _cache("test")
    if test:
        best = np.array([min(r["misfit"].values()) for r in test])
        lv = {l: sum(r["level"] == l for r in test) for l in ("easy", "medium", "hard")}
        flagged = [r["id"] for r in test if min(r["misfit"].values()) > 1e-3]
        rescued = [r["id"] for r in test if any(w.get("k") == "rescue" for w in r.get("widening", []))]
        lines.append(f"- **Test ({len(test)} maps; {lv})**: best misfit per column median {np.median(best):.1e}, "
                     f"95th pct {np.percentile(best, 95):.1e}, max {best.max():.1e}; above 1e-3 (no convincing fit): "
                     f"{flagged or 'none'}; rescued: {rescued or 'none'}")
        sub = Path("submissions/hunter_test.csv")
        if sub.exists():
            rows = list(csv.DictReader(open(sub)))
            lines.append(f"- **Submission**: `{sub}` ({len(rows)} rows)")
    lines.append("")


def task3(lines):
    lines.append("## Task 3: real samples (blind fit; measured twist angle read afterwards)\n")
    sums = [json.loads(Path(f).read_text()) for f in sorted(glob.glob("explore/*/summary.json"))]
    if not sums:
        lines.append("_no explore results_\n")
    else:
        lines.append("| panel | channel | cols x bias | best cascade | theta | eps | w0/w1 | chi2/dof | misfit/col | "
                     "measured twist | top 5 (theta, eps, w0/w1) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in sums:
            b = s["best"]
            top = "; ".join(f"{t['theta']:.2f}, {t['eps']:.0f}, {t['w0w1']:.1f}" for t in s["top5"])
            lines.append(f"| {s['dataset']}/{s['panel']} | {s['channel']} | {s.get('n_cols', '?')} x "
                         f"{s.get('n_bias', '?')} | {b['cascade']} | {b['theta']:.2f} | {b['eps']:.0f} | "
                         f"{b['w0w1']:.1f} | {b['chi2_dof']:.0f} | {b.get('misfit_col', float('nan')):.3f} | "
                         f"{s.get('measured_twist_deg')} | {top} |")
        lines.append("")
        lines.append("Fitted instrument parameters of the best cascade:\n")
        for s in sums:
            b = s["best"]
            keys = ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip", "T_exp", "V_mod", "sigma_E", "sigma_nu", "r_cf")
            lines.append(f"- {s['dataset']}/{s['panel']}: " + ", ".join(f"{k} {b[k]:.3g}" for k in keys if k in b)
                         + f"; prior penalty {b['prior_penalty']:.1f}")
        lines.append("")
    feat = _load("explore/qmc_features.json")
    lines.append("### Solver bias: IPT against the CT-QMC reference\n")
    if feat:
        tp = feat["ipt_total_pinned"]
        lines.append(f"- Total width of the pinned windows over nu in [0, 4): **QMC {feat['qmc_total_pinned']:.2f}**; "
                     f"IPT range {min(tp.values()):.2f}-{max(tp.values()):.2f} over the 86 nodes.")
        lines.append(f"- QMC resets: " + ", ".join(f"{r:.2f}" for v in feat["qmc"].values() for r in v["resets"]))
        row = lambda th, w: " ".join(f"eps{e}: {tp[n]:.2f}" for e in range(4, 11)
                                     if (n := f"th{th}{w}_xi10_eps{e}") in tp)
        lines.append(f"- IPT, theta 1.04, w0/w1 0.8: {row('1.04', '')}")
        lines.append(f"- IPT, theta 1.06, w0/w1 0.8: {row('1.06', '')}")
    blind = _load("explore/qmc_blind.json")
    if blind:
        lines.append("- Blind IPT fit of pseudo-experiments drawn from the QMC cascade:")
        for r in blind:
            a = r["answer"]
            lines.append(f"  - {r['profile']}, {r['level']}: theta {a['theta']:.2f}, eps {a['eps']:.0f}, "
                         f"w0/w1 {a['w0w1']:.1f} (best misfit {r['best_misfit']:.1e})")
    lines.append("")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/REPORT.md")
    a = ap.parse_args(argv)
    lines = ["# Cascade Hunter: end-to-end results\n"]
    task2(lines); task3(lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
