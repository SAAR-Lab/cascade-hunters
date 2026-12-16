# Cascade Hunter — inverting the simulator

Our approach to challenge 2.3. **We do not train a model to guess the cascade: we invert the public generator.**
For every map, an analysis-by-synthesis engine re-renders the map, without noise, for candidate cascades. It fits
the instrument parameters until the current channel is reproduced, and ranks the candidates by the quality of that
fit. A learned network only proposes candidates; it never decides.

Code: `src/cascade_hunters/hunt/` (the starter kit is unchanged). Tests: `tests/`. One-command reproduction:
`scripts/run_all.sh`.

## Why this works

1. **The generator is public and deterministic.** The exact forward operator is `make_pseudo` itself, called
   with noise off. `hunt/render.py` re-implements it, vectorised, and matches it to round-off (gate G1).
2. **The current channel carries no additive noise in the pseudo-experiments.** `params_for` starts from
   `nuisance_off()`, which sets `current_noise = 0`, and no family switches it back on. White, floor and 1/f noise
   act on dI/dV only. Column jitter and tip glitches multiply whole columns, so a per-column scale removes them.
   The stored current equals the noise-free model up to a per-column scale, to float32 precision (gate G0;
   `checks g0` verifies it on the files of any split).
3. **The truth is one of 86 grid nodes**, drawn uniformly. Deterministic does not mean identifiable, so the checks
   also test whether neighbouring cascades can be told apart (gate G3).

## Pipeline

```
map ──► proposers ─────────────► exact fit of the shortlist ──► widen if the best fit is bad ──► calibrated p ──► near-mass decision
        table search (physics)     profiled misfit on current      k = 10 → 20 → 40 → 86           softmax of −log R    argmax_j Σ_k A[j,k] p_k
        ∪ CNN (optional)                                                                                              finite sigmas with floors
```

| Step | Module | What it does |
| --- | --- | --- |
| Operator | `render.py` | Generator stages in the generator's order: nearest filling with Gauss–Hermite smear in ν, f + r_cf·c, broadening, shift by dE0 + γ_tip·ν, transmission, cumulative trapezoid, I(0) = 0, set point. The broadening is linear, so it is applied once per theory filling and cached. Equal to `make_pseudo` to ~1e-13. |
| Objective | `objective.py` | R = Σ_j (1 − cos²(y_j, m_j)): per-column scale profiled in closed form (`a_j = y·m / m·m`), each column weighted by 1/‖y_j‖². Columns with a zero model count as fully missed. |
| Transmission | `objective.varpro` | τ(V) is a free Legendre series of degree 5. It contains the generator's exp(κV/100)(1 + c1V + c2V²) to ~1e-7, and it enters linearly, so it is profiled (alternating least squares, warm-started). This removes the transmission/broadening local minima. |
| Gate map | `gatemap.py` | V_cnp, lever arm and c_nl act only through the nearest theory filling, so the objective is a staircase with zero gradient. Search: table E[j, i] = misfit of observed column j against filling i, then about 195,000 gate maps by lookup, then exact local refinement. |
| Other instrument parameters | `fit.py` | dE0, γ_tip, T, lock-in, Gaussian width, σ_ν, r_cf by bounded least squares, alternating with the gate search, from two broadening starts. If the best misfit per column exceeds 2·10⁻⁴, a second, finer pass runs with more starts, on the best candidates only. |
| Proposers | `propose.py`, `cnn.py` | The table search alone, on all 86 cascades, with nominal instrument parameters, is robust to miscalibration. Optional: a CNN on current + dI/dV + mask. The proposers' top-k are united. |
| Decision | `decide.py` | p_k ∝ exp(−log(R_k + 10⁻⁷)/τ), with τ calibrated on fresh seeds; unfitted candidates get 0. This is a profiled approximation of the marginal likelihood, and it is named as such. The CNN is **not** multiplied in (same map, evidence counted twice). The answer is the node with the highest expected near-hit, Σ_k A[j,k] p_k, where A is the scorer's near matrix. Sigmas are posterior standard deviations, with floors of 0.01° for θ, 0.5 for ε and 0.05 for w0/w1. `validate_rows` refuses NaN, inf or non-positive sigmas. |
| Edge prior | `pipeline._edge_penalty` | **Off by default** (ablation). The generator drops columns outside the true cascade's filling range, which leaks ν_max. The bench reports the score with and without it. |

## Gates (checks.py)

| Gate | Command | Passing criterion |
| --- | --- | --- |
| G0 current is noise-free | `checks g0 --split test` | roughness of the split's current ≈ generator with `current_noise = 0`, ≪ generator with 0.005 nA |
| G1 operator = generator | `checks g1` | max relative difference ~1e-13; misfit at true parameters ~1e-14 |
| G2 recovery | `checks g2` | true cascade fitted to ≲1e-4 per column at level hard, from a nominal start |
| G3 identifiability | `checks g3 --pairs w0w1` / `--pairs eps2` | neighbours that the scorer does **not** forgive (other w0/w1, ε ± 2) fit worse than the truth |

The scorer forgives one step in θ (0.02 ≤ 0.021) and in ε (|Δε| ≤ 1), but requires w0/w1 to be exact, so G3 targets
w0/w1 and ε ± 2.

## Validation

`bench.py` draws maps exactly as `_pseudo_set.main` draws the official set (uniform cascade, profiles balanced per
level, jitter 0.7–1.3, float32 storage), runs the hunter and the starter-kit baseline on the **same** maps, scores
both with the official `score()`, and gives a bootstrap interval stratified by level for each score and for the
difference. `--split_half` calibrates τ on one half and evaluates on the other.

## Task 3 (explore.py)

The same engine fits real maps, with three changes:
- The objective is χ² with a noise level estimated from the data.
- Gaussian priors come from each panel's meta: gate calibration read off the paper, temperature and lock-in.
  They stop a good fit from hiding behind impossible instrument settings.
- The output is a table over all cascades plus a residual map in (V, ν), not a label.

The authors' twist angle is compared only afterwards.

Points to settle before reading physics off the fits:
- **Wong 2020 and Oh 2021 may not be the same device.** The README calls them two measurements of the same device,
  but the dataset's panel metadata give 1.13° with 0.4 % heterostrain for the Oh 2021 panels and 1.06° for Wong
  2020 fig. 1c. Check the papers panel by panel.
- **IPT is biased against QMC.** IPT makes the pinned windows narrower and the resets earlier; fit the QMC
  reference cascades with the same engine before reading ε.
- **A large residual is not, by itself, missing physics.** Digitisation, the bias window and unmodelled instrument
  effects can cause it too.

## Cost

About 10 s per candidate on one core (2 broadening starts), plus a second pass on flagged maps. With k = 10 that
is about 1.5–2 min per map, so the 240 test maps take about 1 h on 8 cores. The table proposer costs about 0.1 s
per cascade.

## Results so far (local data, not the official set)

These come from 4 cascades we computed with `tbg-ipt` (θ = 1.05°, ε = 5, 6, 7, 8, w0/w1 = 0.8, T = 11.6 K,
`IPT_TERMS=lmf`, `--dw 0.5`) and maps drawn the official way:

| Check | Result |
| --- | --- |
| G0 on the local test split (24 maps) | roughness median 3.5e-3, the same as the generator with `current_noise = 0` (3.5e-3); with 0.005 nA it is 1.1e-1. Verdict: noise-free |
| G1 (12 maps, all profiles and levels) | operator vs generator 2.5e-14; misfit at the true parameters 4.3e-15 |
| Unit tests (`pytest -q`, toy cascades) | 27 passed, including G1 for 4 profiles × 3 levels and G2 on hard maps |
| Bench, 18 fresh maps (6 per level), paired | hunter near 1.00 and exact 1.00 at every level; baseline near 1.00 / 1.00 / 0.83 (easy / medium / hard). True-cascade misfit per column: median 1.7e-9, max 2.0e-4; best wrong cascade ≥ 3.2e-3; median 44 s per map with 4 candidates |
| Task 3 on a synthetic real-like panel (current noise 0.01 nA) | finds the true cascade, χ²/dof 6.2 against 13.8 for the next one |

Four cascades separated by Δε ≥ 1 are much easier than 86 cascades with three w0/w1 values. G3 on w0/w1
neighbours and the full bench need the official data.

## Local test data

`tools/make_local_dataset.py` builds a dataset in the official layout from `tbg-ipt` sweep folders, with
pseudo-experiments drawn the official way. We used it to test the whole pipeline on four cascades we computed
ourselves (θ = 1.05°, ε = 5–8, w0/w1 = 0.8) where huggingface.co was unreachable. **Those numbers are not an
estimate of the test score**: that needs the 86 official cascades (`bench.py` on the real data).

## Results on the official data (16 December 2026)

Run on the official Hugging Face dataset (86 IPT cascades, 60 dev maps, 240 test maps from the secret seed).

| Check | Result |
| --- | --- |
| G0 on the official **test** split (240 maps) | roughness median 4.5e-3, max 3.0e-2; generator with `current_noise = 0`: 5.0e-3 / 2.5e-2; with 0.005 nA: 1.0e-1. Verdict: noise-free. Dev split: same verdict |
| G1 on the official cascades (24 maps) | operator vs generator 3.4e-14; misfit at the true parameters 4.4e-15 |
| Dev split (60 maps, answers known) | **near 1.00 / 1.00 / 0.95, overall 0.975** (baseline 0.833); exact 1.00 / 1.00 / 0.90. The true cascade has the lowest misfit on 59 of 60 maps (smallest margin to the next cascade ×3.1) |

The one dev miss (pe_2730, hard, miscalibrated) was a failed optimisation, not a lack of identifiability: from the
usual starts (tip gating γ_tip = 0) the true cascade stalled at 2.6e-2 per column and ranked 18th; from
γ_tip = +1.2 meV/ν it reaches 6e-4, ten times better than the best wrong cascade (6.9e-3).

Changes made after running on the official data:
- **Speed (same results).** `objective.varpro` solves the normal equations with per-column Gram matrices
  computed once (an error δ in the transmission changes the misfit only at O(δ²)); `render.Operator` crops the
  broadened rows to the bias window ± 60 meV. One fit: ~200 s → ~13 s; G1 and the unit tests unchanged.
- **Rescue** (`Hunter.rescue`, `fit.GAMMA_STARTS`): when no cascade fits below 1e-3 per column after widening to
  all 86, the 24 best are refitted from γ_tip = ±1.2 starts, then the finer pass on the best two.
- **Decision tie tolerance** (`decide.TIE_TOL = 0.01`): an expected near-hit within 0.01 of the best counts as a
  tie and goes to the most probable node, as the code comment intended (a 1e-9 tolerance let stray mass of ~1e-4
  move answers to a neighbour). Dev: same near-hit rate, exact 0.70 / 0.95 / 0.60 → 1.00 / 1.00 / 0.90.
- **Calibration**: τ = 0.44, fitted on the dev fits (`models/calibration.json`); it barely matters because the
  misfit gaps are large.
- `predict` recomputes the decision from the cached misfits, so recalibrating does not refit.

Cost on 14 workers (16-core machine): about 8–10 min per map per worker, 66 min for the 60 dev maps.

## Running everything on GitHub Actions

- `.github/workflows/ci.yml`: unit tests on every push and pull request (toy cascades, no dataset).
- `.github/workflows/pipeline.yml` (Actions tab → *pipeline* → *Run workflow*): the whole run, end to end.
  1. `prepare`: dataset download (cached by dataset revision), unit tests, gates G0 (test and dev, blocking) and G1.
  2. `fit`: 15 parallel shards (dev 3, test 12; `predict --shard i/n`), ~1 h each on a 4-vCPU runner. Fits are
     cached per map and saved even after a timeout, so re-running a failed shard resumes it; the cache key hashes
     the fitting code only.
  3. `task2`: τ calibrated on the dev fits (`hunt.calibrate`), dev score, `submissions/hunter_test.csv`;
     `--require_cached` makes it fail if any map is missing instead of silently refitting.
  4. `task3`: the four STM panels (Wong 2020 fig. 1c low/high res, Oh 2021 fig. 1c/1d; dI/dV, |ν| ≤ 3.9,
     86 cascades each) and the IPT vs QMC bias (`hunt.task3 features`, `hunt.task3 blind`).
  5. `report`: `results/REPORT.md` (`hunt.report`) in the run summary and the `results` artifact; with
     *commit_results* checked, the submission, calibration and report are committed back.
- `scripts/run_all.sh` runs the same sequence on one machine.

## Task 3 engine changes for real data

- Only the flat-band columns are fitted (|ν| ≤ 3.9 under the authors' calibration; `--nu_window`) and, for dI/dV,
  |V| ≤ 60 mV (`--emax`). Beyond |ν| = 4 the remote bands are the brightest features of the maps; kept, they
  dragged the gate map and the broadening (Wong 2020 fig. 1c: χ²/dof 3640 → 1070, prior penalty 451 → 21).
- Wider bounds than for the pseudo-experiments (`explore.LO_R/HI_R`): σ_E up to 20 meV, σ_ν up to 0.3,
  dE0 ±10 meV, γ_tip ±8 meV/ν, transmission background. Otherwise the unmodelled broadening went into the measured
  temperature and lock-in amplitude.
- Starts from tip gating ±1.2 meV/ν as in task 2, and the fits over the 86 cascades run in parallel (`--workers`).
- IPT vs QMC (`hunt.task3 features`): the total width of the pinned windows over ν ∈ [0, 4) is 2.60 for the QMC
  reference (cascade_plot_2: THF, no strain, 11.6 K, the IPT grid's model and temperature) and at most 2.15 over
  the 86 IPT nodes (1.65–1.80 at θ ≈ 1.05°, w0/w1 = 0.8, ε = 6). IPT narrows the windows by about 30 %, and the
  width grows with ε, so an IPT fit of a QMC-like sample is pushed to large ε: read a large fitted ε as biased
  upward. The QMC run's (θ, ε, w0/w1) are not stated in its README; we assume the THF set of Rai, Crippa et al.
- The theory μ(ν) stored with the IPT grid (~200 meV over ν = 0–3.5 at ε = 6) includes the uniform Hartree term
  and is not comparable as is with the measured μ(ν) (~20 meV); only the jumps at integer fillings would be.

## The IPT twin of the QMC reference (tbg-ipt)

tbg-ipt's default parameters are the THF set of arXiv:2509.18256 (θ = 1.05°, w0/w1 = 0.8, ξ = 10 nm, ε = 6). With
Lorenzo Crippa's mean field (`IPT_TERMS=lmf`) and T = 11.6 K this is the model, point and temperature of the QMC
reference `cascade_plot_2`, so an IPT cascade there differs from the QMC only by the impurity solver
(`scripts/run_twin.sh`; 40 of 41 fillings converged, ν = 4.0 did not and is dropped).

| cascade | pinned width per [k, k+1), k = 0..3 | total | resets |
| --- | --- | --- | --- |
| QMC (CT-HYB) | 0.70, 0.75, 0.70, 0.45 | **2.60** | 1.23, 2.27, 3.38 |
| IPT twin, same point | 0.40, 0.35, 0.40, 0.40 | **1.55** | 0.28, 1.33, 2.08 (+2.42, 2.83), 3.42 |
| IPT grid θ = 1.04, ε = 6 | 0.40, 0.35, 0.40, 0.50 | 1.65 | as the twin |
| IPT grid θ = 1.06, ε = 6 | 0.40, 0.50, 0.40, 0.50 | 1.80 | as the twin, + 1.98 |

(Ridge of the total A smeared by 2 meV, pinned = within 4 meV of E_F, reset = ridge jump > 8 meV; `task3 compare`.)

- At identical parameters IPT narrows the pinned windows by about 40 % (1.55 against 2.60): the solver bias,
  measured without any assumption on the QMC run's parameters.
- The twin sits between the grid nodes θ = 1.04 and 1.06 at ε = 6: our tbg-ipt run reproduces the official grid.
- The resets are not uniformly earlier: in [2, 3) much earlier and split (2.08 against 2.27), in [1, 2) slightly
  later (1.33 against 1.23).
- No IPT node reaches the QMC width (at most 2.15, growing with ε), so an IPT fit of a QMC-like real sample is
  pushed to large ε: a large fitted ε is biased upward.
