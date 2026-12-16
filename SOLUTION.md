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

## Project deliverables

- [Project write-up (DOCX, importable into Google Docs)](docs/Cascade_Hunter_Project_Write-Up.docx)
- [Project write-up (PDF)](docs/Cascade_Hunter_Project_Write-Up.pdf)
- [Project presentation (PowerPoint)](docs/Cascade_Hunter_Project_Presentation.pptx)
- [Project presentation (PDF)](docs/Cascade_Hunter_Project_Presentation.pdf)
- [Editable Excalidraw architecture source](docs/cascade_hunter_architecture.excalidraw)

The deck follows the supplied presentation template and uses one hand-drawn-style architecture figure. The earlier charts and draft figures have been removed.
