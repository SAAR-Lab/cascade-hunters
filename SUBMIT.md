# Cascade Hunters: submission

**Team repository (public, reproduces everything):** https://github.com/SAAR-Lab/cascade-hunters
**Scored file (task 2):** [`submissions/hunter_test.csv`](submissions/hunter_test.csv): 240 rows,
`id, theta, eps, w0w1, theta_sigma, eps_sigma, w0w1_sigma`.
**Full write-up:** [SOLUTION.md](SOLUTION.md). **Generated report:** [results/REPORT.md](results/REPORT.md).

> **In one sentence.** We do not train a model to guess the cascade: we **invert the public generator**. Each map
> is re-rendered without noise for candidate cascades, the instrument is fitted until the current is reproduced,
> and the candidates are ranked by that fit. The same engine is then turned to the real STM maps.

---

## Task 2 (Identify, scored)

### Method (`src/cascade_hunters/hunt/`)

| Step | What it does |
|---|---|
| Exact operator (`render.py`) | Re-implements `make_pseudo` (vectorised, broadening cached per filling); equal to the generator to ~1e-13 (gate G1). |
| Noise-free channel (gate G0) | The current channel of the pseudo-experiments carries no additive noise: jitter and glitches multiply whole columns, so a per-column scale removes them. Checked on the official test and dev files. |
| Objective (`objective.py`) | R = Σ_columns (1 − cos²(data, model)); per-column scale and a degree-5 Legendre transmission are profiled out (variable projection). |
| Gate map (`gatemap.py`) | The gate calibration acts through a staircase with zero gradient: table search over ~195,000 gate maps, then exact refinement. |
| Instrument (`fit.py`) | dE0, tip gating γ_tip, T, lock-in, broadening, σ_ν, r_cf by bounded least squares, alternating with the gate search. |
| Shortlist and widening | Table search over all 86 cascades proposes; the shortlist widens 10 → 20 → 40 → 86 while the best fit is poor; a **rescue** refits from γ_tip = ±1.2 meV/ν starts when nothing fits below 1e-3 per column. |
| Decision (`decide.py`) | Calibrated softmax of −log R (τ = 0.44 fitted on dev), answer = node with the highest expected near-hit under the scorer's own tolerance matrix; ties within 0.01 go to the lowest-misfit node. σ = posterior standard deviations with floors (0.01°, 0.5, 0.05). |

### Results

| Split | easy | medium | hard | overall (weighted 1:2:3) |
|---|---|---|---|---|
| Dev, near hits (60 maps, answers known) | 1.00 | 1.00 | 0.95 | **0.975** (baseline 0.833) |
| Dev, exact hits | 1.00 | 1.00 | 0.90 | |

* The true cascade has the lowest misfit on **59 of 60** dev maps; the smallest margin to the next cascade is ×3.1.
  The one miss (pe_2730, hard, miscalibrated) was an optimisation failure, not a lack of identifiability: from
  γ_tip = +1.2 the truth fits ten times better than any wrong cascade. This is why the rescue was added.
* **Test (240 maps):** the rescue was needed on 6 maps; their best misfit went from 1-6e-3 to 1e-5-1e-11 per column
  (1.5e-3 for pe_1560). The winner lay outside the table search's top 10 on only 2 of 234 maps, so widening matters.
* Unit tests: `pytest -q` (29 tests). Cost: ~10 min of one core per map; the 300 maps run in ~1 h on GitHub Actions
  (15 shards, `.github/workflows/pipeline.yml`).

---

## Task 1 (Compare): cascade features in experiment and theory

The usual ridge criterion (column maximum within 4 meV of E_F) finds **no** pinned window in Wong 2020: the real peaks
are broad, shifted by tip gating, and the remote bands take the maximum. We therefore defined three robust
observables (`hunt/signatures.py`) and apply **the same code** to data, theory (QMC, tbg-ipt, grid nodes) and to the
fits seen through the fitted instrument:

* **W(ν):** spectral weight within ±4 meV of E_F over the window mean (pinned when W ≥ ½ max);
* **E_c(ν):** centroid; its jumps are the **resets**, its values either side the **branch energies**;
* **dip(ν)** = 1 − D(E_F) / min(highest peak left, right within 15 meV): > 0 a dip at E_F, < 0 a peak.

| Map | Pinned fraction / median dip per ν interval | Minima of the E_F weight |
|---|---|---|
| Wong 2020, low res, 6 K | [−3,−2) 0.38/−0.03 · [−2,−1) 0.90/−0.04 · [−1,0) 0.58/−0.11 · ν > 0: 0.00/+0.75…+0.99 | −2.10, −1.10 |
| Oh 2021 Device B (= Wong's device), 0.2 K | [−4,−3) 0.38/−0.06 · [−3,−2) 0.64/+0.20 · [−2,−1) 1.00/−0.31 | −2.60 |
| Oh 2021 Device A (1.13°, 0.4 % strain), 0.25 K | pinned on both sides except [−1,0) 0.00/+0.76 and [2,3) 0.42/+0.55 | −2.50, 0.00, 2.16, 3.04 |
| QMC reference (THF, 11.6 K) | 0.44-0.58 per interval, dip within ±0.03 | every integer |

**Where theory works**
* **Pinning on the hole side**, on the same device at 6 K and at 0.2 K.
* **The minima of dI/dV(E_F) at integer fillings** that Wong reports (we find them at −1.03 and −2.09). Every theory
  reproduces them (QMC prominences 4-10): they are the resets, not missing physics.

**Where theory fails**
1. **Near charge neutrality** (|ν| ≲ 1): the data peak sits 5-15 meV away from E_F on both sides, where every theory
   pins it at E_F.
2. **On Wong's electron side:** no weight at E_F at any ν > 0 (W ≈ 0.1, dip ≈ +0.95).
3. **At 0.2 K:** a gap at E_F appears inside the windows (Device B, [−3,−2): +0.20).

**Hypotheses for the failures, each tested quantitatively**

| Hypothesis | Verdict |
|---|---|
| Constant-current feedback (Wong 2020) | changes the dI/dV magnitude only; our observables are normalised per column |
| Tip-induced band bending (Xie 2019) | shifts the gate response; "negligible influence on the line shape" |
| Particle-hole breaking terms of the THF model; f-f hopping t0 = 2 meV (tbg-ipt runs) | the model stays exactly symmetric; the peak stays within 1.5 meV of E_F |
| Temperature (6 K instead of 11.6 K, tbg-ipt) | pinning gets *stronger* |
| Heterostrain 0.15 % (QMC set 3) | no dip, no asymmetry |
| Ordered K-IVC phase (QMC set 5, 5.8 K) | gap on [−2.55, −2) like Oh at 0.2 K; absent in Wong at 6 K |
| Particle-hole asymmetry of the single-particle bands beyond the THF model (Kang & Vafek, PRB 107, 075408 (2023); Hou et al., PRB 111, 125140 (2025)) | **not tested**: absent from the grid (computed for ν ≥ 0 only; its ν < 0 side is the particle-hole mirror, `_pseudo_set.mirrored`) and from tbg-ipt; open hypothesis |
| Tip state / local AA-site asymmetry | most compatible (Wong reports a tip crash that made the valence band "cross E_F without pinning") |

---

## Task 3 (Explore): where the real samples sit (blind fits)

dI/dV channel, flat-band columns only, wider instrument bounds for real data, χ² against a noise level estimated
from the data. **The measured twist angle is read only after the fit.** Every fit also includes:
* the CT-QMC reference and our IPT twin of it as extra candidates;
* a test of a dip at E_F;
* the attribution of the χ² gap between the best and next nodes to (ν, E) regions.

| Map | T | Best node θ / ε / w0/w1 | σ_θ (top 5) | χ²/dof | With dip at E_F (depth, width) | QMC / IPT twin χ²/dof | Measured |
|---|---|---|---|---|---|---|---|
| Wong 2020 fig1c low res | 6 K | **1.08 / 4 / 0.7** | 0.015 | 929 | 927 (0.10, 15 meV), rejected | 1469 / 1055 | 1.06° |
| Wong 2020 fig1c high res | 6 K | **1.08 / 4 / 0.7** | 0.015 | 1520 | 1519 (0.08), rejected | 3028 / 2002 | 1.06° |
| Wong low res, hole side only | 6 K | **1.08 / 4 / 0.7** | 0.015 | 1004 | 1005 (0.00), rejected | 1557 / 1322 | 1.06° |
| Wong low res, electron side only | 6 K | 1.00 / 4 / 0.8 | 0.023 | 259 | 179 (0.95, 11 meV), best node changes | 270 / 276 | 1.06° |
| Oh 2021 Device B fig1f (= Wong's device) | 0.2 K | 1.00 / **4 / 0.7** | 0.032 | 77 | 58 (0.79, 14 meV), best node unchanged | 89 / 94 | 1.06° |
| Oh 2021 Device A fig1c (0.4 % strain) | 0.2 K | 1.10 / 5 / 0.8 | 0.010 | 472 | 406 (0.86, 12 meV), best node changes | 731 / 503 | 1.13° |
| Oh 2021 Device A fig1d | 0.2 K | 1.04 / 10 / 0.9 | 0.015 | 91 | 88 (0.95, 15 meV), best node changes | 93 / 95 | 1.13° |

Table: [`results/real_experiments.csv`](results/real_experiments.csv). Per map, in `explore/<map>/`:
`summary.json`, `analysis.json`, `cascades.csv` and `best_fit.png`.

### The four judging points

**1. Which features drive the fit.**
* The χ² gap between the best node and its neighbours comes from the **branch energies**. On Wong high res the
  largest shares of the gap come from plateau columns at |E| > 30 meV (0.60) and at 10-30 meV (0.36), then from
  columns near integer filling at 10-30 meV (0.27). The shares can be negative, so they do not add up to 1.
* It does **not** come from the weight at E_F: the dip test changes neither the ranking nor θ on Wong.
* In data space, the fitted model matches the measured W(ν) and E_c(ν) far better on the hole side than on the
  electron side (dip distance 0.22 against 0.89).

**2. Consistency: Wong 2020 and Oh 2021 Device B are the same device.** Oh 2021, Methods: "Device B is Device A from
Ref. 20" (Ref. 20 = Wong 2020). The Device B map is not in the hackathon dataset; we fetch it from the authors' Zenodo
record (`scripts/fetch_oh_deviceB.py`).
* **ε = 4 and w0/w1 = 0.7 agree** on all three maps of the device (two resolutions at 6 K, Device B at 0.2 K).
* **θ differs:** 1.08 at 6 K and 1.00 at 0.2 K.
* At 0.2 K the fit requires a deep gap at E_F (depth 0.8, 14 meV), absent at 6 K and absent from the normal-state
  grid. Adding the gap leaves the cascade unchanged, but the gap cuts the pinned windows that fix θ. Device B also
  covers only ν −3.9…−1.1.
* **The hole side of Wong, fitted alone, gives exactly the whole-map answer** (1.08 / 4 / 0.7, no dip). The answer
  is carried by the side the theory describes.
* **Device A of Oh (0.4 % heterostrain) is a different sample**, and on it θ is not identified:
  * the instrument broadening goes to its bounds, because the grid has no strain;
  * on fig1d the 5 best nodes lie within 0.7 in χ²/dof over θ 1.04-1.08 and ε 6-10.

**3. The solver bias (IPT against QMC), measured and then propagated.**
* **The IPT twin.** With tbg-ipt we computed the IPT cascade at the **exact point, model and temperature of the QMC
  reference** (θ 1.05°, w0/w1 0.8, ε 6, 11.6 K; `scripts/run_twin.sh`).
  * At identical parameters IPT narrows the pinned windows by about 40 % (total width 1.55 against 2.60).
  * The resets move: much earlier in [2,3), slightly later in [1,2).
  * The twin falls between the grid nodes θ 1.04 and 1.06: our run reproduces the official grid.
* **Blind QMC test** (`task3 blind`, `explore/qmc_blind.json`): 8 pseudo-experiments made from the QMC reference
  (answer θ 1.02 / ε 9 / w0/w1 0.8), fitted against the IPT grid.
  * Results:

    | | θ | ε | w0/w1 |
    |---|---|---|---|
    | Answers of the 8 fits | 1.00 (×7), 1.02 (×1) | 10 (×8) | 0.9 (×8) |
    | Near hits | 8 / 8 | 8 / 8 | **0 / 8** |

  * To compensate for the narrower IPT windows, the fit pushes ε to the top edge of the grid and w0/w1 up. θ is not
    biased.
  * The misfit, 0.008-0.013 per column against ~1e-5 on the grid, flags the off-grid source.
* **Consequence for the real samples:**
  * ε = 4 is the *lower* edge of the grid (4-10), and the solver bias pushes ε *up*: the real ε is at most 4 within
    this model family;
  * w0/w1 is the least reliable of the three labels;
  * the grid fits every real map better than the QMC reference itself.

**4. Reproducibility.**
* `bash scripts/run_task3.sh` reruns every fit above from the spectra.
* `python -m cascade_hunters.hunt.report` rebuilds the tables.
* The CI workflow runs the same steps on GitHub Actions (`task3_only` input).

### Beyond the grid (stretch goal)

New tbg-ipt cascades, with the checks against QMC done first:
* the twin of the QMC point;
* runs at 6 K, the temperature of Wong's measurement;
* f-f hopping t0 = 2 meV, at ν = ±0.5…2.5.

None of these brings the theory closer on the electron side or near neutrality:
* the THF model stays particle-hole symmetric (μ(+ν) = −μ(−ν) exactly);
* cooling to 6 K *strengthens* pinning;
* t0 keeps the peak within 1.5 meV of E_F, when the data need 5-15 meV.

The missing physics is **local** (tip state, AA site), an **ordered state at low temperature**, or a
**particle-hole asymmetry of the bands** beyond the THF model (open, not tested).
* The gap of Oh's data near ν −2.5 at 0.2 K matches the ordered (K-IVC) QMC set.
* It matches what Oh et al. report at low temperature.

We also compared the chemical potential of Zhang 2026: it resets at 0.96, 2.02 and 3.03, against 0.8, 1.8 and 2.8 in
the IPT grid, which is the known early-reset bias of IPT. The amplitude of its sawtooth is 3.4-9× smaller than every
grid node, so it cannot measure ε.

---

## Conclusion

> The grid pins where the data pin: on the hole side, confirmed on the same device at 6 K (Wong 2020) and at 0.2 K
> (Oh 2021, Device B). Blind fits give **ε = 4 and w0/w1 = 0.7** for this device at both temperatures and
> **θ = 1.08 against 1.06 measured** at 6 K. The hole side alone gives the same answer, while the electron side needs
> a dip at E_F that the grid lacks. At 0.2 K a gap at E_F (depth 0.8, width 14 meV) appears; it leaves the cascade
> unchanged but pulls θ to 1.00. On the strained Device A the grid needs the instrument at its bounds and θ is not
> identified.
>
> For the theory's failures, we excluded several causes by direct test: the constant-current feedback, tip band
> bending, heterostrain up to 0.15 %, temperature, f-f hopping and the particle-hole breaking terms of the THF model.
> What is missing is local (tip, AA site), ordered, or a particle-hole asymmetry of the single-particle bands that
> the THF grid does not contain (Kang & Vafek 2023; not tested here).
>
> The IPT solver narrows the pinned windows by 40 % compared with QMC. On QMC-generated maps it recovers θ and ε but
> not w0/w1, and its misfit flags the bias. Read with that bias, the real ε is at most 4.

## Reproduce

```bash
pip install -e ".[hunt]"
bash scripts/run_all.sh          # gates G0/G1, task 2 (dev score, calibration, test CSV), task 3, report
bash scripts/run_task3.sh        # task 1/3 only: real-map fits, signatures, QMC blind test, Zhang mu
bash scripts/run_twin.sh         # IPT twin of the QMC point (needs tbg-ipt checked out next to this repo)
pytest -q
```
