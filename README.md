# Cascade Hunters: Teaching AI to Read Magic-Angle Graphene

A challenge of the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (15–17 December 2026).

> **This fork adds our solution, the Cascade Hunter** (`src/cascade_hunters/hunt/`): analysis by synthesis that
> inverts the public generator on the noise-free current channel, with a gate-map table search, profiled
> transmission and column scales, calibrated probabilities and a near-mass decision. Read [SOLUTION.md](SOLUTION.md);
> reproduce with `pip install -e ".[hunt]" && bash scripts/run_all.sh`; unit tests: `pytest -q`.
>
> - **Task 2 submission:** `submissions/hunter_test.csv`.
> - **Task 3 (real maps):** `bash scripts/run_task3.sh` fits Wong 2020 and Oh 2021 (Device A and Device B, fetched
>   from Zenodo by `scripts/fetch_oh_deviceB.py`). It writes the dip-at-E_F test, the χ² attribution and the robust
>   signatures to `explore/`, and `python -m cascade_hunters.hunt.report` gathers them in `results/REPORT.md` and
>   `results/real_experiments.csv`.
> - **IPT twin of the QMC point:** `bash scripts/run_twin.sh` (needs tbg-ipt checked out next to this repository).
> - **CI:** `.github/workflows/pipeline.yml` runs tasks 2 and 3 end to end on GitHub Actions (manual trigger).
>
> **Submission deliverables** (rebuilt by `python scripts/build_deliverables.py`):
> [two-page write-up](docs/Cascade_Hunter_Project_Write-Up.pdf) ·
> [presentation](docs/Cascade_Hunter_Project_Presentation.pdf) ([PPTX](docs/Cascade_Hunter_Project_Presentation.pptx)) ·
> [two-minute pitch script](docs/Cascade_Hunter_2min_Pitch.md) ·
> [pipeline figure](docs/cascade_hunter_pipeline.png) (editable: [Excalidraw](docs/cascade_hunter_pipeline.excalidraw), open it at excalidraw.com).
>
> ![Cascade Hunter pipeline](docs/cascade_hunter_pipeline.png)
>
> The starter kit below is unchanged.

Twist two graphene sheets by ~1.1° and the electrons start to behave collectively. In tunnelling spectra this shows up as a *cascade*:
as you add electrons, the energy levels jump step by step. Physicists can simulate cascades, but nobody knows which simulation
matches which real sample. **Teach a machine to tell.**

| | |
|---|---|
| Story and task details | https://omniscale-ai.github.io/cascade-hunters (the `docs/` folder) |
| Data (~300 MB) | https://huggingface.co/datasets/omniscale-ai/cascade-hunters |
| Solver for new theory points | https://github.com/omniscale-ai/tbg-ipt |
| Submit | https://forms.gle/fUJh65WQHAHHuTGy5 |
| Prize fund | **1,500 USD** |

## Start in one minute
```bash
pip install "cascade-hunters @ git+https://github.com/omniscale-ai/cascade-hunters"
```
```python
import cascade_hunters as ch
e  = ch.load_experiment("wong2020", "fig1c_low_res")   # real STM map: bias (mV) x gate (V)
th = ch.load_theory("th1.06_xi10_eps6")                 # theory cascade A(w, nu), theta = 1.06 deg, eps = 6
pe = ch.load_pseudo(ch.pseudo_ids("dev")[0], "dev")     # pseudo-experiment with a known answer
```
The dataset downloads on first use. To use a local copy, set `CASCADE_HUNTERS_DATA=/path`. Or open the notebooks:

| Notebook | What |
|---|---|
| [00_quickstart](notebooks/00_quickstart.ipynb) | a real cascade next to a theoretical one |
| [01_pseudo_experiments](notebooks/01_pseudo_experiments.ipynb) | what a microscope does to a spectrum; 4 distortion profiles × 3 levels |
| [02_baseline](notebooks/02_baseline.ipynb) | the baseline matcher, its score, and how to write a submission |
| [03_run_the_solver](notebooks/03_run_the_solver.ipynb) | compute new theory points with tbg-ipt |

## The tasks
1. **Compare.** Extract the cascade features (pinned windows, resets, branch energies) from experiment and theory, and set them side by side. Where does theory work, and where does it fail?
2. **Identify (scored).** For each of the 240 test pseudo-experiments, predict the generating model point (twist angle θ, dielectric constant ε, tunnelling ratio w0/w1), with uncertainties if you can.
3. **Explore.** Find where the real samples sit in parameter space. Fit θ, ε and w0/w1 blind, from the spectra alone; only then compare with the twist angle the authors measured (`twist_angle_deg` in each `meta.json`). That comparison tests your fit; it is not an input to it. Use the solver to go between grid points, and decide whether the best fit is where theory expects it or points to missing physics.

   Task 3 is judged on the argument, not on the numbers:
   - which cascade features drive the fit: widths of the pinned windows, reset positions, branch energies;
   - consistency: two measurements of the same device (Wong 2020 and Oh 2021) should land at the same point;
   - the solver bias: IPT makes the pinned windows narrower and the resets earlier, so check against the QMC reference before you read ε off a fit;
   - your code reproduces the fit from the spectra (the submission needs a link to a public repository).

**Stretch goal: go beyond the grid.** Compute new cascades with the solver at points we did not sample: finer steps in θ, ε and w0/w1 (`cascade_hunters.params.write_params`), or another temperature (`--T`). Show whether they bring theory closer to a real sample. Check the solver against the QMC reference first: IPT makes the pinned windows narrower and the resets earlier. Cost: about 20 minutes per cascade on 12 cores; one filling point fits on Colab ([03_run_the_solver](notebooks/03_run_the_solver.ipynb)). Not scored; we review it with task 3.

## Data
| Folder | What |
|---|---|
| `theory/ipt` | 86 cascades from fast approximate theory (THF model + DMFT/IPT): θ 1.00–1.10°, ε 4–10, w0/w1 0.7–0.9 |
| `theory/qmc` | accurate reference spectra (DMFT with CT-QMC) by L. Crippa |
| `pseudo/dev` | 60 pseudo-experiments with answers |
| `pseudo/test` | 240 pseudo-experiments without answers |
| `experiment` | real data: Wong 2020, Oh 2021, Choi 2021, Hu 2025, Zhang 2026 (CC BY 4.0); Xiao 2026 (quantum twisting microscope) and Yu 2022 (local compressibility), shared by their authors for this hackathon |

## Scoring
Submit through the form **https://forms.gle/fUJh65WQHAHHuTGy5**: a CSV with one row per test pseudo-experiment (`id, theta, eps, w0w1` and optionally `theta_sigma, eps_sigma, w0w1_sigma`) and a link to a public repository with code that reproduces it (required). See [submissions/](submissions/README.md).

Per difficulty level we measure:
- **exact hits:** all three parameters right;
- **near hits:** |Δθ| ≤ 0.02°, |Δε| ≤ 1 and the same w0/w1;
- **mean errors** in θ and ε;
- **coverage:** how often the truth lies within 2σ.

The overall score is the near-hit rate weighted easy 1 : medium 2 : hard 3. Check yourself on dev with `python -m cascade_hunters.score my_dev.csv`.

**Baseline on test** (exact / near): easy 89 / 99 %, medium 80 / 96 %, hard 57 / 71 %; overall 0.842. Beat it. On the 60 dev items, which notebook 02 scores, the same baseline gets 0.833: with 20 items per level the dev score is noisy, so do not tune to it.

**Test set replaced on 15 December 2026.** The first version could be reproduced from the public generator and its seed; the new one comes from a secret seed and has new ids. If you downloaded `pseudo/` before, download it again (delete your local Hugging Face cache of the dataset first).

## Citation and licences
- Code: MIT (this repository and tbg-ipt). The data keep the licences of their sources; see each folder's README in the dataset.
- Solver and theory grid: tbg-ipt, https://github.com/omniscale-ai/tbg-ipt.
- THF model and DMFT: G. Rai, L. Crippa et al., *Phys. Rev. X* **14**, 031045 (2024).
- THF parameters: D. Călugăru et al., arXiv:2303.03429 (Low Temp. Phys. 49, 640 (2023)).
- Experiments: the paper of each dataset, as given in its README.

Organisers: Andrey Ustyuzhanin (Constructor), with Tim Wehling, Alexander Lichtenstein and Lorenzo Crippa (University of Hamburg).
