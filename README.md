# RA-LOC (`ver1.15`): Reproducibility & Boundary-Analysis Archive

**Paper Title:** *Runtime Shielding and Boundary Analysis of Untrusted External Planners for Wireless Sensor Network Localization*

**Authors:** Gang Peng\* (`penggang@dgcu.edu.cn`, [ORCID: 0009-0001-7019-8986](https://orcid.org/0009-0001-7019-8986)), Qiang Chen, Zhitao Cui  
**Affiliation:** School of Artificial Intelligence, Dongguan City University, Dongguan 523808, China  
**Funding:** This work was supported by the Dongguan City University Natural Science Foundation (Grant No. 2022YZDYB01Z). The authors declare no conflicts of interest.  
**Repository:** https://github.com/glky504/RA-LOC  
**License:** MIT (`LICENSE`) | **Citation:** `CITATION.cff` | **Data Dictionary:** `DATA_DICTIONARY.md` | **Checksums:** `SHA256SUMS.txt` | **Contributing:** `CONTRIBUTING.md`

This repository contains the complete MIT-licensed (`LICENSE`) simulation and 64-bit CSPRNG-nonce request-correlated binary-IPC OS-watchdog source code, both a direct-dependency manifest (`requirements.txt`) and a minimal transitive dependency lockfile (`requirements.lock`, 14 exact packages; full host environment archived separately in `host_pip_freeze_snapshot.txt`), a recorded runtime snapshot (`data/env_versions.json`, `version = "ver1.15"`), a strict RFC-8259 parameter provenance manifest (`data/parameter_provenance_manifest.json`, `schema_version = "ver1.15"`), **89** deterministic summary and raw node-/call-/session-/calibration-/bank-/episode-level CSV datasets (including all **8,000** evaluations of the split-plot shared-trajectory variance decomposition, exact integer counts for all 20 external-validity banks, 45-calibrator comparative quantile-tail diagnostics with 60,000-resample bootstrap & Clopper-Pearson/Fisher tests, and all **10,000** per-node stage-timed records, **25** session summaries, and **4,738** per-call event traces separating `scheduled_fault_mode`, `proposal_missing`, and `effective_injected_mode` across the 5-session × 5-configuration paced/burst hybrid live-host-IPC + simulated-RF tight-deadline audit), automated CSV-to-LaTeX table (`12` empirical tables) and figure (`6` vector figures) generators, the point-by-point reviewer response (`paper/response_to_reviewers.md`), and the compiled 18-page `IEEEtran` journal manuscript (`paper/main.pdf`, `~180`-word abstract, `0` LaTeX/Package/BibTeX warnings, `0` Overfull boxes, balanced final reference columns).

---

## Directory Structure

- `LICENSE`: MIT License text for double-anonymous peer-review archival.
- `code/`
  - `wsn_env.py`: 2D mixed-LOS/NLOS WSN physical environment, obstacle/faulty-anchor generators, synthetic UWB-inspired ranging-level proxy environment (with symmetric peer-to-peer cooperative NLOS physics), synthetic CIR-inspired skew proxy $c_{ij}$ and contextual link-advisory $a_{ij}$ generators, RNG-decoupled position priors, and WLS / Huber-IRLS / RANSAC-NLOS solvers.
  - `runtime_verifier.py`: Deterministic Runtime Assurance (RTA) multi-party shield, joint target/anchor/cooperative-relay energy ledgers, optional progressive per-node shared-anchor fair quota (`max_anchor_draw_mj`), worst-case per-link cost reservation multiplier, zero-clipping latency pre-reservation (+ optional OS watchdog preemption/handoff & solver padding), CIR-weighted Simplex-style deterministic fallback controller, exact order-statistic extended-real DTM-CP, and Conditional Finite Split-CP + Trivial Domain Abstention (`Cond-Finite-CP + D-Abstain`).
  - `planner_interface.py`: Three-layer IPC ingress and full-critical-path watchdog (`SubprocessWatchdogExecutor`, `standby_pool_size = 3`):
    1. *Layer 1 (Bounded Binary Transport Framing)*: `text=False, bufsize=0`, 512-byte chunked reads capped strictly at `MAX_IPC_FRAME_BYTES = 2048` UTF-8 bytes (`2 KiB`, maximum permitted wire frame inclusive of the `17`-byte `<16-hex>\t` header and `\n`, aborted upon reaching the `2,049`-byte oversize-detection buffer cap), single-slot `queue.Queue(maxsize=1)`, and idle-window unsolicited-output taint detection;
    2. *Layer 2 (64-Bit CSPRNG-Nonce Request-Reply Correlation)*: Per-invocation 64-bit CSPRNG nonce (`secrets.token_hex(8)`) verified in constant time (`secrets.compare_digest`) against the `<16-hex>\t<json>\n` wire header, rejecting delayed cross-request extra replies and mismatched request-ID headers (`IPC_REQUEST_ID_MISMATCH`) and rotating desynchronized workers (request–reply stream correlation rather than keyed cryptographic origin authentication; content validity and safety are enforced downstream by closed-key schema + Stage-1 shielding);
    3. *Layer 3 (Bounded Structural & Schema Validation)*: Strict UTF-8 decoding, linear $\mathcal{O}(L_{\max})$ depth pre-scan (`<= 4`), non-finite constant rejection, and closed-key JSON Schema validation;
    alongside `UntrustedStochasticPlanner` (USP), multi-generation `StochasticCEMPlanner`, and strategic `AdversarialDrainPlanner` (`Greedy-Anchor-Drain`).
  - `orchestrators.py`: Closed-loop execution engine for primary orchestration policies, zero-call CIR-only isolation baselines (`Fast-Path-Only-RA`, `Always-Simplex-RA`, `Gated-Simplex-RA`), strategic adversarial drain & progressive fair-quota policies, incomplete single-node diagnostic guard, complete abort-only multi-party guard, multi-generation `CEM` policies, two-stage `Pilot-Frozen-CP`, deterministic disagreement fallback (`Robust-CtxHeur-RA`), `MultiRound-ToAMS-RA` & `Oracle-NLOS-RA` references, randomized node-order permutations, and stochastic MAC ARQ retries.
  - `supplements_v17.py`: Signal separability (`Exp 0B`), reference baselines (`Exp 1D`), and held-out `Val-10` vs. `Bench-20` threshold sensitivity (`Exp 2C`).
  - `supplements_v18.py`: Fresh-scenario multi-estimand coverage (`Exp 1E`), stepwise guard/conformal ladder & 3-generation `CEM` (`Exp 1F`), sample-size vs. stopping-policy `Pilot-Frozen` decomposition (`Exp 2B`), 160-episode-row online ACI + strict monotone CRC (`Exp 3E`), corrupted-context attribution (`Exp 5B`), scale/density/contention (`Exp 6A`), cost (`±25%`) / allowance (`B_nom ± 20%`) / ARQ / tail / timing / constant perturbations (`Exp 6B`), symmetric-peer-NLOS UWB-inspired ranging proxy (`Exp 6C`), and strict RFC-8259 `parameter_provenance_manifest.json` (`schema_version = "ver1.15"`).
  - `supplements_v110.py`: Zero-call isolation baselines & 10-comparator Holm-Bonferroni paired tests (`Exp 1A-iso`), 3-policy 20-calibrator audit (`Exp 1B`) + 45-calibrator comparative quantile-tail diagnostics (`exp1b_calibrator_tail_diagnostics.csv`), 20-bank (`400` scenarios, `32,000` targets, archiving integer counts and global pooled ratios) external validity + **split-plot shared-trajectory** random-effects variance decomposition across all `8,000` rows (`Exp 1G`), seed-aligned multi-generation `CEM` sweeps (`Exp 1H`), strategic `Greedy-Anchor-Drain` & fair quota (`Exp 6D`), and nonce-correlated binary-IPC microbenchmark (`16` modes across `25 ms` paced and `0 ms` burst) + 5-independent-session × 5-configuration (`10,000`-node) hybrid tight-deadline audit (`exp6e_per_node_audit.csv`, `exp6e_sessions_raw.csv`, and enriched `exp6e_per_call_events.csv` separating `scheduled_fault_mode`, `proposal_missing`, and `effective_injected_mode`; `Exp 6E`).
  - `run_experiments.py`: Deterministic experimental harness with **19 automated unit verification suites**, cross-CSV assertions (`--verify-and-augment`), `ver1.15` call-event schema enrichment (`--run-v115-schema-enrich`), `ver1.14`/`ver1.15` live OS refresh (`--run-v114-refresh`), and full scratch regeneration.
  - `generate_latex_tables.py`: Generates all **12** empirical LaTeX table files directly from `data/*.csv` at natural `8pt` (`\footnotesize`) using `ROUND_HALF_UP` quantization, separate unambiguous headers and split `Standby Hit (%)` / `Peak Buf. (B)` columns in `Table XVI(b-1)`, zero `\resizebox` scaling, and zero hardcoded data footnotes.
  - `generate_plots.py`: Generates all **6** publication figures (`fig1`–`fig6` in vector `.pdf` and 300-DPI `.png`) directly from `data/*.csv` using identical `ROUND_HALF_UP` formatting (`rfmt`).
- `data/`: All **89** deterministic CSV datasets plus `env_versions.json` and `parameter_provenance_manifest.json`.
- `figures/`: All **6** vector `.pdf` and 300-DPI `.png` figures (synchronized with `ROUND_HALF_UP` table labels).
- `paper/`: `main.tex`, `references.bib` (43 verified entries, 100% cited), 12 auto-generated empirical table `.tex` files, and `main.pdf` (18 pages, `0` Errors, `0` LaTeX/Package/BibTeX warnings, `0` Overfull boxes). *(Internal peer-review reports and response letters are excluded from this archival repository.)*
- `CITATION.cff`, `CONTRIBUTING.md`, `DATA_DICTIONARY.md`, `SHA256SUMS.txt`, `.gitignore`: Archival metadata, data index, and full SHA-256 verification manifest.
- `requirements.txt`, `requirements.lock`, & `host_pip_freeze_snapshot.txt`: Source-and-lockfile reproducibility manifests (14-package minimal closure lockfile; binary wheels are installed via `pip` rather than vendored inside this source/data archive).

---

## Verification Scope, Machine-Dependent Runtimes, & Reproduction

1. **Install dependencies** (Python 3.12+ recommended):
   ```bash
   pip install -r requirements.lock
   ```

2. **Fast 19-suite unit-test, `20×20` 3-policy replay, `8,000`-row split-plot ANOVA recomputation, & `10,000`-row / `4,738`-call hybrid schema check (~40–85 s)**:
   ```bash
   python -B -u code/run_experiments.py --verify-and-augment
   ```

3. **Regenerate all 12 LaTeX tables and 6 publication figures (~8–12 s)**:
   ```bash
   python -B -u code/generate_latex_tables.py
   python -B -u code/generate_plots.py
   ```

4. **Re-run live OS subprocess microbenchmark (`16` modes) and 5-session × 5-configuration (`10,000`-node) paced/burst hybrid OS audit (~5–8 min depending on OS process-spawn speed & machine load)**:
   ```bash
   python -B -u code/run_experiments.py --run-v114-refresh
   ```

5. **Compile the manuscript (`18` pages, `0` Errors, `0` LaTeX/Package/BibTeX warnings, `0` Overfull boxes, `43/43` cited references, `~180`-word abstract)**:
   ```bash
   cd paper
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```

---

## Version SHA-256 Fingerprints (`ver1.15`)

| File | SHA-256 |
|---|---|
| `paper/main.pdf` | `A1D7B632B7830F0277DE6F92CABD7EE0A2256DDD771A97DE44E788301A4E3C8B` |
| `paper/main.tex` | `413023EAC888947F4684E7DA1896D92FDB1EA4861F38D346790CF632F3526F4A` |
| `data/parameter_provenance_manifest.json` | `5F999C2FE5C4ACC5A215F05F2238EA6108AB3A87CF31BFA43C86A4184273B363` |
| `paper/table3_main.tex` | `D7D5B3CC4B3F03E881C9E5CF2DD29E5A6E79ED13C986E6798E68C05912FCFDC3` |
| `paper/table_m2_generality.tex` | `52DB3DD40D4432E7A115E2C77A744431C76500820640F7DF509863B7FD20E037` |
| `paper/table4_paired.tex` | `330C6CC65B314685016AF29ED7BA5457D89136C6BA6D0CD379B0715519C7630B` |
| `paper/table8_multibank.tex` | `67B0C3E538201D391C2B3D8270CB0B7F25C50A52780F34A674BDBB2730109A07` |
| `paper/table9_vardecomp.tex` | `4D85C0AFAC2709A4A24A807C92EF94E2B41D81FC21926231F523198B06805CE8` |
| `paper/table10_cem_sweep.tex` | `EF7D63165FC2F9E352E21BCFC7FA7AF40D9D3FCCF600922819CD68B488A4015A` |
| `paper/table5_ablation.tex` | `7860E3C4CE25902DE966A81626CAD91B1446A0F2E181A426BE2CA85DFF930103` |
| `paper/table_coupled_pilot.tex` | `E8AD20A510BA35C10E8E24BA1BF21E41BF65E985AB74954504F7A4A76306B014` |
| `paper/table_thresh_sens.tex` | `7358D996E74C393DBDD661CD7C235AD2052765593DD9B8B22464511913EEB4F3` |
| `paper/table_shift3d.tex` | `349D88C166CF9AF6A47E431FD1DA66D109AFB64E173B55DCA2D51ECD171BFB18` |
| `paper/table6_robust.tex` | `16619EBCEAE16F5C132AC83054A544AD0F82EEEC8D78D3EBB8606E16E239DC37` |
| `paper/table7_exec_perturb.tex` | `A66577758F98A7C575338AFC42254A974B514A798E6E0F9AADC0533E24C28A2A` |
