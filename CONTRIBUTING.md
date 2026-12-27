# Contributing & Reproducibility Policy

This repository serves as the archival code and dataset companion for the manuscript:

> *Runtime Shielding and Boundary Analysis of Untrusted External Planners for Wireless Sensor Network Localization* (`ver1.15`)

## Authors
- **Gang Peng** *(Corresponding author)* — `penggang@dgcu.edu.cn`, [ORCID: 0009-0001-7019-8986](https://orcid.org/0009-0001-7019-8986)
- **Qiang Chen**
- **Zhitao Cui**

*Affiliation:* School of Artificial Intelligence, Dongguan City University, Dongguan 523808, China.

## Reporting Issues
1. Check `README.md`, `DATA_DICTIONARY.md`, and `data/parameter_provenance_manifest.json` first.
2. When opening an issue regarding numerical discrepancies or OS watchdog timing:
   - Include your Python version (`python --version`), OS/CPU details, and `pip freeze` output.
   - Include the output of:
     ```bash
     python -B -u code/run_experiments.py --verify-and-augment
     ```
   - Note that empirical live-OS subprocess watchdog timings (`Exp 6E`) depend on host scheduling load, whereas all simulation datasets and LaTeX tables are deterministic.

## Archival Integrity
Do not alter archived CSV files under `data/` without updating `SHA256SUMS.txt` and bumping the release tag. Upon camera-ready acceptance, tag the final release (e.g., `v1.15`) and link the repository to Zenodo for a persistent archival DOI.
