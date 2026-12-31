# Analytical Reproducibility Artifacts: LLM-Augmented Multi-Agent IDS Across the Edge–Fog–Cloud Continuum

This repository contains the standalone Python scripts required to reproduce the analytical parametric queueing calculations, prospective statistical power analyses, and corresponding vector figures presented in our manuscript submitted to the *Journal of Network and Computer Applications (JNCA)*.

> **Scope and Epistemic Note:** All scripts in this repository implement **strictly analytical and design-stage calculations** based on explicit parametric assumptions. No empirical IDS datasets, live network traces, or operational system measurements are simulated or claimed.

## Repository Contents

| File | Description | Generated Output |
|---|---|---|
| `fig_queueing_parametric.py` | Analytical two-regime burst-covariance fan-in model ($M = 4$ gateways) and exact steady-state $M/M/24/72$ conditional ($F_{\mathrm{mit}}$) vs. unconditional ($F_{\mathrm{e2e}}$) deadline-failure analysis (including R2 rate capping at $\rho_{\mathrm{cap}} = 0.85$). | `fig_queueing_parametric.pdf` + console numerical summary |
| `fig_power_protocol.py` | Prospective statistical power and sample-size analysis for Hypothesis 1 (Bonferroni $\alpha/3$ simultaneous two-sided CIs) and 5-component conjunctive level-$\alpha$ IUT non-inferiority testing (RQ3 / RQ5). | `fig_power_protocol.pdf` + console numerical summary |
| `requirements.txt` | Minimum Python package versions (`numpy>=2.0.0` required for `numpy.trapezoid`). | — |
| `CITATION.cff` | Machine-readable citation metadata for GitHub and archival tools. | — |
| `LICENSE` | MIT License for open academic reuse. | — |

## Requirements

* **Python:** 3.10 or higher
* **Dependencies:** `numpy>=2.0.0`, `scipy>=1.13.0`, `matplotlib>=3.8.0`