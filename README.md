# Analytical Models for LLM-Augmented Multi-Agent IDS Across the Edge–Fog–Cloud Continuum

<<<<<<< HEAD
This repository provides standalone, deterministic Python scripts implementing analytical parametric queueing models and prospective statistical power calculations for evaluating LLM-augmented multi-agent Intrusion Detection Systems (IDS) across the Edge–Fog–Cloud continuum.

> **Scope Note:** All scripts in this repository implement **strictly analytical and design-stage calculations** under explicit parametric assumptions. No empirical IDS datasets, live network traces, or operational system measurements are simulated or claimed.
=======
This repository provides standalone, deterministic Python scripts implementing analytical parametric queueing models, seeded discrete-event queueing sensitivity simulations, and prospective statistical power calculations for evaluating LLM-augmented multi-agent Intrusion Detection Systems (IDS) across the Edge–Fog–Cloud continuum.

> **Scope Note:** All scripts in this repository implement **strictly analytical calculations and design-stage numerical simulations** under explicit parametric assumptions (with fixed random seeds for exact reproducibility). No empirical IDS datasets, live network traces, or operational system measurements are used or claimed.
>>>>>>> 8de2378 (Update scripts and README)

## Repository Contents

| File | Description | Generated Output |
|---|---|---|
<<<<<<< HEAD
| `fig_queueing_parametric.py` | Analytical two-regime burst-covariance fan-in model ($M = 4$ gateways) and exact steady-state $M/M/24/72$ conditional ($F_{\mathrm{mit}}$) vs. unconditional ($F_{\mathrm{e2e}}$) deadline-failure analysis, including R2 rate capping at $\rho_{\mathrm{cap}} = 0.85$. | `fig_queueing_parametric.pdf` + console numerical summary |
=======
| `fig_queueing_parametric.py` | Analytical two-regime burst-covariance fan-in model ($M = 4$ gateways), exact steady-state $M/M/24/72$ conditional ($F_{\mathrm{mit}}$) vs. unconditional ($F_{\mathrm{e2e}}$) deadline-failure lower bound (including R2 rate capping at $\rho_{\mathrm{cap}} = 0.85$), and fixed-seed $G/G/c/K$ discrete-event sensitivity simulation under heavy-tailed LLM service times and lower Fog concurrency ($N_{\mathrm{slot}} \in \{4, 8\}$). | `fig_queueing_parametric.pdf` + console numerical summary |
>>>>>>> 8de2378 (Update scripts and README)
| `fig_power_protocol.py` | Prospective statistical power and sample-size analysis for Hypothesis 1 (Bonferroni $\alpha/3$ simultaneous two-sided confidence intervals) and 5-component conjunctive level-$\alpha$ IUT non-inferiority testing (RQ3 / RQ5). | `fig_power_protocol.pdf` + console numerical summary |
| `requirements.txt` | Minimum Python package versions (`numpy>=2.0.0` is required for `numpy.trapezoid`). | — |

## Requirements

- **Python:** 3.10 or higher
- **Dependencies:** `numpy>=2.0.0`, `scipy>=1.13.0`, `matplotlib>=3.8.0`

## Quick Start

Clone the repository, install the dependencies, and run both scripts from the repository root:

```bash
<<<<<<< HEAD
git clone [https://github.com/](https://github.com/)<your-username>/agentic-ids-continuum-assurance.git
=======
git clone https://github.com/<your-username>/agentic-ids-continuum-assurance.git
>>>>>>> 8de2378 (Update scripts and README)
cd agentic-ids-continuum-assurance

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python fig_queueing_parametric.py
<<<<<<< HEAD
python fig_power_protocol.py
=======
python fig_power_protocol.py
>>>>>>> 8de2378 (Update scripts and README)
