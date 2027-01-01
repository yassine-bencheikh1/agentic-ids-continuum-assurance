"""
Illustrative Prospective Sample-Size and Power Analysis for Section 6.2:
(a) Hypothesis 1 (Bonferroni alpha/3 simultaneous 2-sided CIs)
(b) Rare-event conjunctive IUT non-inferiority (RQ3 / RQ5)

STRICTLY ANALYTICAL / PROSPECTIVE POWER CALCULATION:
Illustrates design-stage sample-size requirements under explicit parametric assumptions;
no empirical system results are simulated or claimed.

Required Python packages:
  - numpy >= 2.0 (tested with 2.4.4)
  - scipy >= 1.13 (tested with 1.17.1)
  - matplotlib >= 3.8 (tested with 3.10.8)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import norm

# Publication styling (native width 6.5 in keeps printed labels >= 8 pt at ~5.42 in
# elsarticle preprint width, and ~9.5-10.2 pt at 3p/5p full width).
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_DARK = "#333333"


def power_h1_per_contrast(N_inc: np.ndarray, p0: float, delta_true: float,
                          delta_H: float, rho_pair: float, deff: float,
                          alpha_fwer: float = 0.05) -> np.ndarray:
    """
    Prospective per-contrast power for L_{H,adj}^{(c)} > delta_H using a
    two-sided (1 - alpha/3) interval (one-sided per-contrast level alpha/6).
    """
    p1 = p0 + delta_true
    z_crit = norm.ppf(1.0 - alpha_fwer / 6.0)
    var_pair = (
        p0 * (1.0 - p0)
        + p1 * (1.0 - p1)
        - 2.0 * rho_pair * np.sqrt(p0 * (1.0 - p0) * p1 * (1.0 - p1))
    )
    se = np.sqrt(deff * var_pair / N_inc)
    return norm.cdf((delta_true - delta_H) / se - z_crit)


def n_required_iut(eps_s: np.ndarray, r0: float, delta_true: float,
                   rho_pair: float, deff: float, target_conj_power: float,
                   k_comp: int = 5, alpha: float = 0.05) -> np.ndarray:
    """
    Prospective sample size N for K-component conjunctive level-alpha IUT
    non-inferiority (H0,j: Delta S_j <= -eps_s vs H1,j: Delta S_j > -eps_s).
    """
    z_alpha = norm.ppf(1.0 - alpha)
    comp_power = target_conj_power ** (1.0 / k_comp)
    z_beta = norm.ppf(comp_power)

    r1 = r0 - delta_true
    var_pair = (
        r0 * (1.0 - r0)
        + r1 * (1.0 - r1)
        - 2.0 * rho_pair * np.sqrt(r0 * (1.0 - r0) * r1 * (1.0 - r1))
    )
    margin_eff = eps_s + delta_true
    return deff * var_pair * ((z_alpha + z_beta) / margin_eff) ** 2


def main():
    p0_h1 = 0.03
    delta_H = 0.05
    rho_pair_h1 = 0.30
    alpha_fwer = 0.05

    N_grid = np.linspace(60, 800, 250)
    pw_d12_iid = power_h1_per_contrast(N_grid, p0_h1, 0.12, delta_H, rho_pair_h1, deff=1.0, alpha_fwer=alpha_fwer)
    pw_d12_cl = power_h1_per_contrast(N_grid, p0_h1, 0.12, delta_H, rho_pair_h1, deff=1.5, alpha_fwer=alpha_fwer)
    pw_d10_cl = power_h1_per_contrast(N_grid, p0_h1, 0.10, delta_H, rho_pair_h1, deff=1.5, alpha_fwer=alpha_fwer)
    pw_d15_cl = power_h1_per_contrast(N_grid, p0_h1, 0.15, delta_H, rho_pair_h1, deff=1.5, alpha_fwer=alpha_fwer)

    def find_n_h1(delta_true, deff, target=0.80):
        n_dense = np.arange(20, 5000)
        pw = power_h1_per_contrast(n_dense, p0_h1, delta_true, delta_H, rho_pair_h1, deff, alpha_fwer)
        return int(n_dense[np.argmax(pw >= target)])

    n80_d12_iid = find_n_h1(0.12, 1.0, 0.80)
    n80_d12_cl = find_n_h1(0.12, 1.5, 0.80)
    n80_d10_cl = find_n_h1(0.10, 1.5, 0.80)
    n80_d15_cl = find_n_h1(0.15, 1.5, 0.80)

    r0_iut = 0.02
    rho_pair_iut = 0.40
    deff_iut = 1.50
    k_comp = 5

    eps_grid = np.linspace(0.008, 0.040, 321)
    n80_zero_drift = n_required_iut(eps_grid, r0_iut, 0.0, rho_pair_iut, deff_iut, 0.80, k_comp=k_comp)
    n90_zero_drift = n_required_iut(eps_grid, r0_iut, 0.0, rho_pair_iut, deff_iut, 0.90, k_comp=k_comp)
    eps_grid_deg = np.linspace(0.011, 0.040, 291)
    n80_slight_deg = n_required_iut(eps_grid_deg, r0_iut, -0.004, rho_pair_iut, deff_iut, 0.80, k_comp=k_comp)

    idx_e01 = int(np.argmin(np.abs(eps_grid - 0.010)))
    idx_e02 = int(np.argmin(np.abs(eps_grid - 0.020)))
    idx_ed015 = int(np.argmin(np.abs(eps_grid_deg - 0.015)))
    print("=== SCRIPT 2: ILLUSTRATIVE PROSPECTIVE POWER SUMMARY ===")
    print(f"Hypothesis 1 (p0={p0_h1:.3f}, delta_H={delta_H:.3f}, rho_pair={rho_pair_h1:.3f}, z_crit={norm.ppf(1-alpha_fwer/6):.4f}):")
    print(f"  N for 80% power (Delta p=0.12, DEFF=1.0): {n80_d12_iid}")
    print(f"  N for 80% power (Delta p=0.12, DEFF=1.5): {n80_d12_cl}")
    print(f"  N for 80% power (Delta p=0.10, DEFF=1.5): {n80_d10_cl}")
    print(f"  N for 80% power (Delta p=0.15, DEFF=1.5): {n80_d15_cl}")
    print(f"Conjunctive 5-Component IUT (r0={r0_iut:.3f}, rho_pair={rho_pair_iut:.3f}, DEFF={deff_iut:.3f}, alpha=0.050):")
    print(f"  Per-component power target for 80% conjunctive = {0.80**(1/5):.4f}")
    print(f"  At eps_s = 0.010 (Delta S=0.000): N_80% = {int(np.ceil(n80_zero_drift[idx_e01]))}, N_90% = {int(np.ceil(n90_zero_drift[idx_e01]))}")
    print(f"  At eps_s = 0.020 (Delta S=0.000): N_80% = {int(np.ceil(n80_zero_drift[idx_e02]))}, N_90% = {int(np.ceil(n90_zero_drift[idx_e02]))}")
    print(f"  At eps_s = 0.015 (Delta S=-0.004): N_80% = {int(np.ceil(n80_slight_deg[idx_ed015]))}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.25), dpi=300)

    # Panel (a)
    ax1.plot(N_grid, pw_d15_cl, color=C_GREEN, lw=1.9,
             label=r"$\Delta p{=}0.15$, DEFF$=1.5$")
    ax1.plot(N_grid, pw_d12_iid, color=C_BLUE, lw=1.8, ls="--",
             label=r"$\Delta p{=}0.12$, i.i.d.")
    ax1.plot(N_grid, pw_d12_cl, color=C_AMBER, lw=2.0,
             label=r"$\Delta p{=}0.12$, DEFF$=1.5$")
    ax1.plot(N_grid, pw_d10_cl, color=C_VERMILION, lw=1.9, ls="-.",
             label=r"$\Delta p{=}0.10$, DEFF$=1.5$")
    ax1.axhline(0.80, color=C_DARK, lw=1.0, ls=":")
    ax1.axhline(0.90, color=C_DARK, lw=0.9, ls="--", alpha=0.55)
    ax1.text(72, 0.818, "80%", fontsize=8.2, color=C_DARK)
    ax1.text(72, 0.918, "90%", fontsize=8.2, color=C_DARK)
    ax1.set_title(r"(a) H1 Power ($\alpha/3$, $\delta_H{=}0.05$)", pad=6)
    ax1.set_xlabel(r"Incident Sample Size $N_{\mathrm{inc}}$")
    ax1.set_ylabel("Per-Contrast Power")
    ax1.set_xlim(60, 800)
    ax1.set_ylim(0.0, 1.04)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, handlelength=1.8, borderpad=0.35)

    # Panel (b)
    ax2.plot(eps_grid, n80_zero_drift, color=C_BLUE, lw=2.0,
             label=r"80%, $\Delta S_j{=}0$")
    ax2.plot(eps_grid, n90_zero_drift, color=C_AMBER, lw=1.9, ls="--",
             label=r"90%, $\Delta S_j{=}0$")
    ax2.plot(eps_grid_deg, n80_slight_deg, color=C_VERMILION, lw=1.9, ls="-.",
             label=r"80%, $\Delta S_j{=}{-}0.004$")
    ax2.set_yscale("log")
    ax2.set_title(r"(b) 5-Comp. IUT ($r_0{=}0.02$)", pad=6)
    ax2.set_xlabel(r"Non-Inferiority Margin $\epsilon_s$")
    ax2.set_ylabel(r"Trials / Component $N$ (log)")
    ax2.set_xlim(0.008, 0.040)
    ax2.set_ylim(100, 18000)
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, handlelength=1.8, borderpad=0.35)

    fig.suptitle(
        "Illustrative Prospective Power Analysis (Section 6.2 Protocol; Not Empirical Data)",
        fontsize=9.2, style="italic", color=C_DARK, y=0.985,
    )
    fig.subplots_adjust(left=0.105, right=0.975, top=0.835, bottom=0.165, wspace=0.31)
    plt.savefig("fig_power_protocol.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    main()
