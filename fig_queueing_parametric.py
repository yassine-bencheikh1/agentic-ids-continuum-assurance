"""
Illustrative Parametric Analysis of Positive Burst Covariance, Edge-to-Fog Fan-In,
and Conditional L_mit vs. Unconditional F_e2e Divergence (Eqs. 1-6).

STRICTLY ANALYTICAL / NUMERICAL ILLUSTRATION OF THE PAPER'S MODELS:
No empirical IDS dataset or operational system measurement is simulated or claimed.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.special import gammaln
from scipy.stats import gamma as gamma_dist, expon as expon_dist

# Publication styling
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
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


def erlang_mmck_metrics(lam_arr: float, mu_slot: float, c_slots: int, buf_wait: int):
    """Exact steady-state M/M/c/K queue metrics (K = c_slots + buf_wait)."""
    K = c_slots + buf_wait
    a = lam_arr / mu_slot
    rho = lam_arr / (c_slots * mu_slot)

    log_terms = np.zeros(K + 1)
    for n in range(1, K + 1):
        if n <= c_slots:
            log_terms[n] = n * np.log(a) - gammaln(n + 1)
        else:
            log_terms[n] = (
                n * np.log(a)
                - gammaln(c_slots + 1)
                - (n - c_slots) * np.log(c_slots)
            )
    max_lt = np.max(log_terms)
    probs = np.exp(log_terms - max_lt)
    probs /= np.sum(probs)

    p_drop = probs[K]
    lam_eff = lam_arr * (1.0 - p_drop)
    n_idx = np.arange(K + 1)
    L_sys = float(np.sum(n_idx * probs))
    L_q = float(np.sum(np.maximum(n_idx - c_slots, 0) * probs))
    W_q = L_q / lam_eff if lam_eff > 0 else 0.0
    W_sys = L_sys / lam_eff if lam_eff > 0 else 0.0
    return {
        "rho_off": rho,
        "p_drop": p_drop,
        "W_q": W_q,
        "W_sys": W_sys,
        "L_q": L_q,
        "probs": probs,
    }


def exact_tail_over_deadline(adm_probs: np.ndarray, c_slots: int, mu_slot: float,
                             budget_queue_svc: float) -> float:
    """
    Exact analytical P(W_q + S > budget) for an admitted arrival in M/M/c/K:
    - If state n < c_slots: W_q = 0, total = Exp(mu_slot).
    - If state n >= c_slots: W_q ~ Erlang(k = n - c_slots + 1, rate = c_slots * mu_slot),
      independent of S ~ Exp(mu_slot), computed via numerical convolution on fine grid.
    """
    if budget_queue_svc <= 0.0:
        return 1.0
    p_no_wait = float(np.sum(adm_probs[:c_slots]))
    p_tail = p_no_wait * float(expon_dist.sf(budget_queue_svc, scale=1.0 / mu_slot))

    # Fine quadrature grid over s in [0, budget] for S ~ Exp(mu_slot)
    # P(W_q + S > B) = P(S > B) + int_0^B f_S(s) * P(W_q > B - s) ds
    p_s_gt_b = float(expon_dist.sf(budget_queue_svc, scale=1.0 / mu_slot))
    grid_s = np.linspace(0.0, budget_queue_svc, 300)
    f_s = expon_dist.pdf(grid_s, scale=1.0 / mu_slot)

    for n in range(c_slots, len(adm_probs)):
        pn = float(adm_probs[n])
        if pn < 1e-12:
            continue
        k = n - c_slots + 1
        wq_sf = gamma_dist.sf(budget_queue_svc - grid_s, a=k, scale=1.0 / (c_slots * mu_slot))
        p_cond = p_s_gt_b + float(np.trapezoid(f_s * wq_sf, grid_s))
        p_tail += pn * p_cond
    return p_tail


def main():
    # -------------------------------------------------------------------------
    # Panel (a): Two-regime positive burst covariance & M=4 Edge-to-Fog fan-in
    # -------------------------------------------------------------------------
    M_gateways = 4
    pi_burst = 0.15
    lam_calm = 80.0
    p_calm = 0.02
    p_burst = 0.25

    N_slot = 24
    mu_slot_eff = 2.5
    fog_cap = N_slot * mu_slot_eff  # 60.0 events/s

    burst_ratios = np.linspace(1.0, 5.0, 201)
    lam_burst_vals = burst_ratios * lam_calm

    E_lam = (1.0 - pi_burst) * lam_calm + pi_burst * lam_burst_vals
    E_p = (1.0 - pi_burst) * p_calm + pi_burst * p_burst  # 0.0545

    fog_naive = M_gateways * (E_lam * E_p)
    fog_exact = M_gateways * (
        (1.0 - pi_burst) * lam_calm * p_calm + pi_burst * lam_burst_vals * p_burst
    )
    cov_per_gw = (fog_exact - fog_naive) / M_gateways

    idx_ref = np.argmin(np.abs(burst_ratios - 4.5))
    r_ref = burst_ratios[idx_ref]
    lam1_ref = lam_burst_vals[idx_ref]
    naive_ref = fog_naive[idx_ref]
    exact_ref = fog_exact[idx_ref]
    cov_ref = cov_per_gw[idx_ref]

    # -------------------------------------------------------------------------
    # Panel (b): Exact M/M/c/K conditional F_mit vs. unconditional F_e2e
    # -------------------------------------------------------------------------
    buf_wait = 48  # finite waiting queue slots (K = 72)
    L_fast = 0.005
    L_act = 0.150
    d_mit = 1.25   # conditional post-detection mitigation deadline (s)
    d_e2e = 1.25   # unconditional end-to-end deadline (s)
    p_miss_fast = 0.04

    budget_mit = d_mit - L_fast - L_act
    budget_e2e = d_e2e - L_fast - L_act

    rho_grid = np.linspace(0.30, 1.35, 106)
    lam_fog_grid = rho_grid * fog_cap

    cond_L_mit_mean = np.zeros_like(rho_grid)
    cond_F_mit = np.zeros_like(rho_grid)
    uncond_F_e2e = np.zeros_like(rho_grid)

    lam_cap = 0.85 * fog_cap
    cond_L_mit_cap = np.zeros_like(rho_grid)
    uncond_F_e2e_cap = np.zeros_like(rho_grid)

    for idx, lam_f in enumerate(lam_fog_grid):
        res = erlang_mmck_metrics(lam_f, mu_slot_eff, N_slot, buf_wait)
        probs = res["probs"]
        adm_probs = probs[:-1] / (1.0 - res["p_drop"])

        cond_L_mit_mean[idx] = L_fast + res["W_sys"] + L_act
        p_over_cond = exact_tail_over_deadline(adm_probs, N_slot, mu_slot_eff, budget_mit)
        cond_F_mit[idx] = p_over_cond

        p_over_e2e = exact_tail_over_deadline(adm_probs, N_slot, mu_slot_eff, budget_e2e)
        p_fail_detect = res["p_drop"] + (1.0 - res["p_drop"]) * p_miss_fast
        uncond_F_e2e[idx] = p_fail_detect + (1.0 - p_fail_detect) * p_over_e2e

        # Rate-capped R2 regime (lambda_cap = 0.85 * fog_cap)
        lam_adm_cap = min(lam_f, lam_cap)
        shed_frac = max(0.0, 1.0 - lam_cap / lam_f)
        res_cap = erlang_mmck_metrics(lam_adm_cap, mu_slot_eff, N_slot, buf_wait)
        adm_probs_c = res_cap["probs"][:-1] / (1.0 - res_cap["p_drop"])
        cond_L_mit_cap[idx] = L_fast + res_cap["W_sys"] + L_act
        p_over_c = exact_tail_over_deadline(adm_probs_c, N_slot, mu_slot_eff, budget_e2e)
        p_fail_cap = shed_frac + (1.0 - shed_frac) * (
            res_cap["p_drop"] + (1.0 - res_cap["p_drop"]) * p_miss_fast
        )
        uncond_F_e2e_cap[idx] = p_fail_cap + (1.0 - p_fail_cap) * p_over_c

    idx_rho085 = np.argmin(np.abs(rho_grid - 0.85))
    idx_rho115 = np.argmin(np.abs(rho_grid - 1.15))
    print("=== SCRIPT 1: ILLUSTRATIVE PARAMETRIC QUEUEING SUMMARY ===")
    print(f"E[p_esc] = {E_p:.4f}")
    print(f"At burst ratio r = {r_ref:.2f} (lambda_1 = {lam1_ref:.1f} ev/s):")
    print(f"  E[lambda] per GW = {E_lam[idx_ref]:.2f} ev/s")
    print(f"  Cov(lambda, p_esc) per GW = {cov_ref:.3f} ev/s")
    print(f"  Fog naive load (M=4) = {naive_ref:.2f} ev/s (rho_naive = {naive_ref/fog_cap:.3f})")
    print(f"  Fog exact load (M=4) = {exact_ref:.2f} ev/s (rho_exact = {exact_ref/fog_cap:.3f})")
    print(f"  Underestimation factor = {exact_ref/naive_ref:.3f}x")
    print(f"At rho_off = {rho_grid[idx_rho085]:.2f}:")
    print(f"  Uncapped cond mean L_mit = {cond_L_mit_mean[idx_rho085]:.3f} s, cond F_mit = {cond_F_mit[idx_rho085]:.3f}, uncond F_e2e = {uncond_F_e2e[idx_rho085]:.3f}")
    print(f"At rho_off = {rho_grid[idx_rho115]:.2f} (overload):")
    print(f"  Uncapped cond mean L_mit = {cond_L_mit_mean[idx_rho115]:.3f} s, cond F_mit = {cond_F_mit[idx_rho115]:.3f}, uncond F_e2e = {uncond_F_e2e[idx_rho115]:.3f}")
    print(f"  R2 capped (0.85) cond mean L_mit = {cond_L_mit_cap[idx_rho115]:.3f} s, uncond F_e2e = {uncond_F_e2e_cap[idx_rho115]:.3f}")

    # -------------------------------------------------------------------------
    # Plot two-panel vector PDF figure
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.15), dpi=300)

    # Panel (a)
    ax1.plot(burst_ratios, fog_exact, color=C_VERMILION, lw=2.0,
             label=r"Exact fan-in $\bar{\lambda}_{\mathrm{Fog}} = M\mathbb{E}[\lambda p_{\mathrm{esc}}]$")
    ax1.plot(burst_ratios, fog_naive, color=C_BLUE, lw=1.8, ls="--",
             label=r"Naive product $M\mathbb{E}[\lambda]\mathbb{E}[p_{\mathrm{esc}}]$")
    ax1.axhline(fog_cap, color=C_DARK, lw=1.2, ls=":",
                label=rf"Fog capacity $N_{{\mathrm{{slot}}}}\mu_{{\mathrm{{slot,eff}}}} = {fog_cap:.0f}\,\mathrm{{s}}^{{-1}}$")
    ax1.fill_between(burst_ratios, fog_naive, fog_exact, color=C_AMBER, alpha=0.18,
                     label=r"Omitted covariance $M\mathrm{Cov}(\lambda,p_{\mathrm{esc}})$")
    ax1.scatter([r_ref], [exact_ref], color=C_VERMILION, s=26, zorder=5)
    ax1.scatter([r_ref], [naive_ref], color=C_BLUE, s=26, zorder=5)
    ax1.annotate(
        rf"$\rho={exact_ref/fog_cap:.2f}$ (vs. naive ${naive_ref/fog_cap:.2f}$)",
        xy=(r_ref, exact_ref), xytext=(2.85, 38.0),
        fontsize=7.1, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8),
    )
    ax1.set_title(r"(a) Burst Covariance & Fan-In ($M=4$ Gateways)")
    ax1.set_xlabel(r"Burst-to-Calm Intensity Ratio ($\lambda_1 / \lambda_0$)")
    ax1.set_ylabel(r"Fog Cognitive Arrival Rate ($\mathrm{events\,s^{-1}}$)")
    ax1.set_xlim(1.0, 5.0)
    ax1.set_ylim(0, 78)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel (b)
    ax2.plot(rho_grid, cond_F_mit, color=C_BLUE, lw=1.8, ls="--",
             label=r"Conditional $\Pr(F_{\mathrm{mit}}=1 \mid \mathcal{E}_{\mathrm{mit}})$ (uncapped)")
    ax2.plot(rho_grid, uncond_F_e2e, color=C_VERMILION, lw=2.0,
             label=r"Unconditional $\Pr(F_{\mathrm{e2e}}=1 \mid \mathcal{E}_{\mathrm{act}}^*)$ (uncapped)")
    ax2.plot(rho_grid, uncond_F_e2e_cap, color=C_GREEN, lw=1.8, ls="-.",
             label=r"Unconditional $F_{\mathrm{e2e}}$ with R2 cap ($\rho_{\mathrm{cap}}=0.85$)")
    ax2.axvline(1.0, color=C_DARK, lw=1.1, ls=":")
    ax2.text(1.015, 0.08, r"$\rho_{\mathrm{off}}=1$", fontsize=7.2, color=C_DARK)
    ax2.set_title(r"(b) Conditional $F_{\mathrm{mit}}$ vs. Unconditional $F_{\mathrm{e2e}}$ (Eq. 6)")
    ax2.set_xlabel(r"Offered Fog Utilization $\rho_{\mathrm{off}} = \bar{\lambda}_{\mathrm{Fog}}/(N_{\mathrm{slot}}\mu_{\mathrm{slot,eff}})$")
    ax2.set_ylabel("Deadline Failure Probability")
    ax2.set_xlim(0.30, 1.35)
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.suptitle(
        "Illustrative Parametric Model (Analytical Eqs. 1–6; Not Empirical System Data)",
        fontsize=8.2, style="italic", color=C_DARK, y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig("fig_queueing_parametric.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
