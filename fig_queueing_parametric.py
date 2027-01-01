"""
Illustrative Parametric Analysis & Discrete-Event Simulation (DES) Sensitivity:
Positive Burst Covariance, Edge-to-Fog Fan-In, Conditional F_mit vs.
Unconditional F_e2e Divergence, Heavy-Tail Service, and Lower Concurrency
(Eqs. 1-6).

STRICTLY ANALYTICAL / NUMERICAL ILLUSTRATION OF THE PAPER'S MODELS:
No empirical IDS dataset or operational system measurement is simulated or claimed.

Required Python packages:
  - numpy >= 2.0 (tested with 2.4.4)
  - scipy >= 1.13 (tested with 1.17.1)
  - matplotlib >= 3.8 (tested with 3.10.8)
"""

from collections import deque
import heapq
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.special import gammaln
from scipy.stats import gamma as gamma_dist, expon as expon_dist

# Publication styling (sized so native width 6.5 in keeps final printed text >= 8 pt
# even when scaled to elsarticle preprint width ~5.42 in, and ~9.5-10.5 pt at 3p/5p).
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.0,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.0,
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
C_PURPLE = "#CC79A7"
C_DARK = "#333333"

MASTER_SEED = 42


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

    p_drop = float(probs[K])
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
      independent of S ~ Exp(mu_slot), computed via trapezoidal convolution.
    """
    if budget_queue_svc <= 0.0:
        return 1.0
    p_no_wait = float(np.sum(adm_probs[:c_slots]))
    p_tail = p_no_wait * float(expon_dist.sf(budget_queue_svc, scale=1.0 / mu_slot))

    p_s_gt_b = float(expon_dist.sf(budget_queue_svc, scale=1.0 / mu_slot))
    grid_s = np.linspace(0.0, budget_queue_svc, 300)
    f_s = expon_dist.pdf(grid_s, scale=1.0 / mu_slot)

    for n in range(c_slots, len(adm_probs)):
        pn = float(adm_probs[n])
        if pn < 1e-12:
            continue
        k = n - c_slots + 1
        wq_sf = gamma_dist.sf(
            budget_queue_svc - grid_s, a=k, scale=1.0 / (c_slots * mu_slot)
        )
        p_cond = p_s_gt_b + float(np.trapezoid(f_s * wq_sf, grid_s))
        p_tail += pn * p_cond
    return p_tail


def make_exp_sampler(mean_s: float):
    return lambda n, r: r.exponential(mean_s, size=n)


def make_lognorm_sampler(mean_s: float, cv: float):
    sigma = float(np.sqrt(np.log(1.0 + cv ** 2)))
    mu = float(np.log(mean_s) - 0.5 * sigma ** 2)
    return lambda n, r: r.lognormal(mu, sigma, size=n)


def make_h2_sampler(mean_s: float, cv: float):
    """Balanced-means 2-phase hyperexponential sampler with exact mean and CV."""
    p1 = 0.5 * (1.0 + np.sqrt((cv ** 2 - 1.0) / (cv ** 2 + 1.0)))
    p2 = 1.0 - p1
    mu1 = 2.0 * p1 / mean_s
    mu2 = 2.0 * p2 / mean_s

    def samp(n: int, r: np.random.Generator) -> np.ndarray:
        u = r.random(n)
        s = np.empty(n, dtype=float)
        m1 = u < p1
        s[m1] = r.exponential(1.0 / mu1, size=int(np.sum(m1)))
        s[~m1] = r.exponential(1.0 / mu2, size=int(np.sum(~m1)))
        return s

    return samp


def simulate_mgck(lam: float, c_slots: int, buf_wait: int, svc_sampler,
                  budget_d: float, n_meas: int, n_warm: int,
                  rng: np.random.Generator, p_miss: float = 0.04) -> dict:
    """
    Exact FCFS M/G/c/K discrete-event simulation with pre-detection drop-tail
    blocking at K = c_slots + buf_wait.
    Unconditional survival obeys:
        1 - F_e2e = (1 - p_drop) * (1 - p_miss) * (1 - F_mit)
    """
    K = c_slots + buf_wait
    total = n_warm + n_meas
    inter = rng.exponential(1.0 / lam, size=total)
    svcs = svc_sampler(total, rng)

    dep_heap = []
    wait_q = deque()
    t = 0.0
    n_drop = 0
    n_adm = 0
    n_over = 0
    sum_soj = 0.0

    for idx in range(total):
        t += inter[idx]
        while dep_heap and dep_heap[0] <= t:
            dep_t = heapq.heappop(dep_heap)
            if wait_q:
                arr_w, svc_w, meas_w = wait_q.popleft()
                new_dep = dep_t + svc_w
                heapq.heappush(dep_heap, new_dep)
                if meas_w:
                    soj = new_dep - arr_w
                    sum_soj += soj
                    if soj > budget_d:
                        n_over += 1

        is_meas = idx >= n_warm
        if len(dep_heap) + len(wait_q) >= K:
            if is_meas:
                n_drop += 1
        else:
            if is_meas:
                n_adm += 1
            if len(dep_heap) < c_slots:
                svc_now = float(svcs[idx])
                heapq.heappush(dep_heap, t + svc_now)
                if is_meas:
                    sum_soj += svc_now
                    if svc_now > budget_d:
                        n_over += 1
            else:
                wait_q.append((t, float(svcs[idx]), is_meas))

    while wait_q and dep_heap:
        dep_t = heapq.heappop(dep_heap)
        arr_w, svc_w, meas_w = wait_q.popleft()
        new_dep = dep_t + svc_w
        heapq.heappush(dep_heap, new_dep)
        if meas_w:
            soj = new_dep - arr_w
            sum_soj += soj
            if soj > budget_d:
                n_over += 1

    p_drop = n_drop / n_meas
    f_mit = n_over / n_adm if n_adm > 0 else 1.0
    mean_soj = sum_soj / n_adm if n_adm > 0 else float("inf")
    p_fail_det = p_drop + (1.0 - p_drop) * p_miss
    f_e2e = p_fail_det + (1.0 - p_fail_det) * f_mit
    return {
        "p_drop": p_drop,
        "f_mit": f_mit,
        "f_e2e": f_e2e,
        "gap": f_e2e - f_mit,
        "mean_soj": mean_soj,
    }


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
    mean_s_base = 1.0 / mu_slot_eff  # 0.40 s
    fog_cap = N_slot * mu_slot_eff   # 60.0 events/s

    burst_ratios = np.linspace(1.0, 5.0, 201)
    lam_burst_vals = burst_ratios * lam_calm

    E_lam = (1.0 - pi_burst) * lam_calm + pi_burst * lam_burst_vals
    E_p = (1.0 - pi_burst) * p_calm + pi_burst * p_burst  # 0.0545

    fog_naive = M_gateways * (E_lam * E_p)
    fog_exact = M_gateways * (
        (1.0 - pi_burst) * lam_calm * p_calm + pi_burst * lam_burst_vals * p_burst
    )
    cov_per_gw = (fog_exact - fog_naive) / M_gateways

    idx_ref = int(np.argmin(np.abs(burst_ratios - 4.5)))
    r_ref = burst_ratios[idx_ref]
    lam1_ref = lam_burst_vals[idx_ref]
    naive_ref = fog_naive[idx_ref]
    exact_ref = fog_exact[idx_ref]
    cov_ref = cov_per_gw[idx_ref]

    # -------------------------------------------------------------------------
    # Panel (b): Analytical M/M/24/72 optimistic lower bound (Eq. 6)
    # -------------------------------------------------------------------------
    buf_wait = 48  # finite waiting queue slots (K = 72)
    L_fast = 0.005
    L_act = 0.150
    d_mit = 1.25
    d_e2e = 1.25
    p_miss_fast = 0.04

    budget_mit = d_mit - L_fast - L_act  # 1.095 s
    budget_e2e = d_e2e - L_fast - L_act  # 1.095 s
    rel_budget = budget_mit / mean_s_base  # 2.7375

    rho_grid = np.linspace(0.30, 1.35, 106)
    lam_fog_grid = rho_grid * fog_cap

    cond_L_mit_mean = np.zeros_like(rho_grid)
    cond_F_mit = np.zeros_like(rho_grid)
    uncond_F_e2e = np.zeros_like(rho_grid)
    p_drop_uncap = np.zeros_like(rho_grid)

    lam_cap = 0.85 * fog_cap
    cond_L_mit_cap = np.zeros_like(rho_grid)
    cond_F_mit_cap = np.zeros_like(rho_grid)
    uncond_F_e2e_cap = np.zeros_like(rho_grid)
    p_shed_cap = np.zeros_like(rho_grid)
    p_drop_cap = np.zeros_like(rho_grid)

    for idx, lam_f in enumerate(lam_fog_grid):
        res = erlang_mmck_metrics(lam_f, mu_slot_eff, N_slot, buf_wait)
        adm_probs = res["probs"][:-1] / (1.0 - res["p_drop"])

        p_drop_uncap[idx] = res["p_drop"]
        cond_L_mit_mean[idx] = L_fast + res["W_sys"] + L_act
        p_over_cond = exact_tail_over_deadline(adm_probs, N_slot, mu_slot_eff, budget_mit)
        cond_F_mit[idx] = p_over_cond

        p_over_e2e = exact_tail_over_deadline(adm_probs, N_slot, mu_slot_eff, budget_e2e)
        p_fail_detect = res["p_drop"] + (1.0 - res["p_drop"]) * p_miss_fast
        uncond_F_e2e[idx] = p_fail_detect + (1.0 - p_fail_detect) * p_over_e2e

        # Rate-capped R2 regime (lambda_cap = 0.85 * fog_cap)
        lam_adm_cap = min(lam_f, lam_cap)
        shed_frac = max(0.0, 1.0 - lam_cap / lam_f)
        p_shed_cap[idx] = shed_frac
        res_cap = erlang_mmck_metrics(lam_adm_cap, mu_slot_eff, N_slot, buf_wait)
        adm_probs_c = res_cap["probs"][:-1] / (1.0 - res_cap["p_drop"])
        p_drop_cap[idx] = res_cap["p_drop"]
        cond_L_mit_cap[idx] = L_fast + res_cap["W_sys"] + L_act
        p_over_c = exact_tail_over_deadline(adm_probs_c, N_slot, mu_slot_eff, budget_e2e)
        cond_F_mit_cap[idx] = p_over_c
        p_fail_cap = shed_frac + (1.0 - shed_frac) * (
            res_cap["p_drop"] + (1.0 - res_cap["p_drop"]) * p_miss_fast
        )
        uncond_F_e2e_cap[idx] = p_fail_cap + (1.0 - p_fail_cap) * p_over_c

    gap_analytical = uncond_F_e2e - cond_F_mit

    # -------------------------------------------------------------------------
    # Panel (c): DES Heavy-Tail & Lower-Concurrency Sensitivity (M/G/c/K)
    # -------------------------------------------------------------------------
    # Deterministic per-(scenario, rho) seeding from MASTER_SEED = 42
    n_warm = 15_000
    n_meas = 60_000
    rho_des = np.array([0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.00, 1.08, 1.15, 1.22, 1.30])

    # Scaled budget B_d / E[S] = 2.7375 isolates CV and N_slot from raw mean latency.
    # For E[S] = 4.0 s: B_d = 10.950 s (d = 11.105 s).
    mean_s_llm = 4.0
    budget_llm_scaled = rel_budget * mean_s_llm  # 10.950 s

    des_scenarios = [
        {
            "key": "exp_24",
            "label": r"DES verify: $M/M/24/72$ ($\mathrm{Exp}$, $\mathbb{E}[S]{=}0.4\,$s)",
            "c": 24, "buf": 48, "mean_s": 0.4, "cv": 1.0,
            "sampler": make_exp_sampler(0.4), "budget": budget_mit,
            "plot": False,
        },
        {
            "key": "ln_24",
            "label": r"DES $M/G/24/72$ ($\mathrm{LN}, C_v{=}2, \mathbb{E}[S]{=}0.4\,$s)",
            "c": 24, "buf": 48, "mean_s": 0.4, "cv": 2.0,
            "sampler": make_lognorm_sampler(0.4, 2.0), "budget": budget_mit,
            "plot": True, "color": C_AMBER, "ls": "-", "marker": "s",
        },
        {
            "key": "ln_8",
            "label": r"DES $M/G/8/24$ ($\mathrm{LN}, C_v{=}2, \mathbb{E}[S]{=}4.0\,$s)",
            "c": 8, "buf": 16, "mean_s": 4.0, "cv": 2.0,
            "sampler": make_lognorm_sampler(4.0, 2.0), "budget": budget_llm_scaled,
            "plot": True, "color": C_GREEN, "ls": "-", "marker": "^",
        },
        {
            "key": "ln_4",
            "label": r"DES $M/G/4/12$ ($\mathrm{LN}, C_v{=}2, \mathbb{E}[S]{=}4.0\,$s)",
            "c": 4, "buf": 8, "mean_s": 4.0, "cv": 2.0,
            "sampler": make_lognorm_sampler(4.0, 2.0), "budget": budget_llm_scaled,
            "plot": True, "color": C_VERMILION, "ls": "-", "marker": "o",
        },
        {
            "key": "h2_4",
            "label": r"DES $M/G/4/12$ ($H_2, C_v{=}2, \mathbb{E}[S]{=}4.0\,$s)",
            "c": 4, "buf": 8, "mean_s": 4.0, "cv": 2.0,
            "sampler": make_h2_sampler(4.0, 2.0), "budget": budget_llm_scaled,
            "plot": False,
        },
    ]

    des_results = {}
    for s_idx, sc in enumerate(des_scenarios):
        out = {k: np.zeros(len(rho_des)) for k in ("p_drop", "f_mit", "f_e2e", "gap", "mean_soj")}
        for r_idx, rho_val in enumerate(rho_des):
            ss = np.random.SeedSequence([MASTER_SEED, s_idx, r_idx])
            rng = np.random.default_rng(ss)
            lam = rho_val * sc["c"] / sc["mean_s"]
            res = simulate_mgck(
                lam, sc["c"], sc["buf"], sc["sampler"], sc["budget"],
                n_meas, n_warm, rng, p_miss=p_miss_fast,
            )
            for k in out:
                out[k][r_idx] = res[k]
        des_results[sc["key"]] = out

    # Unscaled deadline reality check (d = 1.25 s, B_d = 1.095 s) with E[S] = 4.0 s
    unscaled_check = {}
    for u_idx, rho_val in enumerate([0.85, 1.15]):
        ss = np.random.SeedSequence([MASTER_SEED, 99, u_idx])
        rng = np.random.default_rng(ss)
        lam = rho_val * 8 / 4.0
        unscaled_check[rho_val] = simulate_mgck(
            lam, 8, 16, make_lognorm_sampler(4.0, 2.0), budget_mit,
            n_meas, n_warm, rng, p_miss=p_miss_fast,
        )

    # Validation check: DES Exp(24, 72) vs. exact analytical M/M/24/72
    idx_an_des = [int(np.argmin(np.abs(rho_grid - rv))) for rv in rho_des]
    max_abs_err_fmit = float(np.max(np.abs(des_results["exp_24"]["f_mit"] - cond_F_mit[idx_an_des])))
    max_abs_err_fe2e = float(np.max(np.abs(des_results["exp_24"]["f_e2e"] - uncond_F_e2e[idx_an_des])))

    # -------------------------------------------------------------------------
    # Print exact numerical summary (3 decimal places) to stdout
    # -------------------------------------------------------------------------
    idx_085 = int(np.argmin(np.abs(rho_grid - 0.85)))
    idx_115 = int(np.argmin(np.abs(rho_grid - 1.15)))
    idx_d085 = int(np.argmin(np.abs(rho_des - 0.85)))
    idx_d115 = int(np.argmin(np.abs(rho_des - 1.15)))

    print("=== SCRIPT 1: ILLUSTRATIVE PARAMETRIC QUEUEING & DES SUMMARY ===")
    print(f"Master seed: {MASTER_SEED} (SeedSequence per scenario/rho; warm={n_warm}, meas={n_meas})")
    print(f"E[p_esc] = {E_p:.4f}")
    print(f"At burst ratio r = {r_ref:.2f} (lambda_1 = {lam1_ref:.1f} ev/s):")
    print(f"  E[lambda] per GW = {E_lam[idx_ref]:.3f} ev/s")
    print(f"  Cov(lambda, p_esc) per GW = {cov_ref:.3f} ev/s")
    print(f"  Fog naive load (M=4) = {naive_ref:.3f} ev/s (rho_naive = {naive_ref/fog_cap:.3f})")
    print(f"  Fog exact load (M=4) = {exact_ref:.3f} ev/s (rho_exact = {exact_ref/fog_cap:.3f})")
    print(f"  Underestimation factor = {exact_ref/naive_ref:.3f}x")
    print(f"DES vs. Analytical M/M/24/72 max |err| across {len(rho_des)} rho points: F_mit={max_abs_err_fmit:.4f}, F_e2e={max_abs_err_fe2e:.4f}")

    print("\n--- Analytical M/M/24/72 Lower Bound (pre-detection blocking; p_miss=0.04) ---")
    print(f"  rho=0.85 uncap: p_drop={p_drop_uncap[idx_085]:.3f}, L_mit={cond_L_mit_mean[idx_085]:.3f} s, F_mit={cond_F_mit[idx_085]:.3f}, F_e2e={uncond_F_e2e[idx_085]:.3f}, gap={gap_analytical[idx_085]:.3f}")
    print(f"  rho=1.15 uncap: p_drop={p_drop_uncap[idx_115]:.3f}, L_mit={cond_L_mit_mean[idx_115]:.3f} s, F_mit={cond_F_mit[idx_115]:.3f}, F_e2e={uncond_F_e2e[idx_115]:.3f}, gap={gap_analytical[idx_115]:.3f}")
    print(f"  rho=1.15 R2cap: p_shed={p_shed_cap[idx_115]:.3f}, p_drop={p_drop_cap[idx_115]:.3f}, L_mit={cond_L_mit_cap[idx_115]:.3f} s, F_mit={cond_F_mit_cap[idx_115]:.3f}, F_e2e={uncond_F_e2e_cap[idx_115]:.3f}, gap={uncond_F_e2e_cap[idx_115]-cond_F_mit_cap[idx_115]:.3f}")

    print(f"\n--- DES Sensitivity Table (scaled budget B_d/E[S]={rel_budget:.4f}, B/N_slot=2) ---")
    print(f"  {'Scenario':26s} | {'rho':>4s} | {'p_drop':>6s} | {'F_mit':>6s} | {'F_e2e':>6s} | {'Gap':>6s} | {'E[soj]':>7s}")
    for rv, ian, ide in [(0.85, idx_085, idx_d085), (1.15, idx_115, idx_d115)]:
        print(f"  {'Analytical M/M/24/72':26s} | {rv:4.2f} | {p_drop_uncap[ian]:6.3f} | {cond_F_mit[ian]:6.3f} | {uncond_F_e2e[ian]:6.3f} | {gap_analytical[ian]:6.3f} | {cond_L_mit_mean[ian]-L_fast-L_act:6.3f}s")
        for sc in des_scenarios:
            r = des_results[sc["key"]]
            print(f"  {sc['key']:26s} | {rv:4.2f} | {r['p_drop'][ide]:6.3f} | {r['f_mit'][ide]:6.3f} | {r['f_e2e'][ide]:6.3f} | {r['gap'][ide]:6.3f} | {r['mean_soj'][ide]:6.3f}s")

    print("\n--- Unscaled Deadline Reality Check (E[S]=4.0 s, LN Cv=2, M/G/8/24, B_d=1.095 s) ---")
    for rv in [0.85, 1.15]:
        r = unscaled_check[rv]
        print(f"  rho={rv:.2f}: p_drop={r['p_drop']:.3f}, F_mit={r['f_mit']:.3f}, F_e2e={r['f_e2e']:.3f}, gap={r['gap']:.3f}, E[soj]={r['mean_soj']:.3f}s")

    # -------------------------------------------------------------------------
    # Plot crisp 3-panel vector PDF (2 top + 1 wide bottom)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(6.5, 5.85), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.52, wspace=0.31)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel (a)
    ax1.plot(burst_ratios, fog_exact, color=C_VERMILION, lw=2.0,
             label=r"Exact $M\mathbb{E}[\lambda p_{\mathrm{esc}}]$")
    ax1.plot(burst_ratios, fog_naive, color=C_BLUE, lw=1.8, ls="--",
             label=r"Naive $M\mathbb{E}[\lambda]\mathbb{E}[p_{\mathrm{esc}}]$")
    ax1.axhline(fog_cap, color=C_DARK, lw=1.2, ls=":",
                label=rf"Capacity ({fog_cap:.0f} s$^{{-1}}$)")
    ax1.fill_between(burst_ratios, fog_naive, fog_exact, color=C_AMBER, alpha=0.18,
                     label=r"$M\mathrm{Cov}(\lambda,p_{\mathrm{esc}})$")
    ax1.scatter([r_ref], [exact_ref], color=C_VERMILION, s=26, zorder=5)
    ax1.scatter([r_ref], [naive_ref], color=C_BLUE, s=26, zorder=5)
    ax1.annotate(
        rf"$\rho={exact_ref/fog_cap:.2f}$" "\n" rf"(naive ${naive_ref/fog_cap:.2f}$)",
        xy=(r_ref, exact_ref), xytext=(2.85, 29.0),
        fontsize=7.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8),
    )
    ax1.set_title(r"(a) Burst Covariance ($M{=}4$)", pad=6)
    ax1.set_xlabel(r"Burst Ratio $\lambda_1/\lambda_0$")
    ax1.set_ylabel(r"Offered Load ($\mathrm{s^{-1}}$)")
    ax1.set_xlim(1.0, 5.0)
    ax1.set_ylim(0, 82)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, handlelength=1.8, borderpad=0.35)

    # Panel (b)
    ax2.plot(rho_grid, cond_F_mit, color=C_BLUE, lw=1.8, ls="--",
             label=r"Cond. $F_{\mathrm{mit}}$ (uncap.)")
    ax2.plot(rho_grid, uncond_F_e2e, color=C_VERMILION, lw=2.0,
             label=r"Uncond. $F_{\mathrm{e2e}}$ (uncap.)")
    ax2.plot(rho_grid, uncond_F_e2e_cap, color=C_GREEN, lw=1.8, ls="-.",
             label=r"$F_{\mathrm{e2e}}$, R2 cap (0.85)")
    ax2.axvline(1.0, color=C_DARK, lw=1.1, ls=":")
    ax2.text(1.018, 0.06, r"$\rho{=}1$", fontsize=8.0, color=C_DARK)
    ax2.set_title(r"(b) $M/M/24/72$ Lower Bound", pad=6)
    ax2.set_xlabel(r"Offered Utilization $\rho_{\mathrm{off}}$")
    ax2.set_ylabel("Failure Probability")
    ax2.set_xlim(0.30, 1.35)
    ax2.set_ylim(0.0, 1.03)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, handlelength=1.8, borderpad=0.35)

    # Panel (c): Conditional-vs.-unconditional failure gap (F_e2e - F_mit)
    ax3.plot(rho_grid, gap_analytical, color=C_BLUE, lw=2.0, ls="--",
             label=r"Analytical $M/M/24/72$ ($\mathrm{Exp}, C_v{=}1$; lower bound)")
    ax3.scatter(rho_des, des_results["exp_24"]["gap"], facecolors="none", edgecolors=C_BLUE,
                s=26, linewidths=1.0, zorder=5, label=r"DES verify: $M/M/24/72$ ($\mathrm{Exp}$)")
    for sc in des_scenarios:
        if not sc["plot"]:
            continue
        ax3.plot(
            rho_des, des_results[sc["key"]]["gap"],
            color=sc["color"], lw=1.9, ls=sc["ls"], marker=sc["marker"], markersize=4.5,
            label=sc["label"],
        )
    ax3.axvline(0.85, color=C_DARK, lw=0.9, ls=":", alpha=0.65)
    ax3.axvline(1.00, color=C_DARK, lw=1.1, ls=":")
    ax3.axvline(1.15, color=C_DARK, lw=0.9, ls=":", alpha=0.65)
    ax3.text(0.85, 0.273, r"$\rho{=}0.85$", ha="center", va="bottom", fontsize=7.8, color=C_DARK, clip_on=False)
    ax3.text(1.00, 0.273, r"$\rho{=}1.00$", ha="center", va="bottom", fontsize=7.8, color=C_DARK, clip_on=False)
    ax3.text(1.15, 0.273, r"$\rho{=}1.15$", ha="center", va="bottom", fontsize=7.8, color=C_DARK, clip_on=False)

    ax3.set_title(
        r"(c) DES Heavy-Tail & Lower-Concurrency Sensitivity: Gap $F_{\mathrm{e2e}} - F_{\mathrm{mit}}$ (Scaled $B_d/\mathbb{E}[S]{=}2.74$)",
        pad=19,
    )
    ax3.set_xlabel(r"Offered Fog Utilization $\rho_{\mathrm{off}} = \bar{\lambda}_{\mathrm{Fog}} / (N_{\mathrm{slot}}\mu_{\mathrm{slot,eff}})$")
    ax3.set_ylabel(r"Gap $\Delta F = F_{\mathrm{e2e}} - F_{\mathrm{mit}}$")
    ax3.set_xlim(0.42, 1.33)
    ax3.set_ylim(0.02, 0.27)
    ax3.grid(True, linestyle=":", alpha=0.45)
    ax3.legend(
        loc="upper left", frameon=True, framealpha=0.94, ncol=1,
        handlelength=1.9, borderpad=0.35, labelspacing=0.26, fontsize=7.8,
    )

    fig.suptitle(
        "Illustrative Parametric & DES Model (Eqs. 1–6; Seed 42; Not Empirical IDS Data)",
        fontsize=9.2, style="italic", color=C_DARK, y=0.985,
    )
    fig.subplots_adjust(left=0.105, right=0.975, top=0.895, bottom=0.090)
    plt.savefig("fig_queueing_parametric.pdf", format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    main()
