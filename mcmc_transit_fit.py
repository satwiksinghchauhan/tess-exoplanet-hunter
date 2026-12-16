import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ellipk, ellipe
import emcee
import corner
from validate_fpp import load_clean_lightcurve

TIC_ID = 247007337
P_INIT = 7.787774
T0_INIT = 1797.471498
DUR_HR = 1.977

R_STAR = 0.29956
E_R_STAR = 0.00891
M_STAR = 0.27612
E_M_STAR = 0.02014
TEFF_STAR = 3414.0
E_TEFF_STAR = 157.0

U1_PRIOR, E_U1 = 0.18, 0.10
U2_PRIOR, E_U2 = 0.44, 0.10


def transit_flux(z, p, u1, u2):
    z = np.asarray(z, dtype=float)
    flux = np.ones_like(z)
    c0 = 1.0 - u1 - u2
    c1 = u1 + 2.0 * u2
    c2 = -u2
    norm = np.pi * (c0 + (2.0 / 3.0) * c1 + 0.5 * c2)

    m_in = (z <= (1.0 - p)) & (z >= 0.0)
    if np.any(m_in):
        zi = z[m_in]
        lam_e = (p ** 2) * np.pi
        lam_d = (2.0 / 3.0) * np.pi * (1.0 - (1.0 - p ** 2) ** 1.5)
        eta_d = 0.5 * np.pi * (p ** 2) * (p ** 2 + 2.0 * (zi ** 2))
        flux[m_in] = 1.0 - (c0 * lam_e + c1 * lam_d + c2 * eta_d) / norm

    m_limb = (z > np.abs(1.0 - p)) & (z < (1.0 + p))
    if np.any(m_limb):
        zl = z[m_limb]
        k0 = np.arccos(np.clip((p ** 2 + zl ** 2 - 1.0) / (2.0 * p * zl), -1.0, 1.0))
        k1 = np.arccos(np.clip((1.0 - p ** 2 + zl ** 2) / (2.0 * zl), -1.0, 1.0))
        lam_e = (p ** 2) * k0 + k1 - 0.5 * np.sqrt(np.maximum(0.0, 4.0 * (zl ** 2) - (1.0 + zl ** 2 - p ** 2) ** 2))

        a = (zl - p) ** 2
        b = (zl + p) ** 2
        q = np.clip((1.0 - a) / (b - a), 1e-12, 1.0 - 1e-12)
        K_q = ellipk(q)
        E_q = ellipe(q)
        n_par = (a - 1.0) / a
        xi, wi = np.polynomial.legendre.leggauss(16)
        phi = 0.25 * np.pi * (xi[:, None] + 1.0)
        sin2 = np.sin(phi) ** 2
        Pi_q = 0.25 * np.pi * np.sum(
            wi[:, None] / ((1.0 - n_par[None, :] * sin2) * np.sqrt(1.0 - q[None, :] * sin2)),
            axis=0,
        )

        lam_d = (1.0 / (9.0 * np.pi * np.sqrt(p * zl))) * (
            ((1.0 - b) * (2.0 * b + a - 3.0) - 3.0 * (zl ** 2 - p ** 2) * (b - 2.0)) * K_q
            + 4.0 * p * zl * (zl ** 2 + 7.0 * p ** 2 - 4.0) * E_q
            - 3.0 * ((zl + p) / (zl - p)) * Pi_q
        ) + (2.0 / 3.0) * np.pi * (zl < p)

        eta_d = (1.0 / (2.0 * np.pi)) * (
            k1 * (p ** 2 + 2.0 * (zl ** 2))
            + (p ** 2) * (p ** 2 + 2.0 * (zl ** 2)) * k0
            - 0.25 * (1.0 + 5.0 * (p ** 2) + zl ** 2)
            * np.sqrt(np.maximum(0.0, 4.0 * (zl ** 2) - (1.0 + zl ** 2 - p ** 2) ** 2))
        )
        flux[m_limb] = 1.0 - (c0 * lam_e + c1 * lam_d + c2 * eta_d) / norm

    return flux


def model_flux(t, t0, per, k, ars, inc, u1, u2, f0):
    phase = ((t - t0 + 0.5 * per) % per - 0.5 * per) / per
    flux = np.full_like(t, f0)
    near = np.abs(phase) < 0.25
    if np.any(near):
        ang = 2.0 * np.pi * phase[near]
        x = ars * np.sin(ang)
        y = ars * np.cos(ang) * np.cos(inc)
        z = np.hypot(x, y)
        flux[near] = f0 * transit_flux(z, k, u1, u2)
    return flux


def fit_transit():
    os.makedirs("paper_artifacts", exist_ok=True)
    sectors, t, f, fe = load_clean_lightcurve(TIC_ID)

    epoch = np.round((t - T0_INIT) / P_INIT).astype(int)
    dt = t - (T0_INIT + epoch * P_INIT)
    mask = np.abs(dt) <= 3.5 * (DUR_HR / 24.0)
    t_fit, f_fit, fe_fit = t[mask], f[mask], fe[mask]

    RHO_STAR = 10.2716
    E_RHO_STAR = 0.1656

    def log_prior(theta):
        t0, per, k, ars, inc, u1, u2, f0 = theta
        if not (T0_INIT - 0.015 < t0 < T0_INIT + 0.015):
            return -np.inf
        if not (P_INIT - 0.0005 < per < P_INIT + 0.0005):
            return -np.inf
        if not (0.015 < k < 0.08):
            return -np.inf
        if not (25.0 < ars < 55.0):
            return -np.inf
        b_val = ars * np.cos(inc)
        if not (0.0 <= b_val < 0.90):
            return -np.inf
        if not (0.0 <= u1 <= 1.0 and -0.2 <= u2 <= 1.0 and (u1 + u2) < 1.0):
            return -np.inf
        if not (0.998 < f0 < 1.002):
            return -np.inf

        rho_model = 0.013418 * (ars ** 3) / (per ** 2)
        lp_rho = -0.5 * ((rho_model - RHO_STAR) / E_RHO_STAR) ** 2
        lp_ld = -0.5 * (((u1 - U1_PRIOR) / E_U1) ** 2 + ((u2 - U2_PRIOR) / E_U2) ** 2)
        return lp_rho + lp_ld

    def log_prob(theta):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        model = model_flux(t_fit, *theta)
        if not np.all(np.isfinite(model)):
            return -np.inf
        return lp - 0.5 * np.sum(((f_fit - model) / fe_fit) ** 2)

    p0 = np.array([T0_INIT, P_INIT, 0.040, 35.9, np.deg2rad(89.44), U1_PRIOR, U2_PRIOR, 1.0])
    ndim = len(p0)
    nwalkers = 32
    rng = np.random.default_rng(42)
    pos = p0 + rng.normal(0, [1e-4, 1e-6, 1e-3, 0.5, 1e-3, 1e-2, 1e-2, 1e-5], size=(nwalkers, ndim))

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    state = sampler.run_mcmc(pos, 600, progress=True)
    sampler.reset()
    sampler.run_mcmc(state, 1800, progress=True)

    samples = sampler.get_chain(flat=True)
    n_samp = len(samples)

    r_star_draws = rng.normal(R_STAR, E_R_STAR, size=n_samp)
    teff_draws = rng.normal(TEFF_STAR, E_TEFF_STAR, size=n_samp)

    k_s = samples[:, 2]
    ars_s = samples[:, 3]
    inc_s = samples[:, 4]
    b_s = ars_s * np.cos(inc_s)
    rp_re_s = k_s * r_star_draws * 109.076
    depth_ppm_s = (k_s ** 2) * 1e6
    a_au_s = (ars_s * r_star_draws) * 0.00465047
    teq_s = teff_draws * np.sqrt(1.0 / (2.0 * ars_s))
    insol_s = (r_star_draws ** 2) * ((teff_draws / 5772.0) ** 4) / (a_au_s ** 2)

    param_dict = {
        "Period P (days)": samples[:, 1],
        "Mid-transit T0 (BTJD)": samples[:, 0],
        "Radius ratio Rp/R*": k_s,
        "Transit depth (ppm)": depth_ppm_s,
        "Scaled semi-major axis a/R*": ars_s,
        "Inclination i (deg)": np.rad2deg(inc_s),
        "Impact parameter b": b_s,
        "Planet radius Rp (R_earth)": rp_re_s,
        "Semi-major axis a (AU)": a_au_s,
        "Insolation S (S_earth)": insol_s,
        "Equilibrium temp Teq (K)": teq_s,
        "Limb darkening u1": samples[:, 5],
        "Limb darkening u2": samples[:, 6],
    }

    rows = []
    print("\n=== MCMC POSTERIOR TRANSIT & PLANETARY PARAMETERS (TIC 247007337 b) ===")
    for name, arr in param_dict.items():
        q16, q50, q84 = np.percentile(arr, [16, 50, 84])
        plus, minus = q84 - q50, q50 - q16
        fmt = ".6f" if "Period" in name or "T0" in name else (".4f" if "ratio" in name or "AU" in name else ".2f")
        val_str = f"{q50:{fmt}} +{plus:{fmt}} / -{minus:{fmt}}"
        print(f"  {name:<30}: {val_str}")
        rows.append({"Parameter": name, "Median": q50, "Plus_1sigma": plus, "Minus_1sigma": minus, "Formatted": val_str})

    pd.DataFrame(rows).to_csv("paper_artifacts/mcmc_params_TIC247007337.csv", index=False)

    med_params = np.median(samples, axis=0)
    t0_m, per_m = med_params[0], med_params[1]
    phase_hr = ((t_fit - t0_m + 0.5 * per_m) % per_m - 0.5 * per_m) * 24.0
    order = np.argsort(phase_hr)

    best_model = model_flux(t_fit, *med_params)
    resid_ppm = (f_fit - best_model) * 1e6

    bins = np.linspace(-4.5, 4.5, 55)
    bin_centers, bin_flux, bin_err = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_b = (phase_hr >= b0) & (phase_hr < b1)
        if np.sum(in_b) >= 5:
            bin_centers.append(0.5 * (b0 + b1))
            bin_flux.append(np.mean(f_fit[in_b]))
            bin_err.append(np.std(f_fit[in_b]) / np.sqrt(np.sum(in_b)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06})
    ax1.scatter(phase_hr, f_fit, s=4, alpha=0.18, color="gray", label="TESS Cadences (Sectors 18, 42, 43, 70, 71)")
    ax1.errorbar(bin_centers, bin_flux, yerr=bin_err, fmt="o", color="navy", ms=5, lw=1.2, zorder=4, label="10-min Phase Bins")
    ax1.plot(phase_hr[order], best_model[order], color="crimson", lw=2.2, zorder=5, label=f"Best-Fit Mandel-Agol Model ($R_p = {np.median(rp_re_s):.2f}\\,R_\\oplus$)")
    ax1.set_ylabel("Normalized Relative Flux", fontsize=11)
    ax1.set_xlim(-4.5, 4.5)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.set_title("Phase-Folded TESS Light Curve and Transit Model of TIC 247007337 b", fontsize=12, fontweight="bold")

    ax2.scatter(phase_hr, resid_ppm, s=4, alpha=0.18, color="gray")
    ax2.axhline(0, color="crimson", lw=1.2, ls="--")
    ax2.set_ylabel("Residuals (ppm)", fontsize=10)
    ax2.set_xlabel("Time from Mid-Transit (hours)", fontsize=11)

    plt.tight_layout()
    plt.savefig("paper_artifacts/Fig1_PhaseFolded_MCMC_TIC247007337.png", dpi=300)
    plt.close(fig)

    corner_data = np.column_stack([rp_re_s, b_s, ars_s, np.rad2deg(inc_s)])
    fig_c = corner.corner(
        corner_data,
        labels=[r"$R_p\ (R_\oplus)$", r"$b$", r"$a/R_\star$", r"$i\ (\mathrm{deg})$"],
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".2f",
    )
    fig_c.savefig("paper_artifacts/Fig2_Corner_TIC247007337.png", dpi=220)
    plt.close(fig_c)


if __name__ == "__main__":
    fit_transit()