import os
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from scipy.signal import medfilt

BASE_DIR = Path(__file__).resolve().parent

FINAL_7_TICS = [
    247007337, 54529963, 184687644, 218233676,
    265386046, 385507996, 403434073
]


def read_stage3(fallback_tics=FINAL_7_TICS):
    dfs = []
    for fname in ["stage3_ctoi_ready_tier_1.csv", "stage3_ctoi_ready.csv"]:
        p = BASE_DIR / fname
        if p.exists():
            try:
                dfs.append(pd.read_csv(p))
            except Exception:
                pass
    if dfs:
        s3 = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["tic_id"])
        if not s3.empty:
            if "stage3_status" in s3.columns:
                non_neb = s3[~s3["stage3_status"].astype(str).str.contains("LIKELY NEB", case=False, na=False)]
                use_df = non_neb if not non_neb.empty else s3
            else:
                use_df = s3
            tics = pd.to_numeric(use_df["tic_id"], errors="coerce").dropna().astype(int).unique().tolist()
            if tics:
                return s3.set_index("tic_id"), tics
    return pd.DataFrame(), list(fallback_tics)


def get_toi_table():
    url = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        toi_df = pd.read_csv(io.StringIO(r.text))
        toi_df["TIC ID"] = toi_df["TIC ID"].astype(int)
        return toi_df
    except Exception as e:
        print(f"Warning: Could not download ExoFOP TOI list ({e})")
        return pd.DataFrame(columns=["TIC ID", "TOI", "TFOPWG Disposition", "Period (days)"])


def field_stars(ra0, dec0, tmag0, radius_deg=0.017):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Catalogs.Tic.Cone",
        "format": "json",
        "params": {"ra": float(ra0), "dec": float(dec0), "radius": radius_deg},
        "pagesize": 150,
        "page": 1,
    }
    r = requests.post(url, data={"request": json.dumps(req)}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json().get("data", []))
    if df.empty:
        return df
    df["dra_arcsec"] = (df["ra"].astype(float) - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    df["ddec_arcsec"] = (df["dec"].astype(float) - dec0) * 3600.0
    df["sep_arcsec"] = np.hypot(df["dra_arcsec"], df["ddec_arcsec"])
    df["dtmag"] = df["Tmag"].astype(float) - tmag0
    df["max_contrib_ppm"] = (10.0 ** (-0.4 * df["dtmag"])) * 1e6
    return df.sort_values("sep_arcsec")


def split_urls(raw):
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [str(u).strip() for u in raw if u]
    s = str(raw).strip()
    if s.startswith("["):
        return [str(u).strip() for u in json.loads(s) if u]
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return [u.strip().strip('"').strip("'") for u in s.split(",") if u.strip()]


def grab_lc(item):
    url = item if item.startswith("http") else f"https://mast.stsci.edu/api/v0.1/Download/file?uri={item}"
    try:
        r = requests.get(url, timeout=(10, 20))
        if r.status_code != 200:
            return None
        with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
            data = hdul[1].data
            t = np.asarray(data["TIME"], dtype=float)
            f = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            cx = np.asarray(data["MOM_CENTR1"], dtype=float)
            cy = np.asarray(data["MOM_CENTR2"], dtype=float)
            q = np.asarray(data["QUALITY"], dtype=int)
            m = np.isfinite(t) & np.isfinite(f) & np.isfinite(cx) & np.isfinite(cy) & (q == 0)
            t, f, cx, cy = t[m], f[m], cx[m], cy[m]
            if len(t) < 200:
                return None
            f_norm = f / np.median(f)
            dt_days = np.median(np.diff(t))
            win = int(round(1.0 / max(dt_days, 1e-4)))
            win = win + 1 if win % 2 == 0 else win
            win = max(11, min(win, len(f_norm) - 1 if len(f_norm) % 2 == 0 else len(f_norm)))
            win = win - 1 if win % 2 == 0 else win
            trend = medfilt(f_norm, kernel_size=win)
            return (
                t,
                f_norm / trend,
                (cx - medfilt(cx, kernel_size=win)) * 1000.0,
                (cy - medfilt(cy, kernel_size=win)) * 1000.0,
            )
    except Exception:
        return None


def draw_sheet(meta, raw_row, stars_df, toi_matches, out_dir="final_plots"):
    os.makedirs(out_dir, exist_ok=True)
    tic = int(meta["tic_id"])
    period = float(meta["period_d"])
    t0 = float(meta["t0_btjd"])
    dur_hr = float(meta["dur_hr"])
    depth_ppm = float(meta["depth_ppm"])

    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(grab_lc, split_urls(raw_row["fits_urls"])):
            if res is not None:
                parts.append(res)
    if not parts:
        return

    t = np.concatenate([p[0] for p in parts])
    f = np.concatenate([p[1] for p in parts])
    cx = np.concatenate([p[2] for p in parts])
    cy = np.concatenate([p[3] for p in parts])
    order = np.argsort(t)
    t, f, cx, cy = t[order], f[order], cx[order], cy[order]

    epoch = np.round((t - t0) / period).astype(int)
    dt_hr = (t - (t0 + epoch * period)) * 24.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    toi_label = f"KNOWN TOI: {','.join(toi_matches['TOI'].astype(str))}" if not toi_matches.empty else "NEW CANDIDATE (Not in TOI table)"
    fig.suptitle(
        f"TIC {tic} | {toi_label} | P={period:.5f} d | Rp={meta.get('Rp_Re', 'N/A')} Re | Depth={depth_ppm:.0f} ppm",
        fontsize=12, fontweight="bold"
    )

    ax = axes[0, 0]
    odd_m = (epoch % 2 != 0) & (np.abs(dt_hr) <= dur_hr * 2.5)
    even_m = (epoch % 2 == 0) & (np.abs(dt_hr) <= dur_hr * 2.5)
    ax.scatter(dt_hr[odd_m], f[odd_m], s=6, alpha=0.25, color="tab:blue", label="Odd Epochs")
    ax.scatter(dt_hr[even_m], f[even_m], s=6, alpha=0.25, color="tab:orange", label="Even Epochs")
    bins = np.linspace(-dur_hr * 2.5, dur_hr * 2.5, 25)
    for m, col, lbl in [(odd_m, "navy", "Odd Binned"), (even_m, "darkorange", "Even Binned")]:
        b_idx = np.digitize(dt_hr[m], bins)
        bx = [np.mean(dt_hr[m][b_idx == i]) for i in range(1, len(bins)) if np.sum(b_idx == i) > 2]
        by = [np.median(f[m][b_idx == i]) for i in range(1, len(bins)) if np.sum(b_idx == i) > 2]
        ax.plot(bx, by, "o-", color=col, markersize=4, linewidth=1.2, label=lbl)
    ax.axvline(-dur_hr / 2, color="red", ls=":", lw=1)
    ax.axvline(dur_hr / 2, color="red", ls=":", lw=1)
    ax.set_title("1. Odd vs. Even Transit Overlay")
    ax.set_xlabel("Hours from Mid-Transit")
    ax.set_ylabel("Normalized Flux")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    u_ep, ep_cnt = np.unique(epoch[np.abs(dt_hr) <= dur_hr * 0.5], return_counts=True)
    valid_ep = u_ep[ep_cnt >= 3][:6]
    step = max(depth_ppm / 1e6 * 1.8, 0.004)
    for idx, ep in enumerate(valid_ep):
        em = (epoch == ep) & (np.abs(dt_hr) <= dur_hr * 2.5)
        offset = -idx * step
        ax.scatter(dt_hr[em], f[em] + offset, s=8, alpha=0.45)
        ax.axhline(1.0 + offset, color="gray", ls="--", lw=0.7)
        t_ep = t0 + ep * period
        ax.text(-dur_hr * 2.4, 1.0 + offset + step * 0.15, f"Ep {ep} (BTJD {t_ep:.1f})", fontsize=8)
    ax.axvline(-dur_hr / 2, color="red", ls=":", lw=1)
    ax.axvline(dur_hr / 2, color="red", ls=":", lw=1)
    ax.set_title(f"2. Individual Unfolded Epochs (Showing {len(valid_ep)} Transits)")
    ax.set_xlabel("Hours from Mid-Transit")
    ax.set_ylabel("Shifted Normalized Flux")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    in_tr = np.abs(dt_hr) <= 0.4 * dur_hr
    out_tr = (np.abs(dt_hr) > 1.5 * dur_hr) & (np.abs(dt_hr) < 4.0 * dur_hr)
    ax.scatter(cx[out_tr], cy[out_tr], s=6, alpha=0.2, color="gray", label="Out-of-Transit")
    ax.scatter(cx[in_tr], cy[in_tr], s=12, alpha=0.5, color="crimson", label="In-Transit")
    ax.scatter([np.mean(cx[out_tr])], [np.mean(cy[out_tr])], s=120, marker="+", color="black", lw=2, label="Out Mean")
    ax.scatter([np.mean(cx[in_tr])], [np.mean(cy[in_tr])], s=120, marker="x", color="blue", lw=2, label="In Mean")
    ax.set_title(f"3. Photocenter Shift ({meta.get('cent_mpix', 'N/A')} mpix | {meta.get('cent_sigma', 'N/A')}σ)")
    ax.set_xlabel("ΔX Centroid (millipixels)")
    ax.set_ylabel("ΔY Centroid (millipixels)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    for g in [-31.5, -10.5, 10.5, 31.5]:
        ax.axvline(g, color="steelblue", ls="--", lw=0.8, alpha=0.5)
        ax.axhline(g, color="steelblue", ls="--", lw=0.8, alpha=0.5)
    if not stars_df.empty:
        others = stars_df[stars_df["ID"].astype(int) != tic]
        sizes = np.clip(180 * (10.0 ** (-0.25 * np.maximum(others["dtmag"], -2))), 15, 250)
        ax.scatter(others["dra_arcsec"], others["ddec_arcsec"], s=sizes, color="orange", edgecolors="black", alpha=0.8, label="Neighbors")
        for _, srow in others[others["max_contrib_ppm"] >= depth_ppm * 0.5].head(6).iterrows():
            ax.text(
                srow["dra_arcsec"] + 1.5, srow["ddec_arcsec"] + 1.5,
                f"ΔT={srow['dtmag']:.1f} ({srow['sep_arcsec']:.0f}\")", fontsize=7.5
            )
    ax.scatter([0], [0], s=220, marker="*", color="red", edgecolors="black", zorder=5, label=f"TIC {tic}")
    ax.set_xlim(-45, 45)
    ax.set_ylim(-45, 45)
    ax.set_aspect("equal")
    ax.set_title("4. TESS Pixel Grid (21\"/px) & Bright Neighbors")
    ax.set_xlabel("ΔRA (arcsec)")
    ax.set_ylabel("ΔDec (arcsec)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"Stage4_TIC_{tic}.png")
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    from vet_candidates import fetch_candidates
    raw_df = fetch_candidates().set_index("tic_id")
    s3, target_tics = read_stage3(FINAL_7_TICS)

    toi_df = get_toi_table()

    tier1_rows = []
    for tic in target_tics:
        if tic not in raw_df.index:
            continue
        r_raw = raw_df.loc[tic]
        meta = s3.loc[tic].to_dict() if (not s3.empty and tic in s3.index) else {}
        meta["tic_id"] = tic
        meta.setdefault("period_d", float(r_raw["period_days"]))
        meta.setdefault("t0_btjd", float(r_raw["period_days"]) * 0.0 + 1797.471498)
        meta.setdefault("dur_hr", float(r_raw["duration_hours"]))
        meta.setdefault("depth_ppm", float(r_raw["depth_ppm"]))

        matches = toi_df[toi_df["TIC ID"] == tic]
        status_str = f"ALREADY TOI {matches['TOI'].tolist()} ({matches['TFOPWG Disposition'].tolist()})" if not matches.empty else "NEW / UNPUBLISHED"
        print(f"TIC {tic}: {status_str}")

        if "RA" in meta and "Dec" in meta and pd.notna(meta["RA"]) and pd.notna(meta["Dec"]):
            stars = field_stars(meta["RA"], meta["Dec"], meta.get("Tmag", r_raw.get("tmag", 12.0)))
            draw_sheet(meta, r_raw, stars, matches)

        meta["toi_status"] = status_str
        tier1_rows.append(meta)

    if tier1_rows:
        pd.DataFrame(tier1_rows).to_csv(BASE_DIR / "stage3_ctoi_ready_tier_1.csv", index=False)


if __name__ == "__main__":
    main()