import os
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from astropy.io import fits
from scipy.signal import medfilt

BASE_DIR = Path(__file__).resolve().parent

APPROVED_TICS = [
    297647356, 302686340, 348029211, 196352977, 311931991, 125757092,
    184687644, 285277970, 58019243,  385507996, 202376043, 408726933,
    461579141, 247007337, 265386046, 389908768, 453455638, 301741542,
    401466567, 346851422, 54529963,  184733245, 241020339, 104200029,
    116498204, 116062703, 403434073, 218233676
]

CORE_24_TICS = [
    196352977, 348029211, 125757092, 184687644, 285277970, 58019243,
    385507996, 202376043, 461579141, 247007337, 265386046, 389908768,
    453455638, 301741542, 401466567, 346851422, 54529963,  184733245,
    241020339, 104200029, 116498204, 116062703, 403434073, 218233676
]

R_SUN_TO_R_EARTH = 109.076
R_SUN_TO_R_JUP = 9.955


def read_shortlist(fallback_tics=CORE_24_TICS):
    csv_path = BASE_DIR / "shortlist_candidates.csv"
    if csv_path.exists():
        try:
            short_df = pd.read_csv(csv_path)
            col = next((c for c in ("tic_id", "TIC_ID", "TIC ID", "tic") if c in short_df.columns), None)
            if col is not None and not short_df.empty:
                tics = pd.to_numeric(short_df[col], errors="coerce").dropna().astype(int).unique().tolist()
                if tics:
                    return tics
        except Exception as e:
            print(f"[WARN] Could not read shortlist_candidates.csv ({e}); using fallback TIC list.")
    return list(fallback_tics)


def get_star_params(tic_list):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,Tmag,Teff,logg,rad,mass,contratio,d",
            "filters": [
                {"paramName": "ID", "values": [str(t) for t in tic_list]}
            ],
        },
        "pagesize": 1000,
        "page": 1,
    }
    resp = requests.post(url, data={"request": json.dumps(req)}, timeout=60)
    resp.raise_for_status()
    rows = resp.json().get("data", [])
    star_df = pd.DataFrame(rows)
    if star_df.empty:
        return pd.DataFrame(columns=["Tmag", "Teff", "logg", "rad", "mass", "contratio", "d"])
    star_df["ID"] = star_df["ID"].astype(int)
    return star_df.drop_duplicates(subset=["ID"]).set_index("ID")


def split_urls(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [str(u).strip() for u in raw if u]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            return [str(u).strip() for u in json.loads(s) if u]
        except Exception:
            pass
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return [u.strip().strip('"').strip("'") for u in s.split(",") if u.strip()]


def pick_col(row, candidates):
    for name in candidates:
        if name in row.index and pd.notna(row[name]):
            return name, row[name]
    raise KeyError(f"None of {candidates} found in columns: {list(row.index)}")


def grab_fits(item):
    url = item if item.startswith("http") else f"https://mast.stsci.edu/api/v0.1/Download/file?uri={item}"
    try:
        r = requests.get(url, timeout=(10, 20))
        if r.status_code != 200:
            return None
        with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
            data = hdul[1].data
            t = np.asarray(data["TIME"], dtype=float)
            f = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            q = np.asarray(data["QUALITY"], dtype=int)
            mask = np.isfinite(t) & np.isfinite(f) & (q == 0)
            t, f = t[mask], f[mask]
            if len(t) < 200:
                return None
            f_norm = f / np.median(f)
            dt_days = np.median(np.diff(t))
            win = int(round(1.0 / max(dt_days, 1e-4)))
            if win % 2 == 0:
                win += 1
            win = max(11, min(win, len(f_norm) - 1 if len(f_norm) % 2 == 0 else len(f_norm)))
            if win % 2 == 0:
                win -= 1
            trend = medfilt(f_norm, kernel_size=win)
            return t, f_norm / trend
    except Exception:
        return None


def load_curves(fits_urls):
    all_t, all_f = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(grab_fits, fits_urls):
            if res is not None:
                all_t.append(res[0])
                all_f.append(res[1])
    if not all_t:
        return None, None
    order = np.argsort(np.concatenate(all_t))
    return np.concatenate(all_t)[order], np.concatenate(all_f)[order]


def find_mid_transit(t, f, period, dur_days):
    n_bins = int(np.clip(round(period / max(dur_days / 8.0, 1e-4)), 400, 4000))
    phase = (t - t[0]) % period
    bin_idx = (np.floor((phase / period) * n_bins).astype(int)) % n_bins

    dip = np.clip(1.0 - f, -0.05, 0.25)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(float)
    dip_sum = np.bincount(bin_idx, weights=dip, minlength=n_bins)

    k = min(max(3, int(round((dur_days / period) * n_bins))), n_bins - 1)
    ext_c = np.concatenate([counts, counts[:k]])
    ext_d = np.concatenate([dip_sum, dip_sum[:k]])
    win_c = np.cumsum(np.concatenate([[0.0], ext_c]))
    win_d = np.cumsum(np.concatenate([[0.0], ext_d]))
    win_counts = win_c[k:k + n_bins] - win_c[:n_bins]
    win_dip = win_d[k:k + n_bins] - win_d[:n_bins]

    pos = win_counts[win_counts > 0]
    min_pts = max(5.0, 0.2 * float(np.median(pos))) if len(pos) else 5.0
    score = np.where(
        win_counts >= min_pts,
        win_dip / np.sqrt(np.maximum(win_counts, 1.0)),
        -np.inf,
    )

    best_start = int(np.argmax(score))
    best_center_bin = (best_start + 0.5 * k) % n_bins
    return float(t[0] + (best_center_bin / n_bins) * period)


def odd_even_test(row):
    _, raw_urls = pick_col(row, ["fits_urls", "fits_uris", "urls", "uris"])
    urls = split_urls(raw_urls)
    t, f = load_curves(urls)
    if t is None:
        return {"n_transits": 0, "odd_ppm": np.nan, "even_ppm": np.nan, "odd_even_sigma": np.nan}

    period = float(row["period_days"])
    dur_col, dur_val = pick_col(
        row, ["duration_hours", "duration_hrs", "dur_hours", "duration_days", "duration"]
    )
    dur_val = float(dur_val)
    if "hour" in dur_col or "hr" in dur_col:
        dur_days = dur_val / 24.0
    elif "day" in dur_col:
        dur_days = dur_val
    else:
        dur_days = dur_val / 24.0 if dur_val > 0.5 else dur_val

    t0 = find_mid_transit(t, f, period, dur_days)
    half_dur = 0.4 * dur_days

    epoch = np.round((t - t0) / period).astype(int)
    dt = t - (t0 + epoch * period)

    in_core = np.abs(dt) <= half_dur
    out_local = (np.abs(dt) > 1.5 * dur_days) & (np.abs(dt) < 4.0 * dur_days)

    unique_epochs, counts = np.unique(epoch[in_core], return_counts=True)
    n_transits = int(np.sum(counts >= 3))

    odd_mask = in_core & (epoch % 2 != 0)
    even_mask = in_core & (epoch % 2 == 0)

    if np.sum(odd_mask) < 5 or np.sum(even_mask) < 5 or np.sum(out_local) < 20:
        return {"n_transits": n_transits, "odd_ppm": np.nan, "even_ppm": np.nan, "odd_even_sigma": np.nan}

    base = np.median(f[out_local])
    odd_depth = (base - np.mean(f[odd_mask])) * 1e6
    even_depth = (base - np.mean(f[even_mask])) * 1e6

    odd_err = (np.std(f[odd_mask]) / np.sqrt(np.sum(odd_mask))) * 1e6
    even_err = (np.std(f[even_mask]) / np.sqrt(np.sum(even_mask))) * 1e6
    comb_err = np.hypot(odd_err, even_err)
    sigma_diff = abs(odd_depth - even_depth) / comb_err if comb_err > 0 else np.nan

    return {
        "n_transits": n_transits,
        "odd_ppm": round(odd_depth, 1),
        "even_ppm": round(even_depth, 1),
        "odd_even_sigma": round(sigma_diff, 2),
    }


def main():
    target_tics = read_shortlist(CORE_24_TICS)
    from vet_candidates import fetch_candidates
    df = fetch_candidates()
    sub = df[df["tic_id"].isin(target_tics)].copy()
    sub = sub.sort_values("snr", ascending=False).reset_index(drop=True)

    tic_meta = get_star_params(sub["tic_id"].tolist())

    results = []
    for _, row in sub.iterrows():
        tic = int(row["tic_id"])
        meta = tic_meta.loc[tic] if tic in tic_meta.index else {}
        r_star = float(meta["rad"]) if pd.notna(meta.get("rad")) else np.nan
        teff = float(meta["Teff"]) if pd.notna(meta.get("Teff")) else np.nan
        contratio = float(meta["contratio"]) if pd.notna(meta.get("contratio")) else np.nan

        depth_frac = float(row["depth_ppm"]) / 1e6
        diluted_factor = (1.0 + contratio) if pd.notna(contratio) else 1.0
        true_depth_frac = depth_frac * diluted_factor

        rp_earth = r_star * np.sqrt(true_depth_frac) * R_SUN_TO_R_EARTH if pd.notna(r_star) else np.nan
        rp_jup = r_star * np.sqrt(true_depth_frac) * R_SUN_TO_R_JUP if pd.notna(r_star) else np.nan

        oe = odd_even_test(row)

        if pd.notna(rp_earth) and rp_earth > 22.0:
            verdict = "LIKELY EB (Rp > 2 Rj)"
        elif pd.notna(oe["odd_even_sigma"]) and oe["odd_even_sigma"] > 3.5:
            verdict = "ODD-EVEN MISMATCH (2P EB)"
        elif oe["n_transits"] < 2:
            verdict = "SINGLE TRANSIT / CHECK"
        elif pd.notna(rp_earth) and rp_earth <= 4.0:
            verdict = "PRIME SMALL PLANET"
        elif pd.notna(rp_earth) and rp_earth <= 15.0:
            verdict = "PRIME GIANT PLANET"
        else:
            verdict = "CHECK STELLAR RADIUS"

        results.append({
            "tic_id": tic,
            "period_d": round(float(row["period_days"]), 5),
            "depth_ppm": round(float(row["depth_ppm"]), 1),
            "snr": round(float(row["snr"]), 2),
            "R_star_Rsun": round(r_star, 3) if pd.notna(r_star) else np.nan,
            "Teff_K": int(teff) if pd.notna(teff) else np.nan,
            "contratio": round(contratio, 3) if pd.notna(contratio) else np.nan,
            "Rp_Rearth": round(rp_earth, 2) if pd.notna(rp_earth) else np.nan,
            "Rp_Rjup": round(rp_jup, 2) if pd.notna(rp_jup) else np.nan,
            "n_transits": oe["n_transits"],
            "odd_ppm": oe["odd_ppm"],
            "even_ppm": oe["even_ppm"],
            "oe_sigma": oe["odd_even_sigma"],
            "verdict": verdict,
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(BASE_DIR / "deep_vet_results.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()