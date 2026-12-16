import io, os, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import psycopg2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy.ndimage import median_filter
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from dotenv import load_dotenv

load_dotenv()
DB_URI = os.getenv("DB_URI")
if not DB_URI:
    raise RuntimeError("Missing DB_URI in .env file")

MAX_SEC = 6
DL_WORKERS = 4
local = threading.local()


def sess():
    s = getattr(local, "session", None)
    if s is None:
        s = requests.Session()
        r = Retry(total=1, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=r, pool_connections=2, pool_maxsize=2))
        s.headers.update({"User-Agent": "TESS-PlanetHunt-Vetter/1.0"})
        local.session = s
    return s


def known_tics():
    # TOIs + confirmed
    known = set()
    for q in ("select tid from toi", "select tic_id from pscomppars"):
        r = requests.get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
                         params={"query": q, "format": "csv"}, timeout=60)
        r.raise_for_status()
        for line in r.text.splitlines()[1:]:
            d = re.sub(r"\D", "", line)
            if d:
                known.add(int(d))
    return known


def get_cands():
    conn = psycopg2.connect(DB_URI, connect_timeout=15)
    df = pd.read_sql_query("""
        SELECT c.id, c.tic_id, c.discovered_by, c.period_days, c.duration_hours,
               c.depth_ppm, c.snr, c.sectors_scanned, t.tmag, t.fits_urls
        FROM candidates c
        JOIN targets t ON c.tic_id = t.tic_id
        ORDER BY c.snr DESC;
    """, conn)
    conn.close()
    return df


def one_per_sector(urls):
    # SPOC first
    best = {}
    for u in sorted(urls, key=lambda x: not x.endswith("-s_lc.fits")):
        m = re.search(r"[-_]s(\d{4})[-_]", u.split("/")[-1])
        best.setdefault(m.group(1) if m else u, u)
    return [best[k] for k in sorted(best)]


def pick_sectors(urls, n=MAX_SEC):
    urls = one_per_sector(urls)
    if len(urls) <= n:
        return urls
    return [urls[i] for i in np.linspace(0, len(urls) - 1, n, dtype=int)]


def dl_sector(url):
    resp = sess().get(url, timeout=(10, 25))
    resp.raise_for_status()
    with fits.open(io.BytesIO(resp.content), memmap=False) as hdul:
        data = hdul[1].data
        cols = data.columns.names
        if "PDCSAP_FLUX" in cols:
            col = "PDCSAP_FLUX"
        elif "KSPSAP_FLUX" in cols:
            col = "KSPSAP_FLUX"
        else:
            col = "SAP_FLUX"
        t = np.asarray(data["TIME"], dtype=np.float64)
        f = np.asarray(data[col], dtype=np.float64)
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
        if "QUALITY" in cols:
            ok &= np.asarray(data["QUALITY"]) == 0
        t, f = t[ok], f[ok]
        if len(t) < 100:
            return None
        f = f / np.median(f)
        keep = f < (1.0 + 4.5 * np.std(f))
        return t[keep], f[keep]


def detrend(t, f, bin_days=10.0 / 1440.0, window=0.75):
    # trend from binned data, applied to the full res points
    idx = np.argsort(t)
    t, f = t[idx], f[idx]
    gaps = np.where(np.diff(t) > 0.5)[0] + 1
    ts, fs = [], []

    for tc, fc in zip(np.split(t, gaps), np.split(f, gaps)):
        if len(tc) < 20:
            continue
        b = np.floor((tc - tc[0]) / bin_days).astype(np.int64)
        _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
        bt = np.bincount(inv, weights=tc) / cnt
        bf = np.bincount(inv, weights=fc) / cnt

        step = np.median(np.diff(bt)) if len(bt) > 1 else bin_days
        win = max(11, int(round(window / step))) | 1

        if len(bf) > win:
            trend = median_filter(bf, size=win, mode="nearest")
            good = trend > 0
            bt, trend = bt[good], trend[good]
            if len(bt) < 5:
                continue
            raw = np.interp(tc, bt, trend)
            good = raw > 0
            ts.append(tc[good])
            fs.append(fc[good] / raw[good])
        else:
            med = np.median(bf)
            if med > 0:
                ts.append(tc)
                fs.append(fc / med)

    if not ts:
        return np.array([]), np.array([])
    return np.concatenate(ts), np.concatenate(fs)


def binned(x, y, lo, hi, nbins):
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(x, edges) - 1
    bx, by, be = [], [], []
    for i in range(nbins):
        v = y[idx == i]
        if len(v) >= 3:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            by.append(np.median(v))
            be.append(np.std(v) / np.sqrt(len(v)))
    return np.asarray(bx), np.asarray(by), np.asarray(be)


def plot(row, pool, outdir="plots"):
    os.makedirs(outdir, exist_ok=True)
    urls = pick_sectors([u.strip() for u in row["fits_urls"].split(",") if u.strip()])

    ts, fs = [], []
    futs = [pool.submit(dl_sector, u) for u in urls]
    for fut in as_completed(futs):
        try:
            res = fut.result()
            if res is not None:
                ts.append(res[0])
                fs.append(res[1])
        except Exception:
            continue

    if not ts:
        return

    t, f = detrend(np.concatenate(ts), np.concatenate(fs))
    if len(t) < 100:
        return

    P = float(row["period_days"])
    hrs = float(row["duration_hours"]) if pd.notna(row["duration_hours"]) else 2.0
    dur = float(np.clip(hrs / 24.0, 0.02, 0.45 * P))

    # t0 isnt saved in the db so get it back with bls
    pg = BoxLeastSquares(t, f).power([P], [dur])
    t0 = float(pg.transit_time[0])

    ph = ((t - t0 + 0.5 * P) % P) / P - 0.5
    dt = ph * P * 24.0

    lo, hi = np.percentile(f, [0.2, 99.8])
    pad = max(0.001, 0.25 * (hi - lo))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    # left = whole orbit, look for secondary dips here
    ax1.scatter(ph, f, s=2, alpha=0.2, color="#8fa8c8", rasterized=True)
    x, y, _ = binned(ph, f, -0.5, 0.5, 120)
    ax1.plot(x, y, "o", ms=3.5, color="#0b3d91", label="Binned")
    ax1.axvline(0.0, color="#d62728", ls="--", lw=1.0, alpha=0.6)
    ax1.set_xlim(-0.5, 0.5)
    ax1.set_ylim(lo - pad, hi + pad)
    ax1.set_title("Full Orbital Phase")
    ax1.set_xlabel("Orbital Phase (0 = Mid-Transit)")
    ax1.set_ylabel("Detrended Normalized Flux")
    ax1.grid(alpha=0.25)

    # right = zoom on the dip
    half = min(0.5 * P * 24.0, max(2.5, 3.0 * hrs))
    win = np.abs(dt) <= half
    ax2.scatter(dt[win], f[win], s=4, alpha=0.25, color="#8fa8c8", rasterized=True)
    x, y, err = binned(dt[win], f[win], -half, half, 36)
    ax2.errorbar(x, y, yerr=err, fmt="o", ms=4.5, color="#0b3d91", ecolor="#0b3d91", elinewidth=1.0, capsize=2)
    ax2.axvline(-0.5 * hrs, color="#d62728", ls=":", lw=1.2, alpha=0.75, label="Duration (%.2f h)" % hrs)
    ax2.axvline(0.5 * hrs, color="#d62728", ls=":", lw=1.2, alpha=0.75)
    ax2.set_xlim(-half, half)
    ax2.set_title("Zoomed Transit (Centered)")
    ax2.set_xlabel("Hours from Mid-Transit")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    tag = "KNOWN TOI" if row.get("is_known_toi", False) else "NEW"
    fig.suptitle("[%s] TIC %s | Tmag=%.2f | P=%.5f d | Depth=%.0f ppm | SNR=%.2f (%s)"
                 % (tag, row["tic_id"], row["tmag"], P, row["depth_ppm"], row["snr"], row["discovered_by"]),
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "TIC_%s_SNR_%.2f.png" % (row["tic_id"], row["snr"])), dpi=150)
    plt.close(fig)


def main():
    print("Fetching candidates from Supabase...")
    df = get_cands()
    if df.empty:
        print("No candidates logged yet. Let the workers run first!")
        return

    print("Cross-matching against NASA Exoplanet Archive TOI and confirmed-planet lists...")
    df["is_known_toi"] = df["tic_id"].isin(known_tics())
    df.drop(columns=["fits_urls"]).to_csv("all_vetted_candidates.csv", index=False)

    # only plot the strong ones
    top = df[df["snr"] >= 11].copy()
    top.drop(columns=["fits_urls"]).to_csv("shortlist_candidates.csv", index=False)

    new = top[~top["is_known_toi"]]
    print("\nAll candidates: %d | Shortlist (SNR >= 11): %d | Known TOIs/planets: %d | NEW Uncatalogued: %d"
          % (len(df), len(top), top["is_known_toi"].sum(), len(new)))
    print(top[["tic_id", "discovered_by", "period_days", "depth_ppm", "snr", "is_known_toi"]].to_string(index=False))

    print("\nGenerating detrended, centered phase-folded plots for %d shortlist candidates..." % len(top))
    with ThreadPoolExecutor(max_workers=DL_WORKERS) as pool:
        for i, (_, row) in enumerate(top.iterrows(), 1):
            # already plotted
            if os.path.exists(os.path.join("plots", "TIC_%s_SNR_%.2f.png" % (row["tic_id"], row["snr"]))):
                continue
            print("[%d/%d] Plotting TIC %s (SNR=%.2f)..." % (i, len(top), row["tic_id"], row["snr"]), flush=True)
            try:
                plot(row, pool)
            except Exception as e:
                print("Plot skipped for TIC %s: %s" % (row["tic_id"], e), flush=True)
    print("Done! Check all_vetted_candidates.csv, shortlist_candidates.csv, and the plots/ folder.")


if __name__ == "__main__":
    main()