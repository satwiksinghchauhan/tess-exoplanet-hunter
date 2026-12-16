import io, os, re, time, socket, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests
import psycopg2
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy.ndimage import median_filter
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from dotenv import load_dotenv

try:
    from transitleastsquares import transitleastsquares as TLS
    HAS_TLS = True
except ImportError:
    HAS_TLS = False

load_dotenv()
DB_URI = os.getenv("DB_URI")
if not DB_URI:
    raise RuntimeError("Missing DB_URI in .env file")

NAME = os.getenv("WORKER_NAME", socket.gethostname())

# knobs
BATCH = 1   # one at a time so nothing goes stale
BLS_SNR = 6.5   # loose on purpose, TLS does the real check
TLS_SNR = 9.0
TLS_THREADS = int(os.getenv("TLS_THREADS", "2"))
DL_WORKERS = int(os.getenv("DOWNLOAD_WORKERS", "3"))
MAX_SEC = 6

local = threading.local()


def sess():
    # one session per thread
    s = getattr(local, "session", None)
    if s is None:
        s = requests.Session()
        r = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        s.mount("https://", HTTPAdapter(max_retries=r, pool_connections=2, pool_maxsize=2))
        s.headers.update({"User-Agent": "TESS-PlanetHunt-Worker/%s" % NAME})
        local.session = s
    return s


def db():
    return psycopg2.connect(DB_URI, connect_timeout=15)


def claim_batch():
    # skip locked so workers dont grab the same star
    conn = db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                WITH next_jobs AS (
                    SELECT tic_id FROM targets
                    WHERE status = 'pending'
                       OR (status = 'processing' AND claimed_at < NOW() - INTERVAL '2 hours')
                    ORDER BY (sector_count BETWEEN 3 AND 10) DESC, md5(tic_id::text)
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE targets t
                SET status = 'processing', claimed_by = %s, claimed_at = NOW()
                FROM next_jobs nj
                WHERE t.tic_id = nj.tic_id
                RETURNING t.tic_id, t.sector_count, t.tmag, t.fits_urls;
            """, (BATCH, NAME))
            rows = cur.fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def save_result(tic, hit, nsec):
    conn = db()
    try:
        with conn.cursor() as cur:
            if hit:
                cur.execute("""
                    INSERT INTO candidates (tic_id, discovered_by, period_days, duration_hours, depth_ppm, snr, sectors_scanned)
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                """, (tic, NAME, hit["period_days"], hit["duration_hours"], hit["depth_ppm"], hit["snr"], nsec))
            cur.execute("UPDATE targets SET status = 'done' WHERE tic_id = %s;", (tic,))
        conn.commit()
    finally:
        conn.close()


def mark_error(tic):
    conn = db()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE targets SET status = 'error' WHERE tic_id = %s;", (tic,))
        conn.commit()
    finally:
        conn.close()


def known_tics():
    # no point rediscovering stuff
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


def one_per_sector(urls):
    # SPOC 2min wins
    best = {}
    for u in sorted(urls, key=lambda x: not x.endswith("-s_lc.fits")):
        m = re.search(r"[-_]s(\d{4})[-_]", u.split("/")[-1])
        best.setdefault(m.group(1) if m else u, u)
    return [best[k] for k in sorted(best)]


def pick_sectors(urls, n):
    urls = one_per_sector(urls)
    if len(urls) <= n:
        return urls
    # spread them out to keep the long baseline
    return [urls[i] for i in np.linspace(0, len(urls) - 1, n, dtype=int)]


def dl_sector(url, i, total):
    t0 = time.time()
    chunks = []
    with sess().get(url, timeout=(10, 20), stream=True) as resp:
        resp.raise_for_status()
        for c in resp.iter_content(chunk_size=262144):
            if c:
                chunks.append(c)
            # hard cutoff, MAST hangs sometimes
            if time.time() - t0 > 45:
                raise TimeoutError("Sector %s/%s exceeded 45s deadline" % (i, total))

    with fits.open(io.BytesIO(b"".join(chunks)), memmap=False) as hdul:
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
        keep = f < (1.0 + 4.5 * np.std(f))   # clip flares, never dips
        return t[keep], f[keep]


def get_lc(pool, urls, tic=""):
    sel = pick_sectors(urls, MAX_SEC)
    total = len(sel)
    ts, fs = [], []

    futs = {pool.submit(dl_sector, u, i, total): i for i, u in enumerate(sel, 1)}
    for fut in as_completed(futs):
        try:
            res = fut.result()
            if res is not None:
                ts.append(res[0])
                fs.append(res[1])
        except Exception as e:
            print("[%s] TIC %s: sector %s/%s skipped (%s)" % (NAME, tic, futs[fut], total, e), flush=True)

    if not ts:
        return None, None, 0

    t = np.concatenate(ts)
    f = np.concatenate(fs)
    idx = np.argsort(t)
    return t[idx], f[idx], len(ts)


def detrend(t, f, bin_days=10.0 / 1440.0, window=0.75):
    # returns binned (for BLS) + unbinned (for TLS)
    if len(t) < 50:
        return t, f, t, f

    gaps = np.where(np.diff(t) > 0.5)[0] + 1
    bt_all, bf_all, rt_all, rf_all = [], [], [], []

    for tc, fc in zip(np.split(t, gaps), np.split(f, gaps)):
        if len(tc) < 20:
            continue
        b = np.floor((tc - tc[0]) / bin_days).astype(np.int64)
        _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
        bt = np.bincount(inv, weights=tc) / cnt
        bf = np.bincount(inv, weights=fc) / cnt

        # window in days, so 2min and 30min data both work
        step = np.median(np.diff(bt)) if len(bt) > 1 else bin_days
        win = max(11, int(round(window / step))) | 1

        if len(bf) > win:
            trend = median_filter(bf, size=win, mode="nearest")
            good = trend > 0
            bt, bf, trend = bt[good], bf[good], trend[good]
            if len(bt) < 5:
                continue
            bt_all.append(bt)
            bf_all.append(bf / trend)

            raw = np.interp(tc, bt, trend)
            good = raw > 0
            rt_all.append(tc[good])
            rf_all.append(fc[good] / raw[good])
        else:
            med = np.median(bf)
            if med <= 0:
                continue
            bt_all.append(bt)
            bf_all.append(bf / med)
            rt_all.append(tc)
            rf_all.append(fc / med)

    if not bt_all:
        e = np.array([], dtype=np.float64)
        return e, e, e, e

    return (np.concatenate(bt_all), np.concatenate(bf_all),
            np.concatenate(rt_all), np.concatenate(rf_all))


def run_tls(t, f, p0, pmax, bls):
    # only search +-3% around the BLS peak, full TLS is way too slow
    lo = max(0.5, p0 * 0.97)
    hi = min(pmax, p0 * 1.03)
    if hi <= lo * 1.001:
        return None

    model = TLS(t, f, verbose=False)
    try:
        res = model.power(
            period_min=lo, period_max=hi,
            R_star=0.4, R_star_min=0.1, R_star_max=0.7,
            M_star=0.4, M_star_min=0.1, M_star_max=0.7,
            n_transits_min=2,
            oversampling_factor=3,
            use_threads=TLS_THREADS,
            show_progress_bar=False,
        )
    except ValueError:
        return None

    if not np.isfinite(res.snr) or not np.isfinite(res.depth):
        return None

    depth = 1.0 - float(res.depth)   # TLS gives flux at bottom, not depth!!
    snr = float(res.snr)
    P = float(res.period)
    dur = float(res.duration)
    t0 = float(res.T0)

    if getattr(res, "distinct_transit_count", 0) < 3:
        return None
    if snr < TLS_SNR or depth <= 0.00015 or depth > 0.035:
        return None

    oe = float(res.odd_even_mismatch) if np.isfinite(res.odd_even_mismatch) else 0.0
    if oe > 3.0:
        return None

    # secondary eclipse = probably a binary
    sec = bls.compute_stats(P, dur, t0 + 0.5 * P)
    if float(sec["depth"][0]) > 0.4 * depth:
        return None

    return {"period_days": round(P, 6), "duration_hours": round(dur * 24.0, 3),
            "depth_ppm": round(depth * 1e6, 1), "snr": round(snr, 2)}


def search(t, f, tic=""):
    tb, fb, tr, fr = detrend(t, f)
    if len(tb) < 100:
        return None

    base = tb[-1] - tb[0]
    pmin = 0.5
    pmax = min(20.0, base / 2.2)
    if pmax <= 0.6:
        return None

    durs = np.geomspace(0.03, 0.18, 6)   # m dwarf range

    # fine enough that phase drift stays under half the shortest duration
    dlnp = 0.5 * durs[0] / base
    n = max(2000, int(np.ceil(np.log(pmax / pmin) / dlnp)))

    # pass the noise or every snr comes out ~0
    noise = 1.4826 * np.median(np.abs(fb - np.median(fb))) + 1e-6
    bls = BoxLeastSquares(tb, fb, noise)
    pg = bls.power(np.geomspace(pmin, pmax, n), durs)
    best = float(pg.period[int(np.argmax(pg.power))])

    # zoom in on the peak
    half = 2.0 * dlnp
    fine = np.geomspace(max(pmin, best * np.exp(-half)), min(pmax, best * np.exp(half)), 200)
    pg2 = bls.power(fine, durs)
    k = int(np.argmax(pg2.power))
    P = float(pg2.period[k])
    dur = float(pg2.duration[k])
    t0 = float(pg2.transit_time[k])

    st = bls.compute_stats(P, dur, t0)
    depth = float(st["depth"][0])
    err = float(st["depth"][1]) if st["depth"][1] > 0 else 1e-6
    snr = depth / err

    cut = BLS_SNR if HAS_TLS else TLS_SNR
    if snr < cut or depth <= 0.00015 or depth > 0.035:
        return None

    odd = float(st["depth_odd"][0])
    even = float(st["depth_even"][0])
    if odd > 0 and even > 0:
        if max(odd, even) / min(odd, even) > (1.8 if HAS_TLS else 1.6):
            return None

    sec = bls.compute_stats(P, dur, t0 + 0.5 * P)
    if float(sec["depth"][0]) > 0.4 * depth:
        return None

    # too long to be a transit -> junk
    if dur * 24.0 > 17.0 * (P / 365.0) ** (1.0 / 3.0):
        return None

    # wobble outside the dip = spots / contact binary
    ph = ((tb - t0 + 0.5 * P) % P) / P - 0.5
    oot = np.abs(ph * P) > 1.5 * dur
    bins = np.floor((ph[oot] + 0.5) * 24).astype(int)
    meds = [np.median(fb[oot][bins == b]) for b in np.unique(bins) if np.sum(bins == b) >= 5]
    if len(meds) >= 8 and np.std(meds) > 0.2 * depth:
        return None

    if HAS_TLS:
        print("[%s] TIC %s: Stage 1 BLS hit (P=%.4fd, SNR=%.1f) -> confirming with TLS..." % (NAME, tic, P, snr), flush=True)
        return run_tls(tr, fr, P, pmax, bls)

    return {"period_days": round(P, 6), "duration_hours": round(dur * 24.0, 3),
            "depth_ppm": round(depth * 1e6, 1), "snr": round(float(snr), 2)}


def heartbeat():
    try:
        with psycopg2.connect(DB_URI, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO workers (worker_name, last_seen) VALUES (%s, NOW()) "
                    "ON CONFLICT (worker_name) DO UPDATE SET last_seen = NOW();",
                    (NAME,))
    except Exception:
        pass   # not worth crashing over


def main():
    mode = "Geometric BLS + Stage 2 TLS (%d threads)" % TLS_THREADS if HAS_TLS else "Geometric BLS only"
    print("[%s] Starting PC Exoplanet Worker [%s | %d download threads]..." % (NAME, mode, DL_WORKERS))

    known = known_tics()
    print("[%s] Will skip %d stars with known planets or TOIs" % (NAME, len(known)))

    with ThreadPoolExecutor(max_workers=DL_WORKERS) as pool:
        while True:
            try:
                heartbeat()
                batch = claim_batch()
                if not batch:
                    print("[%s] Queue empty or waiting for targets. Sleeping 30s..." % NAME)
                    time.sleep(30)
                    continue

                for tic, nsectors, tmag, fits_urls in batch:
                    if tic in known:
                        save_result(tic, None, 0)
                        continue
                    start = time.time()
                    urls = [u.strip() for u in fits_urls.split(",") if u.strip()]
                    n = min(len(one_per_sector(urls)), MAX_SEC)
                    print("[%s] Fetching TIC %s (%d/%s sectors in parallel)..." % (NAME, tic, n, nsectors), flush=True)
                    try:
                        a = time.time()
                        t, f, got = get_lc(pool, urls, tic)
                        dl = time.time() - a
                        if t is None:
                            mark_error(tic)
                            continue

                        a = time.time()
                        hit = search(t, f, tic)
                        srch = time.time() - a

                        save_result(tic, hit, got)
                        if hit:
                            print("*** CANDIDATE HIT *** TIC %s | P=%sd | Depth=%sppm | SNR=%s" % (tic, hit["period_days"], hit["depth_ppm"], hit["snr"]))
                        print("[%s] Scanned TIC %s (%d sectors) in %.1fs (dl=%.1fs, search=%.1fs)"
                              % (NAME, tic, got, time.time() - start, dl, srch), flush=True)

                    except Exception as e:
                        try:
                            mark_error(tic)
                        except Exception:
                            pass
                        print("[%s] Error on TIC %s: %s" % (NAME, tic, e))

            except Exception as e:
                print("[%s] DB/Network loop error: %s. Retrying in 15s..." % (NAME, e))
                time.sleep(15)


if __name__ == "__main__":
    main()