#!/usr/bin/env python3
"""
S&P 500 Analyzer: incremental data update script

Fetches new S&P 500 price data, total return data and CPI data,
appends to the existing JSON files, and rebuilds the combined HTML.

Data sources:
  - S&P 500 prices (^GSPC): Yahoo Finance via yfinance
  - S&P 500 total return (^SP500TR): Yahoo Finance via yfinance
  - CPI for all urban consumers, seasonally adjusted:
      Bureau of Labor Statistics public API (series CUSR0000SA0), no key needed,
      or FRED (series CPIAUCSL, the same numbers) when a FRED API key is given

Usage:
  python scripts/update_data.py                  # normal run
  python scripts/update_data.py --assemble-only  # only rebuild the HTML from the data files
  python scripts/update_data.py --fred-key XXXX  # use FRED for CPI (or set FRED_API_KEY)
  python scripts/update_data.py --bls-key XXXX   # optional BLS key (or set BLS_API_KEY)

Exit codes:
  0   new data was saved
  10  nothing new (not an error)
  3   the run finished and saved what it could, but something needs attention
      (a source failed when it mattered, the two series do not have the same days,
      or prices or CPI have fallen behind)
  1   the script crashed
  (Python itself exits with 2 for a bad option or a script it cannot open,
  which is why "nothing new" is not 2.)
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
PARTS_DIR = REPO_ROOT / "parts"
OUTPUT_FILE = REPO_ROOT / "sp500-analyzer.html"

PRICE_FILE = DATA_DIR / "sp500_price.json"
TR_FILE = DATA_DIR / "sp500_tr.json"
CPI_FILE = DATA_DIR / "cpi.json"

PART1_FILE = PARTS_DIR / "part1.html"
PART2_FILE = PARTS_DIR / "part2.html"

# The "mid" fragments that go between data sections
MID1 = ';\n// === EMBEDDED TOTAL RETURN DATA: [epochDays, trValue] ===\nvar RAW_TR_DATA ='
MID2 = ';\n// === EMBEDDED CPI DATA: {"YYYY-MM": cpiValue, ...} ===\nvar RAW_CPI_DATA ='

# Epoch day 0 = 1970-01-01
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

EXIT_NEW_DATA = 0
EXIT_NOTHING_NEW = 10
EXIT_NEEDS_ATTENTION = 3

# Every stored total return value from 1988-01-04 on is Yahoo's ^SP500TR close, rounded to
# cents, times this fixed number, rounded to cents again (see scaled_tr below). The number
# is what joins the real index to the pre-1988 estimate. New days must be made the same
# way. Do not work the number out again from recent data: doing that is how the series
# once picked up small jumps.
TR_SCALE = 69.885300367

# Before new total return days are added, the days already stored are compared with
# Yahoo. They normally agree to the cent. A gap above this means the stored series or
# Yahoo's history has changed, and nothing is added.
TR_CHECK_TOLERANCE = 1e-5  # 0.001%

# The run reports a problem when CPI data is more than this many months behind prices...
CPI_MAX_LAG_MONTHS = 3
# ...and when the newest stored price is more than this many days old. (The longest
# ordinary gap is 4 days: a Tuesday run after a Monday holiday.)
PRICE_MAX_AGE_DAYS = 4

# Each run looks this many days back as well as forward, so a day Yahoo lacked on one run
# is still added when a later run finds it.
RECHECK_DAYS = 10

# Things a person should look at. The run carries on, saves what it can, and exits with code 3.
PROBLEMS = []


def problem(message):
    PROBLEMS.append(message)
    print(f"PROBLEM: {message}")


def scaled_tr(close):
    """A stored total return value made from one of Yahoo's ^SP500TR closes."""
    return round(round(close, 2) * TR_SCALE, 2)


def date_to_epoch_days(dt):
    """Convert a datetime to epoch days (integer)."""
    if hasattr(dt, 'tzinfo') and dt.tzinfo is not None:
        delta = dt - EPOCH
    else:
        delta = dt - EPOCH.replace(tzinfo=None)
    return int(delta.days)


def epoch_days_to_date(ed):
    """Convert epoch days to a datetime."""
    return EPOCH + timedelta(days=ed)


def new_york_today():
    """Today's date on the market's calendar (New York)."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        # No time zone data on this machine. New York is 4 or 5 hours behind UTC;
        # 5 is the safe side (the day changes an hour late at worst).
        return (datetime.now(timezone.utc) - timedelta(hours=5)).date()


def date_to_epoch_day_number(d):
    """Convert a date to epoch days (integer)."""
    return (d - EPOCH.date()).days


# ---------------------------------------------------------------------------
# Load existing data
# ---------------------------------------------------------------------------
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    """Save JSON compactly (no spaces, matching the original format)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def yahoo_daily_closes(symbol, start, end):
    """
    Daily closes for a Yahoo symbol as {epoch day: close}, from `start` up to but not
    including `end` (both dates).

    When Yahoo has nothing, or fails quietly (yfinance swallows most errors and hands
    back an empty table), the result is empty. It can also raise, for example when
    Yahoo is rate limiting.
    """
    try:
        import yfinance as yf
    except ImportError:
        print("ERROR: yfinance not installed. Run: pip install yfinance")
        sys.exit(1)

    hist = yf.Ticker(symbol).history(start=start.isoformat(), end=end.isoformat(), auto_adjust=True)
    end_day = date_to_epoch_day_number(end)
    closes = {}
    for idx, row in hist.iterrows():
        close = float(row["Close"])
        if close != close or close <= 0:  # NaN or nonsense
            continue
        ed = date_to_epoch_days(idx.to_pydatetime())
        if ed < end_day:
            closes[ed] = close
    return closes


# ---------------------------------------------------------------------------
# Fetch S&P 500 price data from Yahoo Finance
# ---------------------------------------------------------------------------
def fetch_new_prices(existing_prices):
    """
    Fetch S&P 500 daily closes the file does not have yet: days after the last stored
    one, and any day in the last RECHECK_DAYS that Yahoo has and the file lacks.
    Today's bar (New York time) is never stored: while the market is open it is
    not a close yet. Stored days are never changed.
    """
    last_epoch_day = existing_prices[-1][0]
    today = new_york_today()
    start = epoch_days_to_date(last_epoch_day - RECHECK_DAYS).date()

    print(f"Fetching ^GSPC prices from {start} up to, not including, {today}...")
    try:
        closes = yahoo_daily_closes("^GSPC", start, today)
    except Exception as e:
        problem(f"Could not fetch prices (^GSPC) from Yahoo Finance: {e}")
        return []

    stored = {entry[0] for entry in existing_prices[-40:]}
    new_entries = [[ed, round(closes[ed], 2)] for ed in sorted(closes) if ed not in stored]
    if not new_entries:
        print("No new price data available.")
        return []

    earlier = sum(1 for entry in new_entries if entry[0] < last_epoch_day)
    print(f"  Got {len(new_entries)} new price entries" + (f" ({earlier} of them earlier days that were missing)." if earlier else "."))
    return new_entries


# ---------------------------------------------------------------------------
# Fetch S&P 500 Total Return data from Yahoo Finance
# ---------------------------------------------------------------------------
def fetch_new_tr(existing_tr):
    """
    Fetch ^SP500TR closes the file does not have yet (days after the last stored one, and
    any day in the last RECHECK_DAYS that Yahoo has and the file lacks), up to yesterday
    (New York time), and scale them (see scaled_tr).

    Before anything is added, the days already stored are checked against Yahoo the
    same way. If they do not agree, nothing is added and the run reports it, so a bad
    stretch cannot be built on. If that ever happens: compare the last entries of
    data/sp500_tr.json with scaled_tr(Yahoo's close) for the same days, find out which
    side changed, and correct the stored entries by hand. The check then passes again.
    """
    last_epoch_day = existing_tr[-1][0]
    today = new_york_today()
    # Going back also gives stored days to check, even after a holiday week.
    start = epoch_days_to_date(last_epoch_day - RECHECK_DAYS).date()

    print(f"Fetching ^SP500TR from {start} up to, not including, {today}...")
    try:
        closes = yahoo_daily_closes("^SP500TR", start, today)
    except Exception as e:
        problem(f"Could not fetch total return data (^SP500TR) from Yahoo Finance: {e}")
        return []

    stored_days = {entry[0] for entry in existing_tr[-40:]}
    new_days = sorted(ed for ed in closes if ed not in stored_days)
    if not new_days:
        print("No new TR data available.")
        return []

    # Check the stored days against Yahoo.
    checked = 0
    worst_gap = 0.0
    worst_day = None
    for entry in existing_tr[-20:]:
        ed, stored = entry[0], entry[1]
        if ed in closes:
            checked += 1
            gap = abs(stored / scaled_tr(closes[ed]) - 1)
            if gap > worst_gap:
                worst_gap, worst_day = gap, ed

    if checked == 0:
        problem("Total return data was not updated: Yahoo returned none of the days "
                "already stored, so the new days could not be checked.")
        return []
    if worst_gap > TR_CHECK_TOLERANCE:
        problem("Total return data was not updated: the stored value for "
                f"{epoch_days_to_date(worst_day).strftime('%Y-%m-%d')} is {worst_gap * 100:.4f}% away from "
                "what Yahoo's close gives now. The stored series or Yahoo's history has changed.")
        return []
    print(f"  TR check: {checked} stored days agree with Yahoo (largest gap {worst_gap * 100:.5f}%)")

    new_entries = [[ed, scaled_tr(closes[ed])] for ed in new_days]
    earlier = sum(1 for ed in new_days if ed < last_epoch_day)
    print(f"  Got {len(new_entries)} new TR entries" + (f" ({earlier} of them earlier days that were missing)." if earlier else "."))
    return new_entries


# ---------------------------------------------------------------------------
# Fetch CPI data
# ---------------------------------------------------------------------------
def cpi_observation(year, month, value):
    """One ("YYYY-MM", value) pair, or None when any part is not what it should be."""
    try:
        year, month, val = int(str(year)), int(str(month)), float(value)
    except (TypeError, ValueError):
        return None  # sources write "." or "-" for a month with no figure
    if not (1900 <= year <= 2200 and 1 <= month <= 12 and math.isfinite(val) and 1 < val < 100000):
        return None
    return (f"{year:04d}-{month:02d}", val)


def fetch_cpi_fred(fred_api_key):
    """CPIAUCSL from FRED as a list of ("YYYY-MM", value), or None if it could not be fetched."""
    import urllib.request

    url = (
        f"https://api.stlouisfed.org/fred/series/observations"
        f"?series_id=CPIAUCSL&api_key={fred_api_key}"
        f"&file_type=json&observation_start=1928-01-01"
    )

    print("Fetching CPI data from FRED...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SP500Analyzer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data["observations"]
        observations = []
        for row in rows:
            date_str = str(row.get("date", ""))  # "YYYY-MM-DD"
            obs = cpi_observation(date_str[:4], date_str[5:7], row.get("value"))
            if obs:
                observations.append(obs)
    except Exception as e:
        # Only the kind of error is printed: the request address holds the key.
        print(f"WARNING: Failed to fetch CPI from FRED: {type(e).__name__}")
        return None

    if not observations:
        print("WARNING: FRED returned no CPI observations.")
        return None
    return observations


def fetch_cpi_bls(bls_api_key=""):
    """
    CPI-U, all items, seasonally adjusted (BLS series CUSR0000SA0, the series FRED calls
    CPIAUCSL) for the last 10 years, as a list of ("YYYY-MM", value), or None if it could
    not be fetched. Works without a key. BLS revises about the last 5 years of this series
    once a year, which is why more than the newest months are fetched.
    """
    import urllib.request

    this_year = new_york_today().year
    payload = {"seriesid": ["CUSR0000SA0"], "startyear": str(this_year - 9), "endyear": str(this_year)}
    if bls_api_key:
        url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
        payload["registrationkey"] = bls_api_key
    else:
        url = "https://api.bls.gov/publicAPI/v1/timeseries/data/"

    print("Fetching CPI data from the Bureau of Labor Statistics...")
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "SP500Analyzer/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        status = str(data.get("status"))
        if status != "REQUEST_SUCCEEDED":
            # BLS repeats a rejected key in its message, so the message is not printed as is.
            message = str(data.get("message"))
            if bls_api_key:
                message = message.replace(bls_api_key, "***")
            print(f"WARNING: BLS did not return CPI data: {status} {message}")
            return None
        observations = []
        for row in data["Results"]["series"][0]["data"]:
            period = str(row.get("period", ""))  # "M01" .. "M12"; "M13" is an annual average
            if len(period) == 3 and period[0] == "M":
                obs = cpi_observation(row.get("year"), period[1:], row.get("value"))
                if obs:
                    observations.append(obs)
    except Exception as e:
        # Covers no answer at all and an answer in a shape this script does not expect.
        print(f"WARNING: Failed to fetch CPI from BLS: {type(e).__name__}")
        return None

    if not observations:
        print("WARNING: BLS returned no CPI observations.")
        return None
    return observations


def fetch_cpi(existing_cpi, fred_api_key="", bls_api_key=""):
    """
    Fetch CPI and merge it into the stored months. FRED is used when a key is given,
    BLS otherwise (and as the fallback if FRED fails).
    Returns (cpi, changed, answered): `answered` is False when no source gave usable data.
    """
    observations = None
    if fred_api_key:
        observations = fetch_cpi_fred(fred_api_key)
    if observations is None:
        observations = fetch_cpi_bls(bls_api_key)
    if observations is None:
        print("WARNING: No CPI source answered. Keeping the stored CPI data.")
        return existing_cpi, False, False

    new_cpi = dict(existing_cpi)  # copy existing
    added = 0
    for key, value in observations:
        val = round(value, 3)
        if key not in new_cpi or new_cpi[key] != val:
            new_cpi[key] = val
            added += 1

    print(f"  CPI: {len(new_cpi)} total months ({added} new/updated entries), newest {max(new_cpi)}.")
    return new_cpi, added > 0, True


# ---------------------------------------------------------------------------
# Checks on the result
# ---------------------------------------------------------------------------
def check_result(price_data, tr_data, cpi_data, cpi_answered):
    """Report anything that means the data needs a person to look at it."""
    today = new_york_today()
    last_price_date = epoch_days_to_date(price_data[-1][0]).date()

    # Prices: the newest stored day should be recent.
    age_days = (today - last_price_date).days
    if age_days > PRICE_MAX_AGE_DAYS:
        problem(f"Prices end on {last_price_date}, {age_days} days ago. Yahoo returned nothing newer.")

    # The two series should have exactly the same days.
    price_days = {e[0] for e in price_data}
    tr_days = {e[0] for e in tr_data}
    if price_days != tr_days:
        def listed(days):
            days = sorted(days)
            text = ", ".join(epoch_days_to_date(d).strftime("%Y-%m-%d") for d in days[-10:])
            return text if len(days) <= 10 else f"{len(days)} days, the latest {text}"
        parts = []
        if price_days - tr_days:
            parts.append(f"only in prices: {listed(price_days - tr_days)}")
        if tr_days - price_days:
            parts.append(f"only in total return: {listed(tr_days - price_days)}")
        problem("The price and total return series do not have the same days (" + "; ".join(parts) + "). "
                f"A day Yahoo lacked is looked for again for {RECHECK_DAYS} days. After that it has to be "
                "added to the data file by hand.")

    # CPI: comes out around the 10th to 15th of the following month.
    newest_cpi = max(cpi_data)  # "YYYY-MM"
    cpi_year, cpi_month = int(newest_cpi[:4]), int(newest_cpi[5:7])
    months_behind_today = (today.year - cpi_year) * 12 + (today.month - cpi_month)
    months_behind_prices = (last_price_date.year - cpi_year) * 12 + (last_price_date.month - cpi_month)
    expected_behind = 1 if today.day >= 16 else 2
    if not cpi_answered and months_behind_today > expected_behind:
        problem(f"No CPI source answered, and CPI data ends at {newest_cpi}. A newer month should be out by now.")
    elif months_behind_prices > CPI_MAX_LAG_MONTHS:
        problem(f"CPI data ends at {newest_cpi}, {months_behind_prices} months behind the prices. "
                "Inflation-adjusted results leave out scenarios that end after it.")


def report_problems():
    """Print the problems and, on GitHub Actions, put them on the run's summary page."""
    print(f"\n{len(PROBLEMS)} thing(s) need attention:")
    for p in PROBLEMS:
        print(f"  - {p}")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write("### The data update needs attention\n\n")
                for p in PROBLEMS:
                    f.write(f"- {p}\n")
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Assemble the HTML
# ---------------------------------------------------------------------------
def assemble_html(price_data, tr_data, cpi_data):
    """Combine parts + data into the final HTML file."""
    part1 = PART1_FILE.read_text(encoding="utf-8")
    part2 = PART2_FILE.read_text(encoding="utf-8")

    price_json = json.dumps(price_data, separators=(",", ":"))
    tr_json = json.dumps(tr_data, separators=(",", ":"))
    cpi_json = json.dumps(cpi_data, separators=(",", ":"))

    combined = part1 + price_json + MID1 + tr_json + MID2 + cpi_json + part2

    # newline="\n": the same bytes on every machine (Windows would otherwise write CRLF).
    OUTPUT_FILE.write_text(combined, encoding="utf-8", newline="\n")
    size_kb = OUTPUT_FILE.stat().st_size / 1024
    print(f"Assembled {OUTPUT_FILE.name}: {size_kb:.0f} KB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Update S&P 500 Analyzer data")
    parser.add_argument("--fred-key", default=os.environ.get("FRED_API_KEY", ""),
                        help="FRED API key for CPI (defaults to FRED_API_KEY env var; without one, BLS is used)")
    parser.add_argument("--bls-key", default=os.environ.get("BLS_API_KEY", ""),
                        help="optional BLS API key for CPI (defaults to BLS_API_KEY env var; BLS also works without one)")
    parser.add_argument("--assemble-only", action="store_true",
                        help="Just rebuild HTML from existing data files (no fetching)")
    args = parser.parse_args()

    # Load existing data
    print("Loading existing data...")
    price_data = load_json(PRICE_FILE)
    tr_data = load_json(TR_FILE)
    cpi_data = load_json(CPI_FILE)

    print(f"  Prices: {len(price_data)} entries, last epoch day: {price_data[-1][0]}")
    print(f"  TR: {len(tr_data)} entries, last epoch day: {tr_data[-1][0]}")
    print(f"  CPI: {len(cpi_data)} months")

    data_changed = False

    if not args.assemble_only:
        # --- Fetch new price data ---
        new_prices = fetch_new_prices(price_data)
        if new_prices:
            price_data.extend(new_prices)
            price_data.sort(key=lambda entry: entry[0])  # an added day can be earlier than the last one
            save_json(PRICE_FILE, price_data)
            print(f"  Updated {PRICE_FILE.name}: {len(price_data)} total entries")
            data_changed = True

        # --- Fetch new TR data ---
        new_tr = fetch_new_tr(tr_data)
        if new_tr:
            tr_data.extend(new_tr)
            tr_data.sort(key=lambda entry: entry[0])
            save_json(TR_FILE, tr_data)
            print(f"  Updated {TR_FILE.name}: {len(tr_data)} total entries")
            data_changed = True

        # --- Fetch CPI data ---
        cpi_data, cpi_changed, cpi_answered = fetch_cpi(cpi_data, args.fred_key, args.bls_key)
        if cpi_changed:
            # Sort CPI by key for consistent output
            sorted_cpi = dict(sorted(cpi_data.items()))
            save_json(CPI_FILE, sorted_cpi)
            cpi_data = sorted_cpi
            print(f"  Updated {CPI_FILE.name}: {len(cpi_data)} months")
            data_changed = True

        check_result(price_data, tr_data, cpi_data, cpi_answered)

    # --- Assemble HTML ---
    print("\nAssembling HTML...")
    assemble_html(price_data, tr_data, cpi_data)

    if data_changed:
        print("\nData was updated. New data has been saved.")
    elif args.assemble_only:
        print("\nHTML reassembled from existing data.")
    elif PROBLEMS:
        print("\nNo new data was added.")
    else:
        print("\nNo new data found. Everything is up to date.")

    if PROBLEMS:
        report_problems()
        return EXIT_NEEDS_ATTENTION

    return EXIT_NEW_DATA if data_changed else EXIT_NOTHING_NEW


if __name__ == "__main__":
    sys.exit(main())
