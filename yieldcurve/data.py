"""The zero-coupon yield curve of Russian government bonds and the key rate, both from cbr.ru.

The data is not stored in this repository. Download it into data/ with

    python -m yieldcurve.data
"""

import re
import ssl
import time
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

SITE = "https://www.cbr.ru/hd_base/"
DATA = Path(__file__).resolve().parent.parent / "data"
YEARS = range(2014, 2027)
LAST = "24.12.2026"
MATURITIES = [0.25, 0.5, 0.75, 1, 2, 3, 5, 7, 10, 15, 20, 30]  # years, the columns of the table of the bank
PAUSE = 1.0  # seconds between two requests


def page(path, name, start, end):
    """One page of the site for a range of dates. The answer is kept in data/raw/<name>.html and reused."""
    cache = DATA / "raw" / f"{name}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    url = f"{SITE}{path}/?UniDbQuery.Posted=True&UniDbQuery.From={start}&UniDbQuery.To={end}"
    # The site answers 403 to the default Python client
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=120, context=context) as response:
        html = response.read().decode("utf-8")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(html, encoding="utf-8")
    time.sleep(PAUSE)
    return html


def table(html, columns):
    """Rows of an HTML table that start with a date, as a frame. Numbers come with a decimal comma."""
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", html, flags=re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        cells = [re.sub(r"<[^>]+>", "", cell).strip() for cell in cells]
        if len(cells) == len(columns) and re.fullmatch(r"\d\d\.\d\d\.\d{4}", cells[0]):
            rows.append(cells)
    frame = pd.DataFrame(rows, columns=columns)
    frame["date"] = pd.to_datetime(frame["date"], format="%d.%m.%Y")
    for column in columns[1:]:
        frame[column] = frame[column].str.replace(",", ".").str.replace("\xa0", "").astype(float)
    return frame.sort_values("date").reset_index(drop=True)


def download():
    columns = ["date"] + [str(maturity) for maturity in MATURITIES]
    years = []
    for year in YEARS:
        end = LAST if year == YEARS[-1] else f"31.12.{year}"
        years.append(table(page("zcyc_params", f"zcyc_{year}", f"01.01.{year}", end), columns))
    pd.concat(years, ignore_index=True).to_csv(DATA / "curve.csv", index=False)
    # from December, so that the first trading days of January 2014 get the rate that was in force
    key = table(page("KeyRate", "key_rate", f"01.12.{YEARS[0] - 1}", LAST), ["date", "key"])
    key.to_csv(DATA / "key_rate.csv", index=False)
    for name in ["curve", "key_rate"]:
        print(f"data/{name}.csv  {len(pd.read_csv(DATA / f'{name}.csv'))} rows")


def load():
    """One row per trading day: the date, the yield at the 12 maturities, the key rate of that day."""
    if not (DATA / "curve.csv").exists():
        raise FileNotFoundError(f"{DATA} is empty, run: python -m yieldcurve.data")
    curve = pd.read_csv(DATA / "curve.csv", parse_dates=["date"])
    key = pd.read_csv(DATA / "key_rate.csv", parse_dates=["date"])
    return pd.merge_asof(curve, key, on="date")


if __name__ == "__main__":
    download()
