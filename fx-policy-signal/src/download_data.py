"""Optional: re-download the raw data (prices, VIX, policy rates, statements).

The repository already contains a frozen copy in data/raw/, so this step is NOT needed
to reproduce the manuscript. Run it only to refresh or verify the raw data:
    python -m src.download_data
Downloads are cut at config.END so the sample stays identical.
"""
import io
import re
import time

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src import config

HEADERS = {"User-Agent": "Mozilla/5.0 (student research project, IE University)"}
FED, ECB = "https://www.federalreserve.gov", "https://www.ecb.europa.eu"
QA_START = re.compile(r"(take your questions|at your disposal for questions|now open .* questions)", re.I)


def _get(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    time.sleep(1.0)
    return r.text


def download_markets() -> None:
    end_excl = (pd.Timestamp(config.END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for ticker, name, col in [("EURUSD=X", "eurusd_daily.csv", None), ("^VIX", "vix_daily.csv", "vix")]:
        df = yf.download(ticker, start=config.START, end=end_excl, progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        if col is None:
            df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower).dropna()
        else:
            df = df[["Close"]].rename(columns={"Close": col}).dropna()
        df.to_csv(config.RAW / name)
    rates = []
    for sid in ["DFEDTARU", "ECBDFR"]:   # Fed funds target upper bound, ECB deposit facility rate
        txt = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30).text
        d = pd.read_csv(io.StringIO(txt), na_values=".")
        d.columns = ["date", sid]
        d["date"] = pd.to_datetime(d["date"])
        rates.append(d.set_index("date")[sid])
    r = pd.concat(rates, axis=1)
    r[(r.index >= "2018-01-01") & (r.index <= config.END)].to_csv(config.RAW / "policy_rates_daily.csv")


def _fed_statements() -> dict:
    pattern = r"/newsevents/pressreleases/monetary(\d{8})a\.htm"
    end_year = pd.Timestamp(config.END).year
    dates = set(re.findall(pattern, _get(f"{FED}/monetarypolicy/fomccalendars.htm")))
    for year in range(config.STATEMENT_START_YEAR, end_year + 1):
        if str(year) not in {d[:4] for d in dates}:
            dates |= set(re.findall(pattern, _get(f"{FED}/monetarypolicy/fomchistorical{year}.htm")))
    return {d: f"{FED}/newsevents/pressreleases/monetary{d}a.htm" for d in dates}


def _fed_text(url: str) -> str:
    article = BeautifulSoup(_get(url), "html.parser").select_one("#article")
    body = [d for d in article.find_all("div", recursive=False)
            if "col-sm-8" in d.get("class", []) and "heading" not in d.get("class", [])][0]
    paras = [p.get_text(" ", strip=True) for p in body.find_all("p")]
    return "\n\n".join(p for p in paras if p and not p.startswith(("For media inquiries", "Implementation Note")))


def _ecb_statements() -> dict:
    out = {}
    for year in range(config.STATEMENT_START_YEAR, pd.Timestamp(config.END).year + 1):
        html = _get(f"{ECB}/press/press_conference/monetary-policy-statement/{year}/html/index_include.en.html")
        for path in re.findall(r'href="(/press/press_conference/monetary-policy-statement/\d{4}/html/ecb\.is\d{6}[^"]*\.en\.html)"', html):
            out["20" + re.search(r"ecb\.is(\d{6})", path).group(1)] = ECB + path
    return out


def _ecb_text(url: str) -> str:
    section = BeautifulSoup(_get(url), "html.parser").select_one("main div.section")
    kept = []
    for p in (p.get_text(" ", strip=True) for p in section.find_all("p")):
        kept.append(p)
        if QA_START.search(p):   # keep the introductory statement, drop the press-conference Q&A
            break
    return "\n\n".join(x for x in kept if x)


def download_statements() -> None:
    rows = []
    for bank, listing, reader in [("fed", _fed_statements, _fed_text), ("ecb", _ecb_statements, _ecb_text)]:
        for d, url in sorted(listing().items()):
            date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
            if not (str(config.STATEMENT_START_YEAR) <= date <= config.END):
                continue
            text = reader(url)
            rows.append({"bank": bank, "date": date, "words": len(text.split()), "url": url, "text": text})
    pd.DataFrame(rows).sort_values(["date", "bank"]).to_csv(config.STATEMENTS_FILE, index=False)


if __name__ == "__main__":
    download_markets()
    download_statements()
    print("raw data refreshed up to", config.END)
