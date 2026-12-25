"""Finds and downloads the latest annual report of any company that files with the SEC.

US companies file 10-K. Foreign companies listed in the US (Turkcell, SAP, Toyota,
Alibaba, Spotify ...) file 20-F or 40-F; both are supported.
"""
from __future__ import annotations

import html
import os
import re
import time

import httpx

ANNUAL_FORMS = ("10-K", "20-F", "40-F")
_MAP: dict = {"at": 0.0, "by_ticker": {}}


class FilingError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _headers() -> dict:
    # The SEC asks automated clients to identify themselves with a reachable contact.
    contact = os.getenv("SEC_CONTACT_EMAIL", "").strip() or "contact-not-configured"
    return {"User-Agent": f"InertiaQuant/4.0 {contact}", "Accept-Encoding": "gzip, deflate"}


def _get(url: str, timeout: float = 25.0) -> httpx.Response:
    for attempt in range(3):
        try:
            r = httpx.get(url, headers=_headers(), timeout=timeout, follow_redirects=True)
        except httpx.HTTPError as e:
            if attempt == 2:
                raise FilingError("sec_down", "SEC EDGAR could not be reached.") from e
            time.sleep(1 + attempt)
            continue
        if r.status_code in (403, 429, 503) and attempt < 2:
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise FilingError("sec_refused", f"SEC EDGAR answered with status {r.status_code}.")
        return r
    raise FilingError("sec_down", "SEC EDGAR could not be reached.")


def companies() -> dict[str, tuple[int, str]]:
    """Ticker -> (CIK, company name) for every listed SEC filer. Cached for a day."""
    if time.time() - _MAP["at"] > 86400 or not _MAP["by_ticker"]:
        rows = _get("https://www.sec.gov/files/company_tickers.json").json().values()
        _MAP["by_ticker"] = {r["ticker"].upper(): (int(r["cik_str"]), r["title"]) for r in rows}
        _MAP["at"] = time.time()
    return _MAP["by_ticker"]


def find_company(ticker: str) -> tuple[str, int, str]:
    t = ticker.strip().upper().replace(".", "-")
    book = companies()
    if t not in book:
        raise FilingError("not_sec_filer", f"{t} does not file annual reports with the SEC.")
    return t, *book[t]


def search_companies(q: str, limit: int = 8) -> list[dict]:
    q = q.strip().upper()
    if not q:
        return []
    scored = []
    for t, (_, name) in companies().items():
        up = name.upper()
        rank = 0 if t == q else 1 if t.startswith(q) else 2 if up.startswith(q) else 3 if q in up else None
        if rank is not None:
            scored.append((rank, len(t), t, name))
    return [{"ticker": t, "name": n} for _, _, t, n in sorted(scored)[:limit]]


_BLOCK = re.compile(r"</(?:p|div|tr|table|h[1-6]|li|ul|ol)\s*>|<br\s*/?>", re.I)


def html_to_text(raw: str) -> str:
    """Readable text: hidden XBRL data removed, block elements on their own lines, table cells split by |."""
    raw = re.sub(r"<(ix:header|script|style)\b.*?</\1\s*>", " ", raw, flags=re.I | re.S)
    raw = re.sub(r"<!--.*?-->", " ", raw, flags=re.S)
    raw = re.sub(r"[\r\n\t]+", " ", raw)
    raw = re.sub(r"</t[dh]\s*>", " | ", raw, flags=re.I)
    raw = _BLOCK.sub("\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", "", raw)).replace("\u00a0", " ").replace("\u200b", "")
    lines = []
    for ln in text.split("\n"):
        ln = re.sub(r"\s+", " ", ln)
        ln = re.sub(r"(?:\s*\|\s*)+", " | ", ln).strip(" |")
        ln = re.sub(r"([$€£¥(])\s*\|\s*", r"\1", ln)
        ln = re.sub(r"\s*\|\s*(\)?%|\))", r"\1", ln)
        if ln and not re.fullmatch(r"\d{1,3}|Table of Contents", ln, flags=re.I):
            lines.append(ln)
    return "\n".join(lines)


def _annual(ticker: str, count: int) -> list[dict]:
    t, cik, name = find_company(ticker)
    recent = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    out: list[dict] = []
    for i, form in enumerate(recent["form"]):
        if form in ANNUAL_FORMS and recent["primaryDocument"][i] and (not out or form == out[0]["form_type"]):
            acc = recent["accessionNumber"][i]
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{recent['primaryDocument'][i]}"
            text = html_to_text(_get(url, 60).text)
            if len(text) < 5000:
                raise FilingError("empty_filing", f"The {form} of {t} contains no readable text.")
            out.append({"ticker": t, "company_name": name, "form_type": form, "filing_date": recent["filingDate"][i], "accession_no": acc, "source_url": url, "content": text})
            if len(out) == count:
                break
    if not out:
        raise FilingError("no_annual_report", f"No 10-K, 20-F or 40-F found for {t}.")
    return out


def latest_annual(ticker: str) -> dict:
    """Number and date of the newest annual report, without downloading it."""
    t, cik, name = find_company(ticker)
    recent = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form in ANNUAL_FORMS and recent["primaryDocument"][i]:
            return {"ticker": t, "company_name": name, "form_type": form, "filing_date": recent["filingDate"][i], "accession_no": recent["accessionNumber"][i]}
    raise FilingError("no_annual_report", f"No 10-K, 20-F or 40-F found for {t}.")


def fetch_latest_annual_report(ticker: str) -> dict:
    return _annual(ticker, 1)[0]


def fetch_two_annual_reports(ticker: str) -> tuple[dict, dict]:
    """(this year, last year), both on the same form."""
    docs = _annual(ticker, 2)
    if len(docs) < 2:
        raise FilingError("no_previous_report", "Only one annual report could be found for this company.")
    return docs[0], docs[1]


fetch_latest_10k = fetch_latest_annual_report  # name used by app.py
