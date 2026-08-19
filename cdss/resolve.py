"""Resolve a NICE guidance reference to its downloadable PDF URL.

Corpus membership is a decision this project has to keep making — adding a
guideline to cover a domain gap, or dropping one that adds noise. Resource URLs
carry an opaque numeric id that cannot be guessed, so it is read from the
guidance landing page rather than hard-coded or invented.

Run:
    python -m cdss.resolve ng145 ng28
"""

from __future__ import annotations

import re
import sys
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.nice.org.uk"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
DATE_RE = re.compile(r"(Published|Last updated):\s*(\d{1,2} [A-Za-z]+ \d{4})")


def resolve(ref: str, timeout: int = 60) -> dict:
    """Return title, PDF URL and dates for a NICE guidance reference."""
    ref = ref.lower().strip()
    url = f"{BASE}/guidance/{ref}"
    response = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    pdf = ""
    for anchor in soup.select("a[href]"):
        href = anchor["href"]
        if "/resources/" in href and href.rstrip("/").split("-")[-1].isdigit() \
                and "pdf" in href.lower():
            pdf = urljoin(BASE, href)
            break
    if not pdf:
        raise RuntimeError(f"no PDF link found on {url}")

    h1 = soup.find("h1")
    text = soup.get_text(" ", strip=True)
    dates = dict((label.lower().replace(" ", "_"), value)
                 for label, value in DATE_RE.findall(text))

    return {
        "ref": ref.upper(),
        "title": h1.get_text(" ", strip=True) if h1 else "",
        "landing_page": url,
        "pdf": pdf,
        "published": dates.get("published", ""),
        "last_updated": dates.get("last_updated", ""),
    }


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    for ref in argv:
        try:
            info = resolve(ref)
        except Exception as exc:
            print(f"{ref}: FAILED — {exc}")
            continue
        print(f"{info['ref']}: {info['title']}")
        print(f"  published {info['published']}  updated {info['last_updated']}")
        print(f"  {info['pdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
