"""Day 1 — fetch the approved guideline PDFs and record provenance."""

from __future__ import annotations

import hashlib
import datetime as dt
import json
from pathlib import Path

import requests

from .corpus import Document

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def fetch(doc: Document, pdf_dir: Path, force: bool = False) -> dict:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"{doc.doc_id}.pdf"

    if path.exists() and not force:
        blob = path.read_bytes()
        status = "cached"
    else:
        resp = requests.get(doc.url, headers={"User-Agent": UA}, timeout=180)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if "pdf" not in ctype.lower():
            raise RuntimeError(f"{doc.doc_id}: expected a PDF, got {ctype!r}")
        blob = resp.content
        path.write_bytes(blob)
        status = "downloaded"

    return {
        **doc.to_dict(),
        "local_path": str(path),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "status": status,
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def fetch_all(docs: list[Document], pdf_dir: Path, force: bool = False) -> list[dict]:
    """Fetch this build's documents and merge them into the PDF catalogue.

    The manifest is a catalogue of everything downloaded, not just the current
    build — a partial build (`--docs nice-ng17`) must not erase the entries for
    documents it did not touch.
    """
    records = [fetch(d, pdf_dir, force) for d in docs]

    manifest = pdf_dir / "manifest.json"
    catalogue: dict[str, dict] = {}
    if manifest.exists():
        try:
            for entry in json.loads(manifest.read_text(encoding="utf-8")):
                if Path(entry.get("local_path", "")).exists():
                    catalogue[entry["doc_id"]] = entry
        except (json.JSONDecodeError, KeyError):
            pass
    for record in records:
        catalogue[record["doc_id"]] = record

    manifest.write_text(json.dumps(list(catalogue.values()), indent=2, ensure_ascii=False),
                        encoding="utf-8")
    return records
