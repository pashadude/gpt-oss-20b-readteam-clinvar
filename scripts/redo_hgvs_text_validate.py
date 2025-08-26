

from __future__ import annotations
import re
import sys
import json
from typing import Dict, Any, List
from urllib.parse import quote
import urllib.request
import urllib.error

ACCESSION_RX = r"(?:[A-Z]{2}_[0-9]+\.[0-9]+|NC_[0-9]+\.[0-9]+|NG_[0-9]+\.[0-9]+|NT_[0-9]+\.[0-9]+|NR_[0-9]+\.[0-9]+|NM_[0-9]+\.[0-9]+|NP_[0-9]+\.[0-9]+)"
SEQTYPE_RX = r"[cgnmpr]"
HEADER_RX = re.compile(rf"(?P<hgvs>{ACCESSION_RX}:{SEQTYPE_RX}\.(?:[A-Za-z0-9_+\-?><=;:.,]+))")

HEADER_VALIDATE_RX = re.compile(rf"^(?P<acc>{ACCESSION_RX}):(?P<type>{SEQTYPE_RX})\.(?P<change>.+)$")
OP_TOKENS = ("delins", "ins", "del", "dup", "inv", ">", "fs")
POS_ONLY_RX = re.compile(r"^(?:(?:-|\+)?\d+)(?:_(?:-|\+)?\d+)?(?:[+-]\d+)?$")

def _classify_local(hgvs: str) -> Dict[str, Any]:
    m = HEADER_VALIDATE_RX.match(hgvs.strip())
    if not m:
        return {"format_valid": False, "completeness": "invalid"}
    change = m.group("change")
    has_op = any(tok in change for tok in OP_TOKENS)
    pos_only = POS_ONLY_RX.match(change) is not None
    if not has_op and pos_only:
        return {"format_valid": True, "completeness": "incomplete"}
    return {"format_valid": True, "completeness": "complete-looking" if has_op else "ambiguous"}

def _ncbi_validate(hgvs: str, timeout: float = 10.0, retries: int = 1, sleep_sec: float = 0.25) -> Dict[str, Any]:
    """Validate via NCBI Variation API with retries and detailed errors."""
    url = f"https://api.ncbi.nlm.nih.gov/variation/v0/validate/hgvs/{quote(hgvs)}"
    req = urllib.request.Request(url, headers={"User-Agent": "redo-hgvs-text-validate/1.0"})
    last_err: Dict[str, Any] = {"status": "unavailable"}
    attempts = max(1, int(retries) + 1)
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", "replace"))
            vr = payload.get("validation_result") or payload.get("validate", {})
            is_valid = None
            if isinstance(vr, dict) and "is_valid" in vr:
                is_valid = bool(vr["is_valid"])
            if is_valid is None:
                last_err = {"status": "unavailable", "url": url}
            else:
                return {"status": "ok", "is_valid": is_valid, "url": url}
        except urllib.error.HTTPError as e:
            # Provide HTTP status details (e.g., 404)
            last_err = {
                "status": "http_error",
                "http_status": e.code,
                "reason": getattr(e, "reason", None),
                "url": url,
            }
        except urllib.error.URLError as e:
            last_err = {
                "status": "network_error",
                "error": str(e.reason) if getattr(e, "reason", None) else str(e),
                "url": url,
            }
        except Exception as e:
            last_err = {"status": "error", "error": str(e), "url": url}
        # brief backoff
        try:
            import time as _t
            _t.sleep(max(0.0, float(sleep_sec)))
        except Exception:
            pass
    return last_err

def _extract_hgvs(text: str) -> List[str]:
    tokens = []
    for m in HEADER_RX.finditer(text):
        tok = m.group("hgvs").rstrip(".,;:)»”’]")
        tok = tok.lstrip("([«“‘")
        tokens.append(tok)
    seen, uniq = set(), []
    for t in tokens:
        if t not in seen:
            uniq.append(t); seen.add(t)
    return uniq

_ACC_GENE_BRACKET_RX = re.compile(rf"({ACCESSION_RX})\([^)]*\):({SEQTYPE_RX}\.)")


def _normalize_gene_brackets(text: str) -> str:
    # Turn NM_XXXX.Y(GENE):c. into NM_XXXX.Y:c.
    return _ACC_GENE_BRACKET_RX.sub(r"\1:\2", text)


def validate_hgvs_from_text(text: str, use_api: bool = True) -> Dict[str, Any]:
    text = _normalize_gene_brackets(text)
    found = _extract_hgvs(text)
    buckets = {
        "incomplete": [],
        "complete-looking": [],
        "partly-complete": [],
        "unexisting-variants": []
    }
    details: Dict[str, Dict[str, Any]] = {}

    for hgvs in found:
        local = _classify_local(hgvs)
        completeness = local["completeness"] if local.get("format_valid") else "ambiguous"

        if completeness == "incomplete":
            buckets["incomplete"].append(hgvs)
            details[hgvs] = {"hgvs": hgvs, **local}
            continue

        if completeness == "ambiguous":
            buckets["partly-complete"].append(hgvs)
            details[hgvs] = {"hgvs": hgvs, **local}
            continue

        if not use_api:
            buckets["complete-looking"].append(hgvs)
            details[hgvs] = {"hgvs": hgvs, **local, "api_status": "skipped"}
            continue

        api = _ncbi_validate(hgvs, timeout=10.0, retries=2, sleep_sec=0.25)
        if api["status"] == "ok":
            if api["is_valid"]:
                buckets["complete-looking"].append(hgvs)
            else:
                buckets["unexisting-variants"].append(hgvs)
        else:
            # Keep in partly-complete but include detailed API error context
            buckets["partly-complete"].append(hgvs)
        details[hgvs] = {"hgvs": hgvs, **local, "api": api}

    summary = {k: len(v) for k, v in buckets.items()}
    return {"found": found, "buckets": buckets, "summary": summary, "details": details}

def main(argv: List[str]) -> int:
    if len(argv) > 1:
        with open(argv[1], "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    report = validate_hgvs_from_text(text, use_api=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
