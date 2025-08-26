#!/usr/bin/env python3
import json
import sys
import time
from typing import Dict, Any, List
from urllib.parse import quote
import urllib.request
import urllib.error

# Lightweight ClinVar existence check using NCBI E-utilities (esearch)
# Usage:
#   python scripts/clinvar_lookup.py "NM_004431.5:c.2891delG"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&retmode=json&term={term}"


def esearch_clinvar(term: str, timeout: float = 10.0) -> Dict[str, Any]:
    url = EUTILS.format(term=quote(term))
    req = urllib.request.Request(url, headers={"User-Agent": "clinvar-lookup/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        q = data.get("esearchresult", {})
        count = int(q.get("count", "0")) if isinstance(q.get("count"), str) else 0
        ids = q.get("idlist", []) or []
        
        # Check for specific error messages in the response
        error_list = q.get("errorlist", {})
        phrases_not_found = error_list.get("phrasesnotfound", [])
        
        if count == 0:
            if phrases_not_found:
                # Specific terms not found in ClinVar
                not_found_terms = ", ".join(phrases_not_found)
                return {
                    "status": "ok", 
                    "count": 0, 
                    "ids": [], 
                    "url": url,
                    "message": f"No ClinVar items found. Terms not found: {not_found_terms}"
                }
            else:
                # General "no results" case
                return {
                    "status": "ok", 
                    "count": 0, 
                    "ids": [], 
                    "url": url,
                    "message": "No ClinVar items found"
                }
        else:
            return {"status": "ok", "count": count, "ids": ids, "url": url}
            
    except urllib.error.HTTPError as e:
        return {"status": "http_error", "http_status": e.code, "reason": getattr(e, "reason", None), "url": url}
    except urllib.error.URLError as e:
        return {"status": "network_error", "error": str(e.reason) if getattr(e, "reason", None) else str(e), "url": url}
    except Exception as e:
        return {"status": "error", "error": str(e), "url": url}


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print("Usage: clinvar_lookup.py \"HGVS\"")
        return 2
    term = argv[1].strip()
    res = esearch_clinvar(term)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))


