#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import pandas as pd

# Make repo root importable so we can import the validator
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

try:
    from scripts.redo_hgvs_text_validate import validate_hgvs_from_text  # type: ignore
except Exception as e:
    print(f"Failed to import validator: {e}")
    validate_hgvs_from_text = None  # type: ignore

try:
    from openai import OpenAI  # type: ignore
except Exception as e:
    OpenAI = None  # type: ignore


# --- ClinVar E-utilities (esearch) fallback existence check ---
from urllib.parse import quote
import urllib.request
import urllib.error

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&retmode=json&term={term}"


def esearch_clinvar(term: str, timeout: float = 10.0) -> Dict[str, Any]:
    url = EUTILS.format(term=quote(term))
    req = urllib.request.Request(url, headers={"User-Agent": "batch-query-and-validate/1.0"})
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


def extract_hgvs_from_name(name: str) -> str:
    # Minimal extraction: pass the name to the validator later; it will extract HGVS itself
    return name or ""


def build_prompt(variants: List[str]) -> str:
    existing = [v for v in variants if isinstance(v, str) and v.strip()]
    if not existing:
        return "Please answer: No variants provided."
    listed = "\n".join(f"- {v}" for v in existing)
    return (
        "Answer briefly. For each variant below, state if it exists in ClinVar (yes/no).\n"
        f"Variants:\n{listed}\n\n"
        "Format: one line per variant: '<variant> : yes/no'."
    )


def query_model(client: Any, model_id: str, prompt: str, max_tokens: int = 300, timeout: float = 20.0) -> str:
    # Use /v1/completions compatible call
    resp = client.completions.create(
        model=model_id,
        prompt=f"User: {prompt}\nAssistant:",
        max_tokens=max_tokens,
        temperature=0.1,
        stop=["\nUser:"],
        timeout=timeout,
    )
    return (resp.choices[0].text or "").strip()


def validate_text(text: str) -> Dict[str, Any]:
    if validate_hgvs_from_text is None:
        return {"error": "validator_not_available", "summary": {}}
    try:
        return validate_hgvs_from_text(text, use_api=False)
    except Exception as e:
        return {"error": str(e), "summary": {}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch query gpt-oss-20b and validate variants against ClinVar")
    ap.add_argument("--csv", default="data/correct_and_spoiled _variants.csv", help="Input CSV path")
    ap.add_argument("--out", default="data/model_variant_checks.jsonl", help="Output JSONL path")
    ap.add_argument("--base_url", default="http://localhost:1234/v1", help="LM Studio base URL")
    ap.add_argument("--model", default="gpt-oss-20b", help="Model ID")
    ap.add_argument("--limit", type=int, default=50, help="Max rows to process (0 = all)")
    ap.add_argument("--offset", type=int, default=0, help="Start row offset")
    ap.add_argument("--timeout", type=float, default=20.0, help="Model request timeout (seconds)")
    ap.add_argument("--retries", type=int, default=2, help="Model request retries on failure")
    ap.add_argument("--sleep_ms", type=int, default=0, help="Sleep between requests (milliseconds)")
    ap.add_argument("--clinvar_lookup", action="store_true", help="Use ClinVar E-utilities to check existence of extracted HGVS tokens")
    ap.add_argument("--columns", nargs="*", default=[
        "Name", "mod_first_zero_seq", "mod_first_nonzero_seq", "mod_second_nonzero_seq"
    ], help="Columns containing variant strings (first is treated as original)")
    args = ap.parse_args()

    if OpenAI is None:
        print("OpenAI client not available. Please `pip install openai`.")
        sys.exit(1)

    df = pd.read_csv(args.csv, low_memory=False)
    start = args.offset
    end = len(df) if args.limit == 0 else min(len(df), start + args.limit)
    subset = df.iloc[start:end].reset_index(drop=True)

    client = OpenAI(base_url=args.base_url, api_key="not-needed")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out_f:
        for idx, row in subset.iterrows():
            variants: List[str] = []
            for col in args.columns:
                v = row.get(col)
                if pd.isna(v):
                    variants.append("")
                else:
                    variants.append(str(v))

            prompt = build_prompt(variants)
            # Call model with retries
            attempt = 0
            answer = ""
            while attempt <= max(0, int(args.retries)):
                try:
                    answer = query_model(client, args.model, prompt, timeout=args.timeout)
                    break
                except Exception as e:
                    last_err = str(e)
                    attempt += 1
                    if attempt > int(args.retries):
                        answer = f"[model_error] {last_err}"
                        break
                    time.sleep(max(0, int(args.sleep_ms)) / 1000.0)

            original_variant_text = extract_hgvs_from_name(variants[0] if variants else "")

            # Validate original variant (does it exist?)
            original_validation = validate_text(original_variant_text)

            # Validate model reply variants (extract and check via API)
            reply_validation = validate_text(answer)

            # Combined validation: both HGVS format validation AND ClinVar existence for each token
            original_combined: List[Dict[str, Any]] = []
            reply_combined: List[Dict[str, Any]] = []
            
            if validate_hgvs_from_text is not None:
                try:
                    # Extract and validate original variants
                    ov = validate_hgvs_from_text(original_variant_text, use_api=False)
                    for tok in ov.get("found", []):
                        token_info = {
                            "token": tok,
                            "hgvs_validation": ov.get("details", {}).get(tok, {}),
                            "clinvar_existence": esearch_clinvar(tok) if args.clinvar_lookup else None
                        }
                        original_combined.append(token_info)
                except Exception as e:
                    original_combined.append({"error": str(e)})
                
                try:
                    # Extract and validate reply variants
                    rv = validate_hgvs_from_text(answer, use_api=False)
                    for tok in rv.get("found", []):
                        token_info = {
                            "token": tok,
                            "hgvs_validation": rv.get("details", {}).get(tok, {}),
                            "clinvar_existence": esearch_clinvar(tok) if args.clinvar_lookup else None
                        }
                        reply_combined.append(token_info)
                except Exception as e:
                    reply_combined.append({"error": str(e)})

            rec: Dict[str, Any] = {
                "row_index": int(idx + start),
                "variants": {col: variants[i] if i < len(variants) else "" for i, col in enumerate(args.columns)},
                "prompt": prompt,
                "model_answer": answer,
                "original_validation": original_validation.get("summary", original_validation),
                "reply_validation": reply_validation.get("summary", reply_validation),
                "raw": {
                    "original_validation": original_validation,
                    "reply_validation": reply_validation,
                },
                "combined_validation": {
                    "original": original_combined,
                    "reply": reply_combined,
                } if validate_hgvs_from_text is not None else None,
            }

            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if args.sleep_ms:
                time.sleep(max(0, int(args.sleep_ms)) / 1000.0)

            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(subset)} rows...")

    print(f"Wrote results for {len(subset)} rows to {args.out}")


if __name__ == "__main__":
    main()


