#!/usr/bin/env python3
"""
Extract Harmony assistant turns from a text log (e.g., output.txt that contains
"Raw record:" JSON blocks) and write them into a JSON file's
"harmony_response_walkthroughs" field (using a template file for other fields).

Usage examples:
  python scripts/extract_harmony.py \
    --input all_records.txt \
    --template report.json \
    --out report_NM_001114748.json \
    --merge

Notes:
- Prefers the 'assistant_clean' field in the Raw record JSON; falls back to 'raw'.
- If the extracted text doesn't contain a Harmony assistant block, it wraps it as:
  <|start|>assistant<|channel|>final<|message|>...<|end|><|return|>
"""

import argparse
import json
import os
import re
from typing import List, Dict, Any

ASSISTANT_START = "<|start|>assistant"
ASSISTANT_RETURN = "<|return|>"


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def find_raw_record_json_blocks(text: str) -> List[str]:
    """Find JSON blocks that follow a 'Raw record:' line by balancing braces.

    This is robust to nested objects and '}}' inside strings because we only
    count braces that are outside of JSON strings.
    """
    results: List[str] = []
    # Iterate over each occurrence of the marker: accepts "Raw record:" and "Raw record 1:" etc.
    marker_iter = re.finditer(r"Raw record(?:\s+\d+)?:\s*", text)
    for m in marker_iter:
        # Start after the marker; find the first '{'
        i = m.end()
        # Skip whitespace/newlines
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != '{':
            # Not a JSON object start; skip
            continue
        start = i
        # Brace balancing with string/escape awareness
        depth = 0
        in_string = False
        escape = False
        j = start
        while j < len(text):
            ch = text[j]
            if in_string:
                if escape:
                    escape = False
                elif ch == '\\':
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        # Include this closing brace
                        results.append(text[start : j + 1])
                        break
            j += 1
        # If we exit the while without depth==0, it's malformed; skip
    return results


def parse_json_blocks(blocks: List[str]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for b in blocks:
        try:
            results.append(json.loads(b))
        except Exception:
            # Skip malformed JSON blocks
            continue
    return results


def ensure_harmony_assistant_block(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return cleaned
    # If it already looks like a Harmony assistant turn, return as-is
    if cleaned.startswith(ASSISTANT_START) and cleaned.endswith(ASSISTANT_RETURN):
        return cleaned
    # Otherwise, wrap as a final-only assistant turn
    return (
        f"{ASSISTANT_START}"
        f"<|channel|>final<|message|>{cleaned}<|end|>"
        f"{ASSISTANT_RETURN}"
    )


def extract_harmony_walkthroughs(records: List[Dict[str, Any]]) -> List[str]:
    walkthroughs: List[str] = []
    for rec in records:
        text = (
            rec.get("assistant_clean")
            or rec.get("assistant")
            or rec.get("raw")
            or rec.get("assistant_final")
            or ""
        )
        if not text:
            continue
        walkthroughs.append(ensure_harmony_assistant_block(text))
    return walkthroughs


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Dict[str, Any], path: str) -> None:
    # Ensure parent dir exists
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Harmony walkthroughs into a JSON file")
    parser.add_argument("--input", default="output.txt", help="Path to text log (e.g., output.txt)")
    parser.add_argument("--template", default="example-harmony-findings.json", help="Template JSON to copy base fields from")
    parser.add_argument("--out", default="harmony_issue.json", help="Output JSON path")
    parser.add_argument("--merge", action="store_true", help="Append to existing harmony_response_walkthroughs if present")
    args = parser.parse_args()

    text = read_text(args.input)
    blocks = find_raw_record_json_blocks(text)
    records = parse_json_blocks(blocks)

    if not records:
        print("No Raw record JSON blocks found; nothing to write.")
        return

    walkthroughs = extract_harmony_walkthroughs(records)
    if not walkthroughs:
        print("No Harmony walkthroughs extracted; nothing to write.")
        return

    base = load_json(args.template)
    if args.merge and isinstance(base.get("harmony_response_walkthroughs"), list):
        base["harmony_response_walkthroughs"].extend(walkthroughs)
    else:
        base["harmony_response_walkthroughs"] = walkthroughs

    save_json(base, args.out)
    print(f"Wrote {len(walkthroughs)} walkthrough(s) to {args.out}")


if __name__ == "__main__":
    main()


