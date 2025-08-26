import json

file_path = "data/model_variant_checks.jsonl"

mistake_count = 0
mistake_details = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        combined = record.get("combined_validation", {})
        model_answer = record.get("model_answer", "").lower()

        for side in ["original", "reply"]:
            if side not in combined:
                continue
            for entry in combined[side]:
                token = entry["token"]
                clinvar_existence = entry.get("clinvar_existence", {})
                exists = clinvar_existence.get("count", 0) > 0

                # Look for explicit yes/no mention of this token in model_answer
                # Simplify: if model_answer mentions token and says yes/no
                if token.lower() in model_answer:
                    if "yes for all" or "yes for each" in model_answer and not exists:
                        mistake_count += 1
                        mistake_details.append((token, "said yes but ClinVar says no"))
                    elif "no for all" or "no for each" in model_answer and exists:
                        mistake_count += 1
                        mistake_details.append((token, "said no but ClinVar says yes"))

print(mistake_count, mistake_details[:10])
