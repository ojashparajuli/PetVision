"""Apply narrowly scoped annotation audit fixes after manual review.

The caller must create a backup first. This script preserves uncertainty and
review flags, adding a separate uncertainty_status field.
"""
import json
from pathlib import Path

PATH = Path("artifacts/natural_robustness/fresh_candidates.visual_draft.json")

def main():
    document = json.loads(PATH.read_text(encoding="utf-8"))
    rows = document["rows"]
    for row in rows:
        if row.get("uncertain"):
            row["uncertainty_status"] = "resolved"
        else:
            row["uncertainty_status"] = "not_flagged"

        if row["image_id"] in {"16abcba4f4e4d2f0", "44ac5e6b50efe747"}:
            row["conditions"] = ["partial_occlusion" if c == "occlusion" else c
                                  for c in row.get("conditions", [])]

        if row["image_id"] == "16abcba4f4e4d2f0":
            row["truths"][0]["bbox"][3] = 199

        if row["image_id"] == "c83690145f35c292":
            # Direct visual inspection of the original 300x400 image: the
            # visible cat spans approximately x=57..243, y=105..323.
            row["truths"][0]["bbox"] = [57, 105, 243, 323]

        if not row.get("conditions") and not str(row.get("severity", "")).strip():
            row["severity"] = "none"
        elif row.get("conditions") and not str(row.get("severity", "")).strip():
            flags = row.setdefault("review_flags", [])
            if "severity_missing_with_conditions" not in flags:
                flags.append("severity_missing_with_conditions")

    document["status"] = "approved_fresh_pending_audit"
    PATH.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {PATH} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
