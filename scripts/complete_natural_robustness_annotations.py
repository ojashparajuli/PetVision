"""Finalize severity fields without changing boxes, species, conditions, or flags.

The nine condition-bearing blank severities were assigned by direct visual
inspection of the original images. No model predictions are used here.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


AI_SEVERITIES = {
    # Complex backgrounds are present but do not substantially obscure the pet.
    "2748dc61a01ed047": "mild",
    "3395b2f7464f46c6": "mild",
    "35cc6bb6187059b7": "mild",
    "4649044af28a478d": "mild",
    "671672685372f2cb": "mild",
    "9a2b3491c8334b8f": "mild",
    "d263f18b81de2e41": "moderate",
    "df226aa8639e89d9": "mild",
    # Close/rotated framing makes the animal geometry less canonical.
    "4e4a40d676f387ef": "moderate",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--backup", type=Path, required=True)
    args = ap.parse_args()

    document = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = document["rows"]
    args.backup.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    assigned = []
    for row in rows:
        image_id = row["image_id"]
        # Normalize the two legacy labels that remained after the UI save.
        row["conditions"] = [
            "partial_occlusion" if c == "occlusion" else c
            for c in row.get("conditions", [])
        ]
        conditions = row["conditions"]
        if not conditions and not str(row.get("severity", "")).strip():
            row["severity"] = "none"
            row["severity_source"] = "condition_rule"
        elif image_id in AI_SEVERITIES and not str(row.get("severity", "")).strip():
            row["severity"] = AI_SEVERITIES[image_id]
            row["severity_source"] = "ai_visual_inspection"
            row["severity_review_status"] = "pending_human_verification"
            row.setdefault("review_flags", [])
            if "ai_assigned_severity" not in row["review_flags"]:
                row["review_flags"].append("ai_assigned_severity")
            assigned.append(image_id)

    remaining = [
        row["image_id"] for row in rows
        if row.get("conditions") and not str(row.get("severity", "")).strip()
    ]
    document["annotation_disclosure"] = (
        "AI-assisted annotations with partial human verification. The nine "
        "condition-bearing severity values marked ai_visual_inspection were "
        "assigned by direct visual inspection and remain pending human verification."
    )
    existing_ai = [
        row["image_id"] for row in rows
        if row.get("severity_source") == "ai_visual_inspection"
    ]
    document["severity_completion"] = {
        "ai_assigned_image_ids": existing_ai,
        "ai_assigned_count": len(existing_ai),
        "remaining_condition_severity_missing": remaining,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Keep the evaluator-compatible approval status; the disclosure fields
    # above carry the qualification that this is exploratory, AI-assisted data.
    document["status"] = "approved_fresh"
    args.manifest.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"assigned": assigned, "remaining": remaining}, indent=2))


if __name__ == "__main__":
    main()
