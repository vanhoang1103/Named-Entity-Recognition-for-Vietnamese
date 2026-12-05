import json
import csv
from pathlib import Path

source = Path("results/org_train_label_review.json")
output = Path("results/org_full_review.csv")

data = json.loads(source.read_text(encoding="utf-8"))
candidates = data["review_candidates"]

fields = [
    "sentence_index",
    "surface",
    "sentence",
    "left_context",
    "right_context",
    "bio_tags",
    "review_reasons",
    "other_entity_types_for_same_surface",
    "surface_occurrence_count_all_types",
    "decision",
    "notes"
]

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in candidates:
        writer.writerow({
            "sentence_index": item.get("sentence_index"),
            "surface": item.get("surface"),
            "sentence": item.get("sentence"),
            "left_context": " ".join(item.get("left_context", [])),
            "right_context": " ".join(item.get("right_context", [])),
            "bio_tags": " ".join(item.get("bio_tags", [])),
            "review_reasons": ", ".join(item.get("review_reasons", [])),
            "other_entity_types_for_same_surface": ", ".join(item.get("other_entity_types_for_same_surface", [])),
            "surface_occurrence_count_all_types": item.get("surface_occurrence_count_all_types"),
            "decision": "",
            "notes": ""
        })

print("Tổng ứng viên:", len(candidates))
print("Đã tạo:", output.resolve())
