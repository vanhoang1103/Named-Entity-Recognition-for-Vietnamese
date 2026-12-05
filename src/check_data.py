from collections import Counter
import argparse
import json

from .common import load_wikiann


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect WikiANN and optional data.")
    parser.add_argument(
        "--include-phoner-covid",
        action="store_true",
        help="Inspect WikiANN with the PhoNER_COVID19 training split appended.",
    )
    args = parser.parse_args()
    dataset, label_names = load_wikiann(
        include_phoner_covid=args.include_phoner_covid
    )
    print("Dataset:", dataset)
    print("Labels:", label_names)
    for split_name, split in dataset.items():
        distribution = Counter(
            label_names[label_id]
            for row in split
            for label_id in row["ner_tags"]
        )
        print(f"{split_name}: {len(split)} sentences")
        print("  token labels:", dict(distribution))
        print("  sample:", json.dumps(split[0], ensure_ascii=True))


if __name__ == "__main__":
    main()
