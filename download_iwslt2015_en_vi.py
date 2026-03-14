from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "thainq107/iwslt2015-en-vi"
OUTPUT_DIR = Path(r"F:\AIDataset\NLP\IWSLT2015")
OUTPUT_FILES = {
    "train": "iwslt2015-en-vi_train.csv",
    "validation": "iwslt2015-en-vi_valid.csv",
    "test": "iwslt2015-en-vi_test.csv",
}
SPLIT_ALIASES = {
    "train": ("train",),
    "validation": ("validation", "valid", "dev"),
    "test": ("test",),
}


def normalize_text(value: object) -> str:
    return " ".join(str(value).strip().split())


def resolve_split_name(dataset_dict, canonical_split: str) -> str:
    for candidate in SPLIT_ALIASES[canonical_split]:
        if candidate in dataset_dict:
            return candidate
    available = ", ".join(dataset_dict.keys())
    raise KeyError(f"Could not find a '{canonical_split}' split in dataset '{DATASET_NAME}'. Available: {available}")


def extract_pair(example: dict[str, object]) -> tuple[str, str]:
    if "translation" in example and isinstance(example["translation"], dict):
        translation = example["translation"]
        if "en" in translation and "vi" in translation:
            return normalize_text(translation["en"]), normalize_text(translation["vi"])

    if "en" in example and "vi" in example:
        return normalize_text(example["en"]), normalize_text(example["vi"])

    available = ", ".join(sorted(example.keys()))
    raise KeyError(
        "Could not find English/Vietnamese fields in dataset row. "
        f"Expected 'translation.en'/'translation.vi' or top-level 'en'/'vi'. Available: {available}"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_NAME)

    for canonical_split, output_name in OUTPUT_FILES.items():
        source_split_name = resolve_split_name(dataset, canonical_split)
        rows: list[dict[str, str]] = []
        for example in dataset[source_split_name]:
            source_text, target_text = extract_pair(example)
            if source_text and target_text:
                rows.append(
                    {
                        "source_text": source_text,
                        "target_text": target_text,
                    }
                )

        dataframe = pd.DataFrame(rows, columns=["source_text", "target_text"])
        destination = OUTPUT_DIR / output_name
        dataframe.to_csv(destination, index=False, encoding="utf-8")
        print(f"Saved {canonical_split}: {destination} ({len(dataframe)} rows)")


if __name__ == "__main__":
    main()
