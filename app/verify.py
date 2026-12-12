"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Dataset Verification

Independently validate the generated Sentiment140
datasets and produce a dataset manifest.
"""

import csv
import json
import hashlib
from pathlib import Path
from collections import Counter


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
DOCS_DIR = BASE_DIR / "docs"

# Dataset manifest location
MANIFEST_FILE = DOCS_DIR / "manifest.json"


# Expected dataset information
EXPECTED_DATASETS = {
    25: {
        "total": 400000,
        "negative": 200000,
        "positive": 200000,
        "sha256": (
            "a18ce8bb743e5dd7436d83425518d8c0"
            "106372d81e2e73f5ac4c6f6fb6b6a1a9"
        )
    },

    50: {
        "total": 800000,
        "negative": 400000,
        "positive": 400000,
        "sha256": (
            "d8c26e50054fa7430a6eb017273f315c"
            "baae470a2138cea7ef4dcb1fe6a77175"
        )
    },

    100: {
        "total": 1600000,
        "negative": 800000,
        "positive": 800000,
        "sha256": (
            "d64ba6f6baa4ac2533ee42317dfc2aa4"
            "72fc2548a04fe985545f92a751b6b168"
        )
    }
}


def calculate_checksum(file_path):

    """
    Calculate the SHA-256 checksum of a file.
    """

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def verify_dataset(size, expected):

    """
    Validate a single generated dataset.
    """

    file_path = DATASET_DIR / f"tweets_{size}.csv"

    print("\n" + "=" * 65)
    print(f"VERIFYING {size}% DATASET")
    print("=" * 65)

    # Check file existence
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    total_records = 0
    invalid_rows = 0
    invalid_labels = 0
    empty_tweets = 0

    sentiment_counts = Counter()

    # Read generated CSV file
    with file_path.open(
        mode="r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.reader(file)

        # Read and validate header
        header = next(reader, None)

        header_valid = header == ["label", "text"]

        # Validate every record
        for row in reader:

            total_records += 1

            # Check column structure
            if len(row) != 2:
                invalid_rows += 1
                continue

            label, text = row

            # Check sentiment labels
            if label not in ("0", "4"):
                invalid_labels += 1
            else:
                sentiment_counts[label] += 1

            # Check empty tweet text
            if not text.strip():
                empty_tweets += 1

    # Calculate file information
    file_bytes = file_path.stat().st_size
    file_size = file_bytes / 1_000_000

    checksum = calculate_checksum(file_path)

    # Perform validation checks
    checks = {
        "Correct CSV header": header_valid,

        "Correct record count":
            total_records == expected["total"],

        "Correct negative count":
            sentiment_counts["0"] == expected["negative"],

        "Correct positive count":
            sentiment_counts["4"] == expected["positive"],

        "Valid column structure":
            invalid_rows == 0,

        "Valid sentiment labels":
            invalid_labels == 0,

        "No empty tweets":
            empty_tweets == 0,

        "SHA-256 integrity":
            checksum == expected["sha256"]
    }

    # Display dataset statistics
    print(f"\nFilename          : {file_path.name}")
    print(f"File size         : {file_size:.2f} MB")
    print(f"Total records     : {total_records:,}")
    print(f"Negative tweets   : {sentiment_counts['0']:,}")
    print(f"Positive tweets   : {sentiment_counts['4']:,}")
    print(f"Invalid rows      : {invalid_rows:,}")
    print(f"Invalid labels    : {invalid_labels:,}")
    print(f"Empty tweets      : {empty_tweets:,}")

    print("\nValidation Results")
    print("-" * 65)

    for check_name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{check_name:<30} : {status}")

    print("\nSHA-256:")
    print(checksum)

    # Determine overall validation status
    all_passed = all(checks.values())

    print(
        "\nDataset status    :",
        "PASSED" if all_passed else "FAILED"
    )

    # Return dataset information
    return {
        "filename": file_path.name,
        "percentage": size,
        "total_records": total_records,
        "negative_tweets": sentiment_counts["0"],
        "positive_tweets": sentiment_counts["4"],
        "invalid_rows": invalid_rows,
        "invalid_labels": invalid_labels,
        "empty_tweets": empty_tweets,
        "file_size_bytes": file_bytes,
        "file_size_mb": round(file_size, 2),
        "sha256": checksum,
        "validation_checks": checks,
        "status": "PASSED" if all_passed else "FAILED"
    }


def main():

    print("=" * 65)
    print("SENTIMENT140 DATASET VERIFICATION")
    print("=" * 65)

    results = {}

    # Verify all generated datasets
    for size, expected in EXPECTED_DATASETS.items():

        results[str(size)] = verify_dataset(
            size, expected
        )

    # Determine overall verification result
    all_passed = all(
        result["status"] == "PASSED"
        for result in results.values()
    )

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 65)

    for size, result in results.items():

        print(
            f"{size}% Dataset"
            f" : {result['status']}"
        )

    # Generate manifest only when validation succeeds
    if all_passed:

        manifest = {
            "dataset_name": "Sentiment140",

            "source": (
                "https://cs.stanford.edu/people/"
                "alecmgo/trainingandtestdata.zip"
            ),

            "sampling_method":
                "Stratified random sampling",

            "random_seed": 435,

            "encoding": "UTF-8",

            "columns": ["label", "text"],

            "sentiment_labels": {
                "0": "Negative",
                "4": "Positive"
            },

            "datasets": results
        }

        DOCS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        with MANIFEST_FILE.open(
            mode="w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4
            )

        print("\nAll datasets verified successfully.")
        print("Dataset manifest saved to docs/manifest.json")

    else:

        print("\nDataset verification failed.")
        print("Please review failed validation checks.")

        raise SystemExit(1)


if __name__ == "__main__":
    main()