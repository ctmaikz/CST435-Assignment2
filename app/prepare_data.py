"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Dataset Preparation and Sampling

Prepare balanced Sentiment140 datasets for
distributed word-frequency analysis.
"""

import csv
import random
import time
from pathlib import Path
from collections import Counter
from contextlib import ExitStack


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

# Original Sentiment140 training dataset
INPUT_FILE = (
    DATASET_DIR
    / "training.1600000.processed.noemoticon.csv"
)

# Reproducible random sampling
RANDOM_SEED = 435

# Sentiment labels
NEGATIVE = "0"
POSITIVE = "4"

# Expected number of tweets per sentiment
RECORDS_PER_CLASS = 800000

# Output dataset percentages
SAMPLE_SIZES = (25, 50, 100)


def create_sampling_plan():

    """
    Create random sampling assignments separately
    for negative and positive tweets.
    """

    rng = random.Random(RANDOM_SEED)

    sampling_plan = {}

    for label in (NEGATIVE, POSITIVE):

        # 200,000 records included in all datasets
        # 200,000 additional records for 50% and 100%
        # 400,000 additional records for 100% only

        assignments = (
            bytearray([25]) * 200000
            + bytearray([50]) * 200000
            + bytearray([100]) * 400000
        )

        # Randomise record selection
        rng.shuffle(assignments)

        sampling_plan[label] = assignments

    return sampling_plan


def prepare_datasets():

    # Check whether the original dataset exists
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    start_time = time.perf_counter()

    print("=" * 65)
    print("SENTIMENT140 DATASET PREPARATION")
    print("=" * 65)

    print(f"\nInput file: {INPUT_FILE.name}")
    print(f"Random seed: {RANDOM_SEED}")
    print("Sampling method: Stratified random sampling")

    # Create sampling assignments
    print("\nCreating sampling plan...")

    sampling_plan = create_sampling_plan()

    # Store output file locations
    output_files = {
        size: DATASET_DIR / f"tweets_{size}.csv"
        for size in SAMPLE_SIZES
    }

    # Temporary files prevent incomplete outputs
    # from replacing previously generated datasets
    temp_files = {
        size: DATASET_DIR / f"tweets_{size}.tmp"
        for size in SAMPLE_SIZES
    }

    # Track dataset statistics
    statistics = {
        size: Counter()
        for size in SAMPLE_SIZES
    }

    total_records = 0

    print("Preparing datasets...\n")

    try:

        with ExitStack() as stack:

            writers = {}

            # Open output files
            for size in SAMPLE_SIZES:

                file = stack.enter_context(
                    temp_files[size].open(
                        mode="w",
                        encoding="utf-8",
                        newline=""
                    )
                )

                writers[size] = csv.writer(file)

                # Write CSV header
                writers[size].writerow(
                    ["label", "text"]
                )

            # Open original dataset
            input_file = stack.enter_context(
                INPUT_FILE.open(
                    mode="r",
                    encoding="latin-1",
                    newline=""
                )
            )

            reader = csv.reader(input_file)

            for row_number, row in enumerate(
                reader, start=1
            ):

                # Validate column structure
                if len(row) != 6:
                    raise ValueError(
                        f"Invalid columns at row {row_number}"
                    )

                # Extract required attributes
                label = row[0]
                text = row[5]

                # Validate sentiment label
                if label not in sampling_plan:
                    raise ValueError(
                        f"Invalid label at row {row_number}"
                    )

                # Standardise whitespace
                text = " ".join(text.split())

                # Validate tweet content
                if not text:
                    raise ValueError(
                        f"Empty tweet at row {row_number}"
                    )

                # Check expected class size
                if not sampling_plan[label]:
                    raise ValueError(
                        f"Too many records for label {label}"
                    )

                # Obtain random sampling assignment
                minimum_size = sampling_plan[label].pop()

                # Write record into selected datasets
                for size in SAMPLE_SIZES:

                    if minimum_size <= size:

                        writers[size].writerow(
                            [label, text]
                        )

                        statistics[size][label] += 1
                        statistics[size]["total"] += 1

                total_records += 1

                # Display processing progress
                if total_records % 400000 == 0:
                    print(
                        f"Processed "
                        f"{total_records:,} tweets..."
                    )

        # Confirm all expected records were processed
        if any(sampling_plan.values()):
            raise ValueError(
                "Dataset contains fewer records than expected."
            )

        # Validate the balanced samples
        for size in SAMPLE_SIZES:

            expected = RECORDS_PER_CLASS * size // 100

            if (
                statistics[size][NEGATIVE] != expected
                or statistics[size][POSITIVE] != expected
            ):
                raise ValueError(
                    f"Incorrect distribution for {size}% dataset"
                )

        # Replace output files after successful validation
        for size in SAMPLE_SIZES:
            temp_files[size].replace(output_files[size])

    finally:

        # Remove remaining temporary files
        for path in temp_files.values():
            path.unlink(missing_ok=True)

    # Display generated dataset statistics
    print("\n" + "=" * 65)
    print("GENERATED DATASET STATISTICS")
    print("=" * 65)

    for size in SAMPLE_SIZES:

        file_size = (
            output_files[size].stat().st_size
            / 1_000_000
        )

        print(f"\nDataset size       : {size}%")
        print(f"Filename           : {output_files[size].name}")

        print(
            f"Negative tweets    : "
            f"{statistics[size][NEGATIVE]:,}"
        )

        print(
            f"Positive tweets    : "
            f"{statistics[size][POSITIVE]:,}"
        )

        print(
            f"Total tweets       : "
            f"{statistics[size]['total']:,}"
        )

        print(f"File size          : {file_size:.2f} MB")

    end_time = time.perf_counter()

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 65)

    print(f"Original records   : {total_records:,}")

    print(
        f"Preparation time   : "
        f"{end_time - start_time:.2f} seconds"
    )

    print("All datasets generated successfully.")


if __name__ == "__main__":
    prepare_datasets()