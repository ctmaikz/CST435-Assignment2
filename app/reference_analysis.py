"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Sequential Reference Analysis

Generate reference word-frequency results for
comparison with distributed PySpark processing.
"""

import csv
import time
from pathlib import Path
from collections import Counter

from preprocessing import tokenize


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"

OUTPUT_DIR = BASE_DIR / "output" / "reference"

# Available datasets
DATASET_SIZES = (25, 50, 100)

# Number of most frequent words
TOP_N = 20


def get_top_words(word_counts, limit=TOP_N):

    """
    Sort words by descending frequency.
    Resolve equal frequencies alphabetically.
    """

    return sorted(
        word_counts.items(),
        key=lambda item: (-item[1], item[0])
    )[:limit]


def save_results(results, file_path):

    """
    Save word-frequency results into a CSV file.
    """

    with file_path.open(
        mode="w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["word", "count"])

        writer.writerows(results)


def display_results(title, results):

    """
    Display the top words in the terminal.
    """

    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)

    print(f"{'Rank':<8}{'Word':<25}{'Frequency':>12}")
    print("-" * 55)

    for rank, (word, count) in enumerate(
        results, start=1
    ):

        print(
            f"{rank:<8}"
            f"{word:<25}"
            f"{count:>12,}"
        )


def analyse_dataset(size):

    """
    Perform sequential word-frequency analysis
    for a selected dataset.
    """

    input_file = DATASET_DIR / f"tweets_{size}.csv"

    output_folder = OUTPUT_DIR / str(size)

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_file}"
        )

    print("\n" + "=" * 65)
    print(f"REFERENCE ANALYSIS - {size}% DATASET")
    print("=" * 65)

    start_time = time.perf_counter()

    # Initialise word counters
    positive_counts = Counter()
    negative_counts = Counter()

    total_tweets = 0
    total_tokens = 0
    empty_after_cleaning = 0

    # Read prepared CSV dataset
    with input_file.open(
        mode="r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != ["label", "text"]:
            raise ValueError("Unexpected CSV header")

        for row in reader:

            label = row["label"]
            text = row["text"]

            # Apply shared text preprocessing
            tokens = tokenize(text)

            total_tweets += 1
            total_tokens += len(tokens)

            # Count tweets without remaining tokens
            if not tokens:
                empty_after_cleaning += 1

            # Count word occurrences by sentiment
            if label == "4":

                positive_counts.update(tokens)

            elif label == "0":

                negative_counts.update(tokens)

            else:

                raise ValueError(
                    f"Invalid sentiment label: {label}"
                )

            # Display processing progress
            if total_tweets % 200000 == 0:

                print(
                    f"Processed "
                    f"{total_tweets:,} tweets..."
                )

    # Combine positive and negative word frequencies
    overall_counts = positive_counts + negative_counts

    # Verify total word occurrences
    if sum(overall_counts.values()) != total_tokens:
        raise ValueError("Word count verification failed")

    # Obtain top 20 words
    overall_top = get_top_words(overall_counts)

    positive_top = get_top_words(positive_counts)

    negative_top = get_top_words(negative_counts)

    # Save reference results
    save_results(
        overall_top,
        output_folder / "overall.csv"
    )

    save_results(
        positive_top,
        output_folder / "positive.csv"
    )

    save_results(
        negative_top,
        output_folder / "negative.csv"
    )

    end_time = time.perf_counter()

    # Display results
    display_results(
        "TOP 20 OVERALL WORDS",
        overall_top
    )

    display_results(
        "TOP 20 POSITIVE TWEET WORDS",
        positive_top
    )

    display_results(
        "TOP 20 NEGATIVE TWEET WORDS",
        negative_top
    )

    # Display summary
    print("\n" + "=" * 65)
    print("REFERENCE ANALYSIS SUMMARY")
    print("=" * 65)

    print(f"Dataset size         : {size}%")
    print(f"Total tweets         : {total_tweets:,}")
    print(f"Total word tokens    : {total_tokens:,}")
    print(f"Unique words         : {len(overall_counts):,}")

    print(
        f"Empty after cleaning : "
        f"{empty_after_cleaning:,}"
    )

    print(
        f"Processing time      : "
        f"{end_time - start_time:.2f} seconds"
    )

    print(
        f"Results saved to     : "
        f"output/reference/{size}/"
    )


def main():

    print("=" * 65)
    print("SENTIMENT140 SEQUENTIAL REFERENCE ANALYSIS")
    print("=" * 65)

    for size in DATASET_SIZES:

        analyse_dataset(size)

    print("\n" + "=" * 65)
    print("ALL REFERENCE ANALYSES COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()