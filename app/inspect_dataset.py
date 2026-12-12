"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Dataset Inspection

Inspect the original Sentiment140 dataset before
performing data preparation and sampling.
"""

import csv
from pathlib import Path
from collections import Counter


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Original dataset location
DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "training.1600000.processed.noemoticon.csv"
)


def inspect_dataset():

    # Check whether the dataset exists
    if not DATASET_PATH.is_file():
        print("Error: Dataset file not found.")
        print(f"Expected location: {DATASET_PATH}")
        return

    total_rows = 0
    valid_rows = 0
    invalid_rows = 0
    empty_tweets = 0

    sentiment_counts = Counter()
    column_counts = Counter()

    sample_tweets = []

    print("=" * 65)
    print("SENTIMENT140 DATASET INSPECTION")
    print("=" * 65)

    print(f"\nDataset: {DATASET_PATH.name}")

    file_size = DATASET_PATH.stat().st_size / 1_000_000

    print(f"File size: {file_size:.2f} MB")
    print("Encoding: Latin-1")

    print("\nInspecting dataset...")

    # Read dataset
    with open(
        DATASET_PATH,
        mode="r",
        encoding="latin-1",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            total_rows += 1

            # Count number of columns
            column_counts[len(row)] += 1

            # Validate dataset structure
            if len(row) != 6:
                invalid_rows += 1
                continue

            valid_rows += 1

            # Extract sentiment label and tweet text
            sentiment = row[0]
            tweet = row[5]

            # Count sentiment distribution
            sentiment_counts[sentiment] += 1

            # Check empty tweets
            if not tweet.strip():
                empty_tweets += 1

            # Store first five tweets for inspection
            if len(sample_tweets) < 5:
                sample_tweets.append((sentiment, tweet))

            # Display reading progress
            if total_rows % 400000 == 0:
                print(f"Processed {total_rows:,} rows...")

    # Display dataset statistics
    print("\n" + "=" * 65)
    print("DATASET STATISTICS")
    print("=" * 65)

    print(f"Total records       : {total_rows:,}")
    print(f"Valid records       : {valid_rows:,}")
    print(f"Invalid records     : {invalid_rows:,}")
    print(f"Empty tweets        : {empty_tweets:,}")

    print("\nColumn Distribution")

    for columns, count in sorted(column_counts.items()):
        print(f"{columns} columns           : {count:,} records")

    # Display sentiment distribution
    print("\n" + "=" * 65)
    print("SENTIMENT DISTRIBUTION")
    print("=" * 65)

    sentiment_names = {
        "0": "Negative",
        "2": "Neutral",
        "4": "Positive"
    }

    for label, count in sorted(sentiment_counts.items()):

        percentage = (count / valid_rows) * 100

        name = sentiment_names.get(label, "Unknown")

        print(
            f"{name} ({label})"
            f" : {count:,} tweets ({percentage:.2f}%)"
        )

    # Display sample tweets
    print("\n" + "=" * 65)
    print("FIRST FIVE ORIGINAL TWEETS")
    print("=" * 65)

    for index, (label, tweet) in enumerate(
        sample_tweets, start=1
    ):

        print(f"\nTweet {index}")
        print(f"Sentiment : {label}")
        print(f"Text      : {tweet}")

    print("\n" + "=" * 65)
    print("Dataset inspection completed.")
    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()