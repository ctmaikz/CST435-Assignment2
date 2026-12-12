"""
CST435 - Parallel and Cloud Computing
Assignment 2 - Distributed word-frequency analysis
PySpark RDD MapReduce job on the prepared Sentiment140 datasets.

Usage:
  spark-submit --py-files /opt/spark-apps/preprocessing.py,/opt/spark-apps/spark_input.py \
      /opt/spark-apps/word_analysis.py <25|50|100> [output_dir]

    25|50|100  : dataset percentage (tweets_25.csv, tweets_50.csv or tweets_100.csv)
    output_dir : optional folder for the results file (e.g. /opt/spark-output)
"""
import os
import sys
import time

from pyspark.sql import SparkSession

from spark_input import load_tokens

# Split the input CSV into chunks of at most 16 MB, so even the 31 MB
# 25% file is divided into several tasks that the workers can share.
# The same value is used for every worker setting, so comparisons stay fair.
MAX_PARTITION_MB = 16

TWEET_KEY = "#tweets"  # special key for counting tweets; cannot clash with a real word


def top20(rdd):
    """Top 20 by count; ties broken alphabetically so output is deterministic."""
    return rdd.takeOrdered(20, key=lambda kv: (-kv[1], kv[0]))


def map_record(record):
    """MAP: one ((label, word), 1) pair per token, plus one ((label, TWEET_KEY), 1)
    per tweet, so tweet counts come out of the same single pass over the data."""
    label, tokens = record
    return [((label, TWEET_KEY), 1)] + [((label, w), 1) for w in tokens]


def main():
    size = int(sys.argv[1])
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    spark = SparkSession.builder.appName("Sentiment140WordFrequency").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.files.maxPartitionBytes", str(MAX_PARTITION_MB * 1024 * 1024))

    start = time.perf_counter()

    # INPUT + PREPROCESSING: RDD of (label, [tokens]) with labels "0" and "4"
    records = load_tokens(spark, size)
    partitions = records.getNumPartitions()

    # MAP (flatMap) and REDUCE (reduceByKey); cache the small reduced result
    by_label = records.flatMap(map_record).reduceByKey(lambda a, b: a + b).cache()

    # RESULTS: tweet counts per label, then overall, positive and negative word counts
    label_counts = dict(by_label.filter(lambda kv: kv[0][1] == TWEET_KEY)
                        .map(lambda kv: (kv[0][0], kv[1])).collect())
    words = by_label.filter(lambda kv: kv[0][1] != TWEET_KEY)
    overall = words.map(lambda kv: (kv[0][1], kv[1])).reduceByKey(lambda a, b: a + b)
    positive = words.filter(lambda kv: kv[0][0] == "4").map(lambda kv: (kv[0][1], kv[1]))
    negative = words.filter(lambda kv: kv[0][0] == "0").map(lambda kv: (kv[0][1], kv[1]))

    results = {
        "Overall": top20(overall),
        "Positive tweets": top20(positive),
        "Negative tweets": top20(negative),
    }
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 45)
    print("Sentiment140 Word Frequency (PySpark)")
    print("=" * 45)
    print(f"Dataset    : tweets_{size}.csv ({size}%)")
    print(f"Tweets     : {sum(label_counts.values())} "
          f"(negative {label_counts.get('0', 0)}, positive {label_counts.get('4', 0)})")
    print(f"Partitions : {partitions}")
    print(f"Spark mode : {spark.sparkContext.master}")
    lines = []
    for title, rows in results.items():
        lines.append(f"\nTop 20 - {title}")
        for rank, (word, count) in enumerate(rows, 1):
            lines.append(f"{rank:>2}. {word:<15} {count}")
    print("\n".join(lines))
    print(f"\nTIME_S: {elapsed:.3f}")

    if output_dir:
        out = os.path.join(output_dir, f"top_words_{size}.txt")
        with open(out, "w") as f:
            f.write("\n".join(lines).strip() + "\n")
        print(f"Saved      : {out}")

    spark.stop()


if __name__ == "__main__":
    main()
