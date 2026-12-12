# Distributed Word-Frequency Analysis (PySpark)

## 1. Overview

This document describes the PySpark application used for distributed
word-frequency analysis of the prepared Sentiment140 datasets.

The application is implemented in:

```text
app/word_analysis.py
```

It loads a prepared dataset, applies the shared preprocessing function,
counts word occurrences using the MapReduce model on a Spark standalone
cluster, and reports the top 20 words overall and for each sentiment.

## 2. Dependencies

| Module | Purpose |
|---|---|
| app/preprocessing.py | Text cleaning and tokenization |
| app/spark_input.py | Dataset loading and distributed preprocessing |
| app/word_analysis.py | MapReduce word counting and result output |

Both helper modules are shipped to the Spark executors with `--py-files`.

## 3. Running the Application

Start the cluster from the docker directory.

```cmd
cd docker
docker compose up -d
```

Submit the job for a selected dataset size (25, 50 or 100).

```cmd
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --py-files /opt/spark-apps/preprocessing.py,/opt/spark-apps/spark_input.py /opt/spark-apps/word_analysis.py 100 /opt/spark-output
```

| Argument | Description |
|---|---|
| 25, 50 or 100 | Dataset percentage (tweets_25.csv, tweets_50.csv, tweets_100.csv) |
| /opt/spark-output | Optional. Saves the top-20 results as CSV files |

## 4. Processing Pipeline

| Stage | Spark operation | Description |
|---|---|---|
| Input | `spark.read.csv` | Read the prepared CSV into partitions |
| Preprocessing | `map` | Convert each record to (label, tokens) |
| Map | `flatMap` | Emit ((label, word), 1) for every token |
| Shuffle and Reduce | `reduceByKey` | Sum counts for each (label, word) key |
| Cache | `cache` | Keep the reduced result in memory for reuse |
| Results | `reduceByKey`, `filter`, `takeOrdered` | Produce overall, positive and negative top 20 |

The map step also emits one ((label, "#tweets"), 1) pair per tweet, so the
number of tweets per sentiment is counted in the same pass over the data.

Only the reduced result is cached. It is much smaller than the mapped
pairs, which keeps memory usage within the 1 GB available to each worker.

## 5. Partitioning

The maximum input partition size is set to 16 MB.

| Dataset | File size | Partitions |
|---|---:|---:|
| 25% | 30.99 MB | 2 |
| 50% | 61.92 MB | 4 |
| 100% | 123.89 MB | 8 |

The same partition size is used for every worker configuration, so
performance comparisons remain fair.

## 6. Output

The terminal output shows the dataset, tweet counts, number of partitions,
Spark master, the three top-20 lists and the processing time.

```text
TIME_S: 66.368
```

`TIME_S` measures the time from loading the dataset to obtaining all
results, excluding SparkSession startup.

When an output directory is given, the results are saved as:

```text
output/spark/<size>/overall.csv
output/spark/<size>/positive.csv
output/spark/<size>/negative.csv
```

Each file contains the columns `word,count`, sorted by descending
frequency and then alphabetically.

Charts can be generated from these files using:

```cmd
python app\charts.py --source spark
```

## 7. Validation

The Spark results were compared with the sequential reference results
produced by `app/reference_analysis.py`.

| Dataset | Tweets | Negative | Positive | Top-20 match |
|---|---:|---:|---:|---|
| 25% | 400,000 | 200,000 | 200,000 | Yes |
| 50% | 800,000 | 400,000 | 400,000 | Yes |
| 100% | 1,600,000 | 800,000 | 800,000 | Yes |

Example (100% dataset, overall):

| Rank | Word | Count |
|---:|---|---:|
| 1 | not | 108,697 |
| 2 | now | 93,981 |
| 3 | good | 91,314 |

The identical results confirm that the distributed implementation
produces the same output as the sequential implementation.

## 8. Running with 1 or 2 Workers

The cluster starts with two workers. To run with one worker, stop the
second worker before submitting the job.

```cmd
cd docker
docker compose stop spark-worker-2
```

To return to two workers:

```cmd
docker compose start spark-worker-2
```

After stopping or starting a worker, wait about 10 seconds and confirm
the number of ALIVE workers at http://localhost:8080 before submitting
the next job.

Check the job log to confirm the configuration:

- The number of `Executor added` lines equals the number of workers.
- No `Lost task` messages appear.

Record the value printed after `TIME_S`. The output directory argument is
not needed for timed runs, because `TIME_S` is measured before the result
files are saved.
