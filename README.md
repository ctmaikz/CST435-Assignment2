# CST435 Assignment 2: Distributed Word-Frequency Analysis with Apache Spark and Docker

PySpark MapReduce job that finds the top 20 words (overall, positive and negative) in the Sentiment140 dataset, run on a Spark standalone cluster in Docker.

## Requirements

- Docker (Docker Desktop on Windows, or Docker Engine on Linux)
- Python 3.8+ on the host (for the dataset and benchmark scripts)

## 1. Get the dataset

Download the prepared datasets from [Google Drive](https://drive.google.com/drive/folders/1YC_kjkCbrJmz1B-IvzArjMJe-WOxNGPL?usp=sharing) into the `dataset/` folder, then check them:

```bash
python app/verify.py
```

All 24 checks should pass.

## 2. Start the local cluster

From the repository root:

```bash
cd docker
docker compose up -d
docker ps
```

Open <http://localhost:8080> and check that two workers are ALIVE.

## 3. Run the word-frequency job

```bash
docker exec spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --py-files /opt/spark-apps/preprocessing.py,/opt/spark-apps/spark_input.py \
  /opt/spark-apps/word_analysis.py 100 /opt/spark-output
```

- `100` is the dataset size in percent (`25`, `50` or `100`).
- `/opt/spark-output` saves the three top-20 lists as CSV files in `output/`.

The job prints the tweet counts, the number of partitions, `TIME_S` (execution time) and the top-20 lists.

## 4. Run on Azure (two VMs)

1. Create two Ubuntu 22.04 VMs in the same virtual network and install Docker Engine on both.
2. Clone this repository and download the dataset on **both** VMs.
3. On each VM, create `docker/.env` with its private IP (`MY_IP=...`). On VM2, also add `MASTER_IP=<VM1 private IP>`.
4. Start the containers:

   ```bash
   # VM1: master + worker-1
   docker compose -f docker/docker-compose.cloud-vm1.yml up -d
   # VM2: worker-2
   docker compose -f docker/docker-compose.cloud-vm2.yml up -d
   ```

5. On VM1, submit the job as in step 3, with `--master spark://<VM1 private IP>:7077`.

## 5. Run the benchmark

From the repository root:

```bash
# Local: 1 worker vs 2 workers
python app/benchmark.py

# Azure, on VM1
python3 app/benchmark_azure_2vm.py   # both workers running
python3 app/benchmark_azure_1vm.py   # stop worker-2 on VM2 first
```

Each script does 1 warm-up run and 5 timed runs per configuration and dataset size, and saves a raw CSV, a summary CSV (median time, speedup, efficiency) and a graph.

## 6. Check the results

```bash
python app/reference_analysis.py
```

This computes the same top-20 lists sequentially, so you can compare them with the Spark output.

## Stop the cluster

```bash
cd docker
docker compose down
```
