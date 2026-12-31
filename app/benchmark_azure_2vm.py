"""
CST435 Assignment 2 - Azure Spark Benchmarking Script

Run this script on the Azure VM that hosts the Spark master.
Both Spark workers should already be running and registered with the master.

Experiments:
- 1 and 2 total Spark executor cores (one core per worker)
- 25%, 50%, and 100% Sentiment140 datasets
- 1 warm-up run per configuration and dataset
- 5 measured runs per configuration and dataset

Outputs:
- benchmark_azure_raw.csv
- benchmark_azure_summary.csv
- benchmark_azure_performance_graphs.png
"""

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DATASET_SIZES = [25, 50, 100]
WORKER_COUNTS = [1, 2]
WARMUP_RUNS = 1
DEFAULT_REPEATS = 5

RESULTS_DIR = Path("benchmark_azure_results")
RAW_FILE = RESULTS_DIR / "benchmark_azure_raw.csv"
SUMMARY_FILE = RESULTS_DIR / "benchmark_azure_summary.csv"
GRAPH_FILE = RESULTS_DIR / "benchmark_azure_performance_graphs.png"

MASTER_URL = "http://localhost:8080/json/"
MASTER_IP = "10.0.0.4"  # private IP of the VM running spark-master (MY_IP in docker/.env)
TIME_RE = re.compile(r"TIME_S:\s*([0-9.]+(?:[eE][-+]?[0-9]+)?)")

# This assumes the same container names and paths as the existing project.
# Run this script on the Azure VM that hosts the spark-master container.
SPARK_SUBMIT_BASE = [
    "docker", "exec", "spark-master",
    "/opt/spark/bin/spark-submit",
    "--master", f"spark://{MASTER_IP}:7077",
    "--conf", f"spark.driver.host={MASTER_IP}",
    "--executor-cores", "1",
    "--py-files",
    "/opt/spark-apps/preprocessing.py,/opt/spark-apps/spark_input.py",
]
APP_FILE = "/opt/spark-apps/word_analysis.py"


def check_cluster():
    print("Checking Azure Spark cluster...")
    subprocess.run(["docker", "ps"], check=True)

    try:
        with urllib.request.urlopen(MASTER_URL, timeout=10) as response:
            cluster = json.loads(response.read())
    except Exception as exc:
        raise RuntimeError(
            f"Cannot access the Spark master API at {MASTER_URL}. "
            "Check that port 8080 is published on this VM and the master is running."
        ) from exc

    alive_workers = [
        worker for worker in cluster.get("workers", [])
        if worker.get("state") == "ALIVE"
    ]

    print(f"Alive Spark workers detected: {len(alive_workers)}")
    for worker in alive_workers:
        print(
            f" - {worker.get('id', 'unknown')}: "
            f"{worker.get('cores', '?')} cores, "
            f"{worker.get('memory', '?')} MB memory"
        )

    if len(alive_workers) < 2:
        raise RuntimeError(
            "Two Spark workers must be ALIVE before benchmarking. "
            "Start/check the worker on each Azure VM, then run this script again."
        )


def run_spark_job(dataset_size, worker_count):
    command = SPARK_SUBMIT_BASE + [
        "--total-executor-cores", str(worker_count),
        APP_FILE,
        str(dataset_size),
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:
        print(output)
        raise RuntimeError(
            f"Spark job failed for {dataset_size}% dataset "
            f"with {worker_count} total executor core(s)."
        )

    executors = output.count("Executor added")
    if executors != worker_count:
        print(output)
        raise RuntimeError(
            f"Expected {worker_count} executor(s) but Spark started {executors}."
        )
    if "Lost task" in output:
        print(output)
        raise RuntimeError("A task was lost during the run, so the timing is not valid.")

    match = TIME_RE.search(output)
    if not match:
        print(output)
        raise RuntimeError("TIME_S value was not found in Spark output.")

    return float(match.group(1))


def save_raw_results(rows):
    with open(RAW_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["Workers", "Dataset", "Run", "Execution_Time_s"],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_summary(rows):
    with open(SUMMARY_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Workers", "Dataset", "Median_Time_s",
                "Speedup", "Efficiency_Percent",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def calculate_metrics(summary):
    for dataset_size in DATASET_SIZES:
        baseline = next(
            row["Median_Time_s"] for row in summary
            if row["Workers"] == 1
            and row["Dataset"] == f"{dataset_size}%"
        )

        for row in summary:
            if row["Dataset"] != f"{dataset_size}%":
                continue

            speedup = baseline / row["Median_Time_s"]
            efficiency = speedup / row["Workers"] * 100
            row["Speedup"] = round(speedup, 4)
            row["Efficiency_Percent"] = round(efficiency, 2)


def make_graphs(summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is not installed. Install it using: python3 -m pip install matplotlib")
        return

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    ax = axes[0]
    for worker_count in WORKER_COUNTS:
        times = [
            next(
                row["Median_Time_s"] for row in summary
                if row["Workers"] == worker_count
                and row["Dataset"] == f"{size}%"
            )
            for size in DATASET_SIZES
        ]
        ax.plot(
            DATASET_SIZES, times, marker="o", linewidth=2,
            label=f"{worker_count} worker(s)",
        )
    ax.set_title("Execution Time vs Dataset Size")
    ax.set_xlabel("Dataset Size (%)")
    ax.set_ylabel("Median Execution Time (seconds)")
    ax.set_xticks(DATASET_SIZES)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    speedups = [
        next(
            row["Speedup"] for row in summary
            if row["Workers"] == worker_count and row["Dataset"] == "100%"
        )
        for worker_count in WORKER_COUNTS
    ]
    ax.plot(WORKER_COUNTS, speedups, marker="o", linewidth=2, label="Actual speedup")
    ax.plot(WORKER_COUNTS, WORKER_COUNTS, linestyle="--", label="Ideal speedup")
    ax.set_title("Speedup vs Number of Workers")
    ax.set_xlabel("Number of Workers")
    ax.set_ylabel("Speedup (x)")
    ax.set_xticks(WORKER_COUNTS)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    efficiencies = [
        next(
            row["Efficiency_Percent"] for row in summary
            if row["Workers"] == worker_count and row["Dataset"] == "100%"
        )
        for worker_count in WORKER_COUNTS
    ]
    ax.plot(WORKER_COUNTS, efficiencies, marker="o", linewidth=2, label="Actual efficiency")
    ax.axhline(100, linestyle="--", label="Ideal efficiency")
    ax.set_title("Efficiency vs Number of Workers")
    ax.set_xlabel("Number of Workers")
    ax.set_ylabel("Efficiency (%)")
    ax.set_xticks(WORKER_COUNTS)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(GRAPH_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Graph saved: {GRAPH_FILE}")


def main():
    parser = argparse.ArgumentParser(description="CST435 Azure Spark Benchmarking")
    parser.add_argument(
        "--repeats", type=int, default=DEFAULT_REPEATS,
        help="Number of measured runs per configuration",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        sys.exit("ERROR: Repeats must be at least 1.")

    RESULTS_DIR.mkdir(exist_ok=True)
    check_cluster()

    raw_results = []
    summary_results = []

    print("\n====================================")
    print(" CST435 AZURE SPARK PERFORMANCE TEST")
    print("====================================")

    for worker_count in WORKER_COUNTS:
        print(f"\n========== {worker_count} WORKER(S) ==========")

        for dataset_size in DATASET_SIZES:
            print(f"\nDataset: {dataset_size}%")

            for warmup in range(WARMUP_RUNS):
                print(f"Warm-up {warmup + 1}/{WARMUP_RUNS}")
                run_spark_job(dataset_size, worker_count)

            measured_times = []
            for run_number in range(1, args.repeats + 1):
                print(f"Measured run {run_number}/{args.repeats}")
                execution_time = run_spark_job(dataset_size, worker_count)
                measured_times.append(execution_time)

                raw_results.append({
                    "Workers": worker_count,
                    "Dataset": f"{dataset_size}%",
                    "Run": run_number,
                    "Execution_Time_s": execution_time,
                })
                save_raw_results(raw_results)
                print(f"Execution time: {execution_time:.3f} seconds")

            median_time = statistics.median(measured_times)
            summary_results.append({
                "Workers": worker_count,
                "Dataset": f"{dataset_size}%",
                "Median_Time_s": round(median_time, 3),
                "Speedup": "",
                "Efficiency_Percent": "",
            })
            print(f"Median execution time: {median_time:.3f} seconds")
            save_summary(summary_results)

    calculate_metrics(summary_results)
    save_raw_results(raw_results)
    save_summary(summary_results)
    make_graphs(summary_results)

    print("\n====================================")
    print(" AZURE BENCHMARK COMPLETED")
    print("====================================")
    print(f"Raw results: {RAW_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Graphs: {GRAPH_FILE}")


if __name__ == "__main__":
    main()
