
"""
CST435 Assignment 2 - Spark Benchmarking Script

Evaluates the performance of the distributed word-frequency
analysis application using Apache Spark and Docker.

Experiments:
- 1 and 2 Spark workers
- 25%, 50%, and 100% Sentiment140 datasets
- 1 warm-up run per configuration
- 5 measured runs per configuration

Outputs:
- benchmark_raw.csv
- benchmark_summary.csv
- performance_graphs.png
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import json

from pathlib import Path

# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

DATASET_SIZES = [25, 50, 100]
WORKER_COUNTS = [1, 2]

WARMUP_RUNS = 1
DEFAULT_REPEATS = 5

RESULTS_DIR = Path("benchmark_results")

RAW_FILE = RESULTS_DIR / "benchmark_raw.csv"
SUMMARY_FILE = RESULTS_DIR / "benchmark_summary.csv"
GRAPH_FILE = RESULTS_DIR / "performance_graphs.png"

MASTER_URL = "http://localhost:8080/json/"

TIME_RE = re.compile(
    r"TIME_S:\s*([0-9.]+(?:[eE][-+]?[0-9]+)?)"
)

COMPOSE_FILE = "docker/docker-compose.yml"

SPARK_COMMAND = [
    "docker",
    "exec",
    "spark-master",
    "/opt/spark/bin/spark-submit",
    "--master",
    "spark://spark-master:7077",
    "--py-files",
    "/opt/spark-apps/preprocessing.py,"
    "/opt/spark-apps/spark_input.py",
    "/opt/spark-apps/word_analysis.py"
]


# --------------------------------------------------
# CHECK DOCKER CLUSTER
# --------------------------------------------------

def check_docker():

    print("Checking Docker containers...")

    subprocess.run(
        ["docker", "compose", "-f", COMPOSE_FILE, "ps"],
        check=True
    )


def configure_workers(worker_count):

    print(f"\nConfiguring {worker_count} worker(s)...")

    if worker_count == 1:

        command = [
            "docker", "compose",
            "-f", COMPOSE_FILE,
            "stop", "spark-worker-2"
        ]

    else:

        command = [
            "docker", "compose",
            "-f", COMPOSE_FILE,
            "start", "spark-worker-2"
        ]

    subprocess.run(command, check=True)

    # Wait until the expected workers register with Spark.
    expected_workers = worker_count

    for attempt in range(30):

        try:

            with urllib.request.urlopen(
                MASTER_URL, timeout=5
            ) as response:

                cluster = json.loads(response.read())

            alive_workers = sum(
                1 for worker in cluster.get("workers", [])
                if worker.get("state") == "ALIVE"
            )

            if alive_workers == expected_workers:

                print(
                    f"Spark cluster ready: "
                    f"{alive_workers} worker(s) alive."
                )

                return

        except Exception:
            pass

        time.sleep(2)

    raise RuntimeError(
        f"Expected {expected_workers} workers, "
        "but Spark did not reach the required configuration."
    )


# --------------------------------------------------
# RUN SPARK APPLICATION
# --------------------------------------------------

def run_spark_job(dataset_size):

    command = SPARK_COMMAND + [str(dataset_size)]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:

        print(output)

        raise RuntimeError(
            f"Spark job failed for {dataset_size}% dataset."
        )

    match = TIME_RE.search(output)

    if not match:

        print(output)

        raise RuntimeError(
            "TIME_S value was not found in Spark output."
        )

    return float(match.group(1))


# --------------------------------------------------
# SAVE RAW RESULTS
# --------------------------------------------------

def save_raw_results(rows):

    with open(RAW_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Workers",
                "Dataset",
                "Run",
                "Execution_Time_s"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# SAVE SUMMARY RESULTS
# --------------------------------------------------

def save_summary(summary):

    with open(SUMMARY_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Workers",
                "Dataset",
                "Median_Time_s",
                "Speedup",
                "Efficiency_Percent"
            ]
        )

        writer.writeheader()
        writer.writerows(summary)


# --------------------------------------------------
# CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

def calculate_metrics(summary):

    for dataset_size in DATASET_SIZES:

        baseline = next(
            row["Median_Time_s"]
            for row in summary
            if row["Workers"] == 1
            and row["Dataset"] == f"{dataset_size}%"
        )

        for row in summary:

            if row["Dataset"] != f"{dataset_size}%":
                continue

            workers = row["Workers"]

            speedup = baseline / row["Median_Time_s"]

            efficiency = speedup / workers * 100

            row["Speedup"] = round(speedup, 4)

            row["Efficiency_Percent"] = round(
                efficiency, 2
            )


# --------------------------------------------------
# GENERATE PERFORMANCE GRAPHS
# --------------------------------------------------

def make_graphs(summary):

    try:

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except ImportError:

        print(
            "\nMatplotlib is not installed. "
            "Run: pip install matplotlib"
        )

        return

    datasets = DATASET_SIZES
    workers = WORKER_COUNTS

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5)
    )

    # 1. Execution time vs dataset size

    ax = axes[0]

    for worker in workers:

        times = [
            next(
                row["Median_Time_s"]
                for row in summary
                if row["Workers"] == worker
                and row["Dataset"] == f"{size}%"
            )
            for size in datasets
        ]

        ax.plot(
            datasets,
            times,
            marker="o",
            linewidth=2,
            label=f"{worker} worker(s)"
        )

    ax.set_title("Execution Time vs Dataset Size")
    ax.set_xlabel("Dataset Size (%)")
    ax.set_ylabel("Median Execution Time (seconds)")
    ax.set_xticks(datasets)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Speedup vs number of workers (100% dataset)

    ax = axes[1]

    speedups = [
        next(
            row["Speedup"]
            for row in summary
            if row["Workers"] == worker
            and row["Dataset"] == "100%"
        )
        for worker in workers
    ]

    ax.plot(
        workers,
        speedups,
        marker="o",
        linewidth=2,
        label="Actual speedup"
    )

    ax.plot(
        workers,
        workers,
        linestyle="--",
        label="Ideal speedup"
    )

    ax.set_title("Speedup vs Number of Workers")
    ax.set_xlabel("Number of Workers")
    ax.set_ylabel("Speedup (x)")
    ax.set_xticks(workers)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Efficiency vs number of workers (100% dataset)

    ax = axes[2]

    efficiencies = [
        next(
            row["Efficiency_Percent"]
            for row in summary
            if row["Workers"] == worker
            and row["Dataset"] == "100%"
        )
        for worker in workers
    ]

    ax.plot(
        workers,
        efficiencies,
        marker="o",
        linewidth=2,
        label="Actual efficiency"
    )

    ax.axhline(
        100,
        linestyle="--",
        label="Ideal efficiency"
    )

    ax.set_title("Efficiency vs Number of Workers")
    ax.set_xlabel("Number of Workers")
    ax.set_ylabel("Efficiency (%)")
    ax.set_xticks(workers)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        GRAPH_FILE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGraph saved: {GRAPH_FILE}")


# --------------------------------------------------
# MAIN BENCHMARKING PROCESS
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="CST435 Spark Benchmarking"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of measured runs per configuration"
    )

    args = parser.parse_args()

    if args.repeats < 1:

        sys.exit("ERROR: Repeats must be at least 1.")

    RESULTS_DIR.mkdir(exist_ok=True)

    raw_results = []
    summary_results = []

    check_docker()

    print("\n====================================")
    print(" CST435 SPARK PERFORMANCE EVALUATION")
    print("====================================")

    try:

        for worker_count in WORKER_COUNTS:

            print(
                f"\n========== {worker_count} WORKER(S) =========="
            )

            configure_workers(worker_count)

            for dataset_size in DATASET_SIZES:

                print(
                    f"\nDataset: {dataset_size}%"
                )

                # Warm-up runs

                for warmup in range(WARMUP_RUNS):

                    print(
                        f"Warm-up {warmup + 1}/{WARMUP_RUNS}"
                    )

                    run_spark_job(dataset_size)

                # Measured runs

                measured_times = []

                for run_number in range(
                    1, args.repeats + 1
                ):

                    print(
                        f"Measured run "
                        f"{run_number}/{args.repeats}"
                    )

                    execution_time = run_spark_job(
                        dataset_size
                    )

                    measured_times.append(execution_time)

                    raw_results.append({
                        "Workers": worker_count,
                        "Dataset": f"{dataset_size}%",
                        "Run": run_number,
                        "Execution_Time_s": execution_time
                    })

                    # Save progress after each successful run.
                    save_raw_results(raw_results)

                    print(
                        f"Execution time: "
                        f"{execution_time:.3f} seconds"
                    )

                median_time = statistics.median(
                    measured_times
                )

                summary_results.append({
                    "Workers": worker_count,
                    "Dataset": f"{dataset_size}%",
                    "Median_Time_s": round(median_time, 3),
                    "Speedup": "",
                    "Efficiency_Percent": ""
                })

                print(
                    f"Median execution time: "
                    f"{median_time:.3f} seconds"
                )

                save_summary(summary_results)

        # Calculate speedup and efficiency

        calculate_metrics(summary_results)

        save_raw_results(raw_results)
        save_summary(summary_results)

        # Generate graphs

        make_graphs(summary_results)

        print("\n====================================")
        print(" BENCHMARK COMPLETED")
        print("====================================")

        print(f"Raw results: {RAW_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        print(f"Graphs: {GRAPH_FILE}")

    finally:

        # Restore both workers after the experiment.
        print("\nRestoring both Spark workers...")

        subprocess.run(
            [
                "docker", "compose",
                "-f", COMPOSE_FILE,
                "start", "spark-worker-2"
            ],
            check=False
        )


if __name__ == "__main__":
    main()
