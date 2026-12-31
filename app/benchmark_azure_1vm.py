"""
CST435 Assignment 2 - Azure single-VM benchmark

Re-runs the 1-worker case with worker-2 (VM2) stopped, so the job uses one
computer only. The 2-VM results already in benchmark_azure_results are kept,
and the summary and graphs are rebuilt from the combined data.

Before running:
- worker-2 on VM2 is stopped (docker compose -f docker-compose.cloud-vm2.yml stop)
- benchmark_azure_2vm.py is in the same folder (its job and graph functions are reused)

Run on VM1 from ~/CST435-Assignment2:
    python3 benchmark_azure_1vm.py
"""

import csv
import json
import statistics
import sys
import urllib.request

import benchmark_azure_2vm as base

VM1_IP = base.MASTER_IP  # 10.0.0.4


def check_single_worker():
    with urllib.request.urlopen(base.MASTER_URL, timeout=10) as response:
        cluster = json.loads(response.read())
    alive = [w for w in cluster.get("workers", []) if w.get("state") == "ALIVE"]
    print(f"Alive Spark workers: {len(alive)}")
    for w in alive:
        print(f" - {w.get('id')}: host {w.get('host')}, {w.get('cores')} core(s), {w.get('memory')} MB")
    if len(alive) != 1 or alive[0].get("host") != VM1_IP:
        sys.exit("ERROR: exactly one worker on 10.0.0.4 must be ALIVE. Stop worker-2 on VM2 and wait 60 s.")


def run_on_vm1(dataset_size):
    """Run the job with one executor core and confirm the executor is on VM1."""
    command = base.SPARK_SUBMIT_BASE + [
        "--total-executor-cores", "1", base.APP_FILE, str(dataset_size),
    ]
    result = base.subprocess.run(command, capture_output=True, text=True)
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        print(output)
        raise RuntimeError(f"Spark job failed for {dataset_size}% dataset.")

    added = [line for line in output.splitlines() if "Executor added" in line]
    if len(added) != 1 or VM1_IP not in added[0]:
        print(output)
        raise RuntimeError(f"Expected one executor on {VM1_IP}, got: {added}")
    if "Lost task" in output:
        print(output)
        raise RuntimeError("A task was lost during the run, so the timing is not valid.")

    match = base.TIME_RE.search(output)
    if not match:
        print(output)
        raise RuntimeError("TIME_S value was not found in Spark output.")
    return float(match.group(1))


def main():
    with open(base.RAW_FILE, newline="") as f:
        old_rows = list(csv.DictReader(f))
    two_vm_rows = [r for r in old_rows if r["Workers"] == "2"]
    if len(two_vm_rows) != len(base.DATASET_SIZES) * base.DEFAULT_REPEATS:
        sys.exit(f"ERROR: expected 15 two-VM rows in {base.RAW_FILE}, found {len(two_vm_rows)}.")

    check_single_worker()
    print("\n========== 1 VM (worker-2 stopped) ==========")

    one_vm_rows = []
    for size in base.DATASET_SIZES:
        print(f"\nDataset: {size}%")
        print("Warm-up 1/1")
        run_on_vm1(size)
        for run in range(1, base.DEFAULT_REPEATS + 1):
            t = run_on_vm1(size)
            print(f"Measured run {run}/{base.DEFAULT_REPEATS}: {t:.3f} s")
            one_vm_rows.append({"Workers": 1, "Dataset": f"{size}%", "Run": run, "Execution_Time_s": t})

    raw = one_vm_rows + [
        {**r, "Workers": 2, "Run": int(r["Run"]), "Execution_Time_s": float(r["Execution_Time_s"])}
        for r in two_vm_rows
    ]
    base.save_raw_results(raw)

    summary = []
    for workers in base.WORKER_COUNTS:
        for size in base.DATASET_SIZES:
            times = [r["Execution_Time_s"] for r in raw
                     if r["Workers"] == workers and r["Dataset"] == f"{size}%"]
            summary.append({"Workers": workers, "Dataset": f"{size}%",
                            "Median_Time_s": round(statistics.median(times), 3),
                            "Speedup": "", "Efficiency_Percent": ""})
    base.calculate_metrics(summary)
    base.save_summary(summary)
    base.make_graphs(summary)

    print("\n====================================")
    print(" 1-VM BENCHMARK COMPLETED")
    print("====================================")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
