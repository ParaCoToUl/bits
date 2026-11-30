#!/usr/bin/env python3
"""Score the default parameters of the bits library against the measurements of the bits paper.

For every measured GPU, the script

1. compiles the kernels of the library for the GPU's architecture to learn how many registers each
   kernel instance needs there (this decides how many thread blocks fit on an SM),
2. asks `bits-bench plan` which parameters the library would use for every problem that was
   measured on that GPU (no GPU is needed for this), and
3. looks up the time measured with those parameters and divides it by the best time measured with
   any parameters ("slowdown"; 1.0 means the default is the best measured configuration).

The measurements are the parameter sweeps (scripts/mean-time-with-slowdown.csv) and the
application runs (data/application-scaling) in the replication package of the paper
(https://github.com/jiriklepl/bits-knn-jpdc2024), a checkout of which is given by
--replication-package. For comparison, the script also scores the best fixed parameters per GPU
(scripts/optima-fixed-max_slowdown.csv, the fixed parametrization discussed in the paper) in the
same way.

Caveats: the measured kernels were built by another compiler version, so their registers can
differ from the ones compiled here; the V100 architecture (sm_70) is no longer supported by current
CUDA toolkits, so sm_75 stands in for it; the SM counts and cache sizes below are from public
specifications (replace them with `bits-bench describe` run on the GPU itself).
"""
import argparse
import concurrent.futures
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LIBRARY = HERE.parent

MIB = 1024 * 1024

# measured GPU -> architecture and characteristics (see the caveats above)
GPUS = {
    "V100": dict(arch="sm_75", sm_count=80, max_threads_per_sm=2048, max_blocks_per_sm=32,
                 shared_mem_per_sm=96 * 1024, l2_cache_bytes=6 * MIB),
    "A100": dict(arch="sm_80", sm_count=108, max_threads_per_sm=2048, max_blocks_per_sm=32,
                 shared_mem_per_sm=164 * 1024, l2_cache_bytes=40 * MIB),
    "H100": dict(arch="sm_90", sm_count=114, max_threads_per_sm=2048, max_blocks_per_sm=32,
                 shared_mem_per_sm=228 * 1024, l2_cache_bytes=50 * MIB),
    "L40": dict(arch="sm_89", sm_count=142, max_threads_per_sm=1536, max_blocks_per_sm=24,
                shared_mem_per_sm=100 * 1024, l2_cache_bytes=96 * MIB),
    "RTX-PRO-6000": dict(arch="sm_120", sm_count=188, max_threads_per_sm=1536,
                         max_blocks_per_sm=24, shared_mem_per_sm=100 * 1024,
                         l2_cache_bytes=128 * MIB),
}
HOSTS = {"volta05": "V100", "ampere02": "A100", "hopper01": "H100", "ampere01": "L40",
         "bw01": "RTX-PRO-6000"}
TOKEN_SAMPLING_ROWS = {"small": 8, "middle": 128, "large": 512}


def geomean(values):
    return float(np.exp(np.log(values).mean()))


# --- registers of the kernels on each architecture -------------------------------------------------

def compile_registers(nvcc, arch, source, defines, generated, output):
    """Compile one kernel set for `arch` and keep the ptxas report (cached in `output`)."""
    if not output.exists():
        command = [nvcc, "-std=c++20", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr",
                   f"-arch={arch}", f"-I{LIBRARY / 'src'}", f"-I{generated}", "-Xptxas", "-v",
                   *[f"-D{d}" for d in defines], "-c", str(source), "-o", "/dev/null"]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{' '.join(command)}\n{result.stdout}{result.stderr}")
        output.write_text(result.stdout + result.stderr)
    return output.read_text()


def kernel_registers(report):
    """(mangled kernel name, registers, stack bytes) of every kernel in a ptxas report."""
    return [(name, int(registers), int(stack)) for name, stack, registers in re.findall(
        r"Compiling entry function '([^']+)'.*?(\d+) bytes stack frame.*?Used (\d+) registers",
        report, re.S)]


def describe_gpu(name, nvcc, generated, work, jobs):
    """Write the device description of a measured GPU and return its path."""
    gpu = GPUS[name]
    select_sets = re.findall(r"BITS_SELECT_KERNEL_SET\((\d+), (\d+)\)",
                             (generated / "select_kernel_sets.def").read_text())
    fused_sets = re.findall(r"BITS_FUSED_KERNEL_SET\((\d+)\)",
                            (generated / "fused_kernel_sets.def").read_text())

    tasks = []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for block, items in select_sets:
            tasks.append(pool.submit(
                compile_registers, nvcc, gpu["arch"], LIBRARY / "src" / "select_kernels.cu",
                [f"BITS_SELECT_BLOCK_SIZE={block}", f"BITS_SELECT_ITEMS_PER_THREAD={items}"],
                generated, work / f"{gpu['arch']}-select-{block}-{items}.txt"))
        for k in fused_sets:
            tasks.append(pool.submit(
                compile_registers, nvcc, gpu["arch"], LIBRARY / "src" / "fused_kernels.cu",
                [f"BITS_FUSED_K={k}"], generated, work / f"{gpu['arch']}-fused-{k}.txt"))
        reports = [task.result() for task in tasks]

    lines = [f"# {name} (compiled for {gpu['arch']})"]
    lines += [f"{key} {value}" for key, value in gpu.items() if key != "arch"]
    for report in reports:
        for kernel, registers, stack in kernel_registers(report):
            select = re.search(r"select_kernelILb(\d)ELb\dELm(\d+)ELm(\d+)ELm(\d+)E", kernel)
            fused = re.search(r"fused_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi\d+ELi(\d+)ELi(\d+)E",
                              kernel)
            if select:
                largest, block, batch, items = map(int, select.groups())
                lines.append(f"select {largest} {block} {batch} {block * items} {registers} {stack}")
            elif fused:
                query_regs, point_regs, dim_regs, query_threads, dim_mult, k = map(int, fused.groups())
                # the launch bounds of the kernel guarantee two thread blocks per SM
                lines.append(f"fused {query_threads} {query_regs} {point_regs} {dim_regs} {dim_mult} "
                             f"{k} {registers} 0 2")
    path = work / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def plan(bits_bench, description, problems):
    """Default parameters for a list of problem lines, as a DataFrame."""
    result = subprocess.run([bits_bench, "plan", str(description)], input="\n".join(problems) + "\n",
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    rows = [line.split(",") for line in result.stdout.strip().split("\n")[1:]]
    return pd.DataFrame(rows, columns=["problem", "a", "b", "c", "d", "p1", "p2", "p3", "p4", "p5"])


# --- measurements of the replication package ---------------------------------------------------------

def summarize(title, table, slowdown="slowdown"):
    if table.empty:
        return
    summary = table.groupby("GPU")[slowdown].agg(
        cases="size", geomean=geomean, median="median",
        p90=lambda s: s.quantile(0.9), max="max")
    print(f"\n{title}")
    print(summary.round(3).to_string())


def evaluate_select_sweep(sweep, tuned, plans):
    """bits kernel: 64 to 8192 rows of 2^19 values, k = 2 to 2048."""
    data = sweep[sweep.algorithm.isin(["bits", "bits-prefetch"])].copy()
    keys = ["GPU", "query_count", "k"]
    data["best"] = data.groupby(keys)["time"].transform("min")
    prefetch = data[data.algorithm == "bits-prefetch"]

    chosen = []
    for gpu, table in plans.items():
        table = table[table.problem == "select"]
        chosen.append(pd.DataFrame({
            "GPU": gpu, "query_count": table.a.astype(int), "k": table.c.astype(int),
            "block_size": table.p1.astype(int), "items_per_thread": table.p2.astype(int),
            "partitions": table.p3.astype(int)}))
    chosen = pd.concat(chosen).drop_duplicates()
    merged = chosen.merge(prefetch, on=keys + ["block_size", "items_per_thread"], how="left")
    merged["slowdown"] = merged.time / merged.best
    # the sweeps did not partition rows, so partitioned defaults cannot be scored here
    comparable = merged[(merged.partitions == 1) & merged.slowdown.notna()]
    print(f"\n== bits, parameter sweep: {len(comparable)} of {len(merged)} problems scored "
          f"({(merged.partitions > 1).sum()} get partitions by default, which the sweep lacks)")
    summarize("defaults of the library", comparable)

    # the best fixed parameters: one configuration per GPU for 64 rows and one for more
    tuned = tuned[tuned.algorithm == "bits-prefetch"]
    scored = []
    for _, row in tuned.iterrows():
        cases = prefetch[(prefetch.GPU == row.GPU) & (prefetch.block_size == row.block_size) &
                         (prefetch.items_per_thread == row.items_per_thread) &
                         ((prefetch.query_count == 64) if row.category == "q == 64"
                          else (prefetch.query_count >= 256))]
        scored.append(cases.assign(slowdown=cases.time / cases.best))
    tuned_scored = pd.concat(scored).merge(comparable[keys], on=keys)
    summarize("best fixed parameters per GPU (same problems)", tuned_scored)
    return comparable


def evaluate_fused_sweep(sweep, tuned, plans):
    """bits-fused kernel: 2^30 distances, 256 to 8192 queries, dimensions 4 to 16, k = 8 to 256."""
    data = sweep[sweep.algorithm == "fused-cache"].copy()
    keys = ["GPU", "query_count", "k", "dim"]
    data["best"] = data.groupby(keys)["time"].transform("min")
    config = ["block_size", "items_per_thread", "items_per_thread2", "items_per_thread3", "deg"]

    chosen = []
    for gpu, table in plans.items():
        table = table[table.problem == "fused"]
        chosen.append(pd.DataFrame({
            "GPU": gpu, "query_count": table.a.astype(int), "dim": table.c.astype(int),
            "k": table.d.astype(int), "block_size": table.p1.astype(int),
            "items_per_thread": table.p2.astype(int), "items_per_thread2": table.p3.astype(int),
            "items_per_thread3": table.p4.astype(int), "deg": table.p5.astype(int)}))
    chosen = pd.concat(chosen).drop_duplicates()
    merged = chosen.merge(data, on=keys + config, how="left")
    merged["slowdown"] = merged.time / merged.best
    comparable = merged[merged.slowdown.notna()]
    print(f"\n== bits-fused, parameter sweep: {len(comparable)} of {len(merged)} problems scored")
    summarize("defaults of the library", comparable)

    tuned = tuned[tuned.algorithm == "fused-cache"]
    scored = []
    for _, row in tuned.iterrows():
        mask = (data.GPU == row.GPU) & (data.dim >= row.items_per_thread3 * row.deg)
        for column in config:
            mask &= data[column] == row[column]
        mask &= (data.query_count >= 1024) if row.category == "q >= 1024" else (data.query_count < 1024)
        cases = data[mask]
        scored.append(cases.assign(slowdown=cases.time / cases.best))
    summarize("best fixed parameters per GPU", pd.concat(scored))
    return comparable


def nearest(value, measured):
    """The measured parameter value closest to `value` on a logarithmic scale."""
    return min(measured, key=lambda m: abs(math.log(m / value)))


def evaluate_applications(applications, plans):
    """bits with and without partitions on few long rows (the application runs)."""
    data = applications
    keys = ["GPU", "case", "k"]
    data = data.assign(best=data.groupby(keys)["seconds"].transform("min"))
    degrees = sorted(data.degree.unique())
    batches = sorted(data.items_per_thread.unique())

    scored = []
    for gpu, table in plans.items():
        table = table[table.problem == "select"]
        for _, row in table.iterrows():
            cases = data[(data.GPU == gpu) & (data.sequences == int(row.a)) &
                         (data.candidates == int(row.b)) & (data.k == int(row.c))]
            if cases.empty:
                continue
            # the runs cover a grid of split degrees and batch sizes: take the nearest point
            degree = nearest(int(row.p3), degrees)
            batch = nearest(int(row.p2), batches)
            match = cases[(cases.degree == degree) & (cases.block_size == int(row.p1)) &
                          (cases.items_per_thread == batch)]
            for _, case in match.iterrows():
                scored.append(dict(GPU=gpu, case=case.case, k=case.k, partitions=int(row.p3),
                                   measured_degree=degree, block_size=int(row.p1),
                                   batch_size=int(row.p2), slowdown=case.seconds / case.best,
                                   partitions_only=cases[cases.degree == degree].seconds.min() / case.best,
                                   unpartitioned=cases[cases.degree == 1].seconds.min() / case.best))
    scored = pd.DataFrame(scored)
    print(f"\n== bits on few rows, application runs: {len(scored)} problems scored "
          "(nearest measured split degree and batch size)")
    summarize("defaults of the library (the runs use one batch size for both passes, the library "
              "chooses one per pass)", scored)
    summarize("default number of partitions with the best measured block and batch size", scored,
              "partitions_only")
    summarize("best measured configuration without partitions", scored, "unpartitioned")
    return scored


def load_applications(directory):
    frames = []
    for path in sorted(directory.glob("*/*.csv")):
        host = path.parent.name.split("-")[0]
        if host not in HOSTS:
            continue
        table = pd.read_csv(path)
        table = table[(table.phase == "selection_isolated") & (table.iteration >= 0) &
                      table.backend.isin(["bits-prefetch", "bits-sq"])]
        case = path.stem
        table = table.groupby(["rows", "k", "degree", "block_size", "items_per_thread"],
                              as_index=False)["seconds"].mean()
        size = case.rsplit("-", 1)[1]
        # token sampling: `rows` is the vocabulary size and the input size gives the sequences
        table["sequences"] = TOKEN_SAMPLING_ROWS[size] if case.startswith("token-sampling") else 1
        table["candidates"] = table.rows
        table["GPU"] = HOSTS[host]
        table["case"] = case
        frames.append(table)
    return pd.concat(frames) if frames else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", type=Path, required=True,
                        help="build directory of the library (for bits-bench and the kernel menu)")
    parser.add_argument("--replication-package", type=Path, required=True,
                        help="checkout of the replication package of the paper (for its measurements)")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="where compiler reports and device descriptions are kept "
                             "(default: BUILD_DIR/evaluate-defaults)")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--gpus", nargs="+", default=list(GPUS), choices=list(GPUS))
    parser.add_argument("--output", type=Path, default=None,
                        help="directory for the scored problems as CSV files")
    args = parser.parse_args()

    work = args.work_dir or args.build_dir / "evaluate-defaults"
    work.mkdir(parents=True, exist_ok=True)
    generated = args.build_dir / "generated"
    bits_bench = args.build_dir / "bits-bench"

    package = args.replication_package
    sweep = pd.read_csv(package / "scripts" / "mean-time-with-slowdown.csv")
    tuned = pd.read_csv(package / "scripts" / "optima-fixed-max_slowdown.csv")
    applications = load_applications(package / "data" / "application-scaling")

    sweep_plans = {}
    application_plans = {}
    for gpu in args.gpus:
        description = describe_gpu(gpu, args.nvcc, generated, work, args.jobs)
        problems = set()
        for _, row in sweep[(sweep.GPU == gpu) & (sweep.algorithm == "bits-prefetch")][
                ["query_count", "point_count", "k"]].drop_duplicates().iterrows():
            problems.add(f"select {row.query_count} {row.point_count} {row.k}")
        for _, row in sweep[(sweep.GPU == gpu) & (sweep.algorithm == "fused-cache")][
                ["query_count", "point_count", "dim", "k"]].drop_duplicates().iterrows():
            problems.add(f"fused {row.query_count} {row.point_count} {row.dim} {row.k}")
        sweep_plans[gpu] = plan(bits_bench, description, sorted(problems))

        # the applications negate their scores and select the smallest, like the sweeps
        problems = set()
        if not applications.empty:
            for _, row in applications[applications.GPU == gpu][
                    ["sequences", "candidates", "k"]].drop_duplicates().iterrows():
                problems.add(f"select {row.sequences} {row.candidates} {row.k}")
        if problems:
            application_plans[gpu] = plan(bits_bench, description, sorted(problems))
        print(f"{gpu}: described in {description}", file=sys.stderr)

    results = {
        "select-sweep": evaluate_select_sweep(sweep, tuned, sweep_plans),
        "fused-sweep": evaluate_fused_sweep(sweep, tuned, sweep_plans),
    }
    if application_plans:
        results["applications"] = evaluate_applications(applications, application_plans)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in results.items():
            table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
