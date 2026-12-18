"""Recompute the three comparisons from published records. No GPU or network."""
import csv
import gzip
import math
from itertools import combinations, product
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ARMS = ("fresh", "cached", "fifo", "choice")
HASHES = ("inputs", "actions", "states", "observations", "model_inputs", "chunks", "public_state", "protocol")
COUNTS = ("success", "steps", "queries")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(filename):
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(DATA / filename, "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def grouped(rows, group, arms, expected, key):
    """Reject duplicate, missing and unexpected trials before pairing."""
    groups = {arm: {} for arm in arms}
    for row in rows:
        trial, arm = key(row), row[group]
        check(arm in groups and trial in expected, f"Unexpected record {arm}/{trial}")
        check(trial not in groups[arm], f"Duplicate record {arm}/{trial}")
        check(row["success"] in ("0", "1") and int(row["steps"]) > 0, f"Bad outcome {trial}")
        groups[arm][trial] = row
    for arm, table in groups.items():
        check(table.keys() == expected, f"Incomplete coverage for {arm}")
    return groups


def trial_id(row):
    return int(row["task"]), int(row["initial"])


def legacy():
    expected = set(product(range(10), range(20)))
    runs = grouped(read("legacy_episodes.csv"), "arm", ("fifo", "robosched"), expected, trial_id)
    pairs = {k: tuple(int(t[k]["success"]) for t in runs.values()) for k in expected}
    lost = sum(x == (1, 0) for x in pairs.values())
    gained = sum(x == (0, 1) for x in pairs.values())
    counts = [sum(int(r["success"]) for r in t.values()) for t in runs.values()]
    check(counts == [187, 187] and (lost, gained) == (11, 11), "Legacy totals changed")
    print(f"早期八卡实验  FIFO 与 RoboSched 各成功 {counts[0]}/200 局")
    print(f"成功变失败 {lost} 局，失败变成功 {gained} 局，共 {lost + gained} 局不同。")
    return pairs


def compare(runs, fields):
    for a, b in combinations(runs, 2):
        for k, left in runs[a].items():
            right = runs[b][k]
            for col in fields:
                check(left[col] == right[col], f"{a} vs {b}, {k}, mismatch in {col}")


def check_counts(run, summary, fields):
    for field in fields:
        check(sum(int(r[field]) for r in run.values()) == int(summary[field]), f"Bad total for {field}")


def dispatch():
    expected = set(product(range(10), range(4)))
    runs = grouped(read("dispatch.csv"), "name", ("f5", "h5", "a5"), expected, trial_id)
    info = {r["name"]: r for r in read("dispatch_runs.csv")}
    compare(runs, COUNTS + HASHES[:3])
    print("\n四进程实验  40 局的输入、动作、状态、步数与成败一致")
    for name, label in (("f5", "FIFO"), ("h5", "等待原进程"), ("a5", "允许分担")):
        run, summary = runs[name], info[name]
        check_counts(run, summary, COUNTS)
        check(sum(int(r["built"]) for r in run.values()) == int(summary["builds"]), name)
        ends = {}
        for row in run.values():
            worker = int(row["worker"])
            start, end = float(row["start_s"]), float(row["end_s"])
            check(0 <= start < end, name)
            ends[worker] = max(ends.get(worker, 0), end)
        check(set(ends) == set(range(4)), name)
        gap = max(ends.values()) - min(ends.values())
        check(math.isclose(gap, float(summary["finish_gap_s"]), abs_tol=0.00051), name)
        print(f"{label}  构建 {summary['builds']} 次，完工时间差 {gap:.2f} 秒，整轮 {summary['process']} 秒")
    return info, runs


def field(site, gpu):
    episodes = {f"{s}/task-{t:04d}-ep-{i:04d}" for s, t, i in product(SUITES, range(10), range(50))}
    runs = grouped(read(f"episodes_{site}.csv.gz"), "arm", ARMS, episodes, lambda r: r["episode"])
    jobs = {r["arm"]: r for r in read("field_jobs.csv") if r["site"] == site}
    pairs = [r for r in read("field_pairs.csv") if r["site"] == site]
    check(len(pairs) == 6 and {(r["reference"], r["candidate"]) for r in pairs} ==
          set(combinations(ARMS, 2)), "Missing pair")
    check(len({r["protocol"] for run in runs.values() for r in run.values()}) == 1, "Protocol drift")
    for arm, run in runs.items():
        check_counts(run, jobs[arm], COUNTS)
        check(int(jobs[arm]["episodes"]) == len(episodes), arm)
        for row in run.values():
            check(all(len(bytes.fromhex(row[k])) == 32 for k in HASHES), f"Bad digest in {arm}")
            check(int(row["queries"]) > 0 and int(row["samples"]) > 0, arm)
    compare(runs, COUNTS + ("samples",) + HASHES)
    times = {k: float(jobs[k]["seconds"]) for k in ARMS}
    for pair in pairs:
        a, b = pair["reference"], pair["candidate"]
        check(pair["passed"] == pair["equal_protocol"] == "True" and int(pair["matched"]) == 2000,
              f"Incomplete audit for {a}/{b}")
        check(math.isclose(times[a] / times[b], float(pair["duration_ratio"]), abs_tol=1e-7), (a, b))
    print(f"\n{gpu} 单卡  每组 2,000 局，机内六组配对均一致，各成功 {jobs['fresh']['success']} 局")
    for arm, label in zip(ARMS, ("逐局重建", "基础复用", "优化 FIFO", "动态调度")):
        print(f"{label}  {times[arm] / 60:.2f} 分钟")
    print(f"相对逐局重建的加速比为 {times['fresh'] / times['choice']:.2f}×。"
          f"固定执行器，相对 FIFO 省时 {100 * (1 - times['choice'] / times['fifo']):.1f}%。")
    return jobs


if __name__ == "__main__":
    print("离线核对归档记录。计时来自原实验，校准另计。\n")
    legacy()
    dispatch()
    field("a", "A100")
    field("g", "RTX 4090")
