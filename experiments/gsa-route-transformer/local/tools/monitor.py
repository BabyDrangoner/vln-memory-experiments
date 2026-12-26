"""Read-only local FarStop dashboard, including resumed segments."""

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def running(root):
    with (root / "run.lock").open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def rows(root, partial=False):
    result = []
    files = sorted(root.glob("metrics-*.jsonl"))
    for path in files:
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n") and partial and path == files[-1]:
                break
            r = json.loads(line)
            step = len(result) + 1
            if r["step"] != step or r["stream"] != (
                "train_fit" if step % 2 else "aug_fit"
            ):
                raise ValueError(f"missing, duplicate or out-of-order update at {step}")
            if (
                not all(math.isfinite(x) for x in r.values() if isinstance(x, float))
                or min(r["seconds"], r["update_l2"], r["grad_norm"]) <= 0
                or r["loss"] < 0
                or not 8 <= r["states"] == r["mem_queries"] <= 120
                or not 0 <= r["mem_remote"] <= r["mem_hits"] <= r["states"]
                or not 0 <= r["mem_writes"] <= r["states"] - r["mem_hits"]
                or not 0 <= r["hard_far_high"] <= r["hard_far_episodes"] <= 8
                or not 0 <= r["accuracy"] <= 1
            ):
                raise ValueError(f"invalid training metrics at {step}")
            result.append(r)
    return result


def summary(group):
    def total(k):
        return sum(r[k] for r in group)

    n = total("states")
    sec = total("seconds")
    correct = sum(round(r["accuracy"] * r["states"]) for r in group)
    return dict(
        updates=len(group),
        first=group[0]["step"],
        last=group[-1]["step"],
        states=n,
        seconds=round(sec, 6),
        seconds_per_step=round(sec / len(group), 5),
        ms_per_state=round(1000 * sec / n, 5),
        loss_per_state=round(total("loss") / n, 7),
        action_accuracy_pct=round(correct * 100 / n, 4),
        memory_hits=total("mem_hits"),
        memory_hit_pct=round(total("mem_hits") * 100 / n, 4),
        remote_hits=total("mem_remote"),
        writes=total("mem_writes"),
        corrections=total("mem_corrected"),
        far_eligible=total("hard_far_episodes"),
        far_high=total("hard_far_high"),
        grad_median=round(statistics.median(r["grad_norm"] for r in group), 4),
    )


def write_csv(path, records):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def marker(folder):
    meta = json.loads((folder / "checkpoint.json").read_bytes())
    file = folder / "state.pt"
    if (
        folder.name != f"step-{meta['step']:08d}"
        or file.stat().st_size != meta["bytes"]
        or digest(file) != meta["sha256"]
    ):
        raise ValueError(f"invalid checkpoint in {folder.name}")
    return meta


def display(root, target, cache):
    active = running(root)
    group = rows(root, partial=active)
    if not group:
        print("等待第一条训练记录" if active else "没有训练记录")
        return not active
    step = len(group)
    latest = max(root.glob("step-*"), default=None)
    if latest and latest not in cache:
        cache[latest] = marker(latest)
    saved = cache.get(latest, {}).get("step", 0)
    now = dt.datetime.now()
    age = time.time() - max(f.stat().st_mtime for f in root.glob("metrics-*.jsonl"))
    speed = summary(group[-100:])["seconds_per_step"]
    eta = round(max(0, target - step) * speed)
    status = (
        ("日志停滞" if age > 60 else "训练中")
        if active
        else ("已到目标" if step == saved == target else "训练未运行")
    )
    print(
        f"GSA-R2R  FarStop    {now:%H:%M:%S}    {status}    {step:,}/{target:,}  ({step / target:.1%})"
    )
    print(
        f"已保存并核验 SHA-256    {saved or '暂无'}    可用空间 {shutil.disk_usage(root).free / 2**30:.1f} GiB"
    )
    if active:
        print(
            f"预计剩余 {eta // 60} 分 {eta % 60:02d} 秒    预计结束 {(now + dt.timedelta(seconds=eta)):%H:%M:%S}    日志距今 {max(0, age):.0f} 秒"
        )
    print("\n训练窗口      损失/状态    动作一致率    记忆命中率    秒/步")
    for count in (100, 20):
        z = summary(group[-count:])
        print(
            f"{z['first']:4d} – {step:4d}      {z['loss_per_state']:.4f}       {z['action_accuracy_pct']:5.2f}%       {z['memory_hit_pct']:5.2f}%      {z['seconds_per_step']:.3f}"
        )
    print("\n最近更新       数据源      状态数       Loss      梯度范数")
    for r in group[-4:]:
        print(
            f"step {r['step']:4d}   {r['stream']:>10}   {r['states']:6d}      {r['loss']:7.3f}     {r['grad_norm']:7.2f}"
        )
    print("\n动作一致率是训练指标，不能当作导航成功率 SR。")
    if active:
        print("每 3 秒刷新，Ctrl+C 只退出监控。")
    return not active


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    if args.target <= 0:
        p.error("positive target required")
    cache = {}
    try:
        while True:
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            if display(args.run, args.target, cache) or args.once:
                break
            time.sleep(3)
    except KeyboardInterrupt:
        print("已退出监控。")


if __name__ == "__main__":
    main()
