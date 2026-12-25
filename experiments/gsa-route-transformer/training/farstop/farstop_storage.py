"""Use the two existing Linux volumes. Never fall back to a different destination."""

from pathlib import Path
import os
import shutil
import subprocess
from arrival_plan import budget as score_budget, record as saved
from preserve_plan import VOLUME_ID
from pipeline import check

NAME = "gsa-rt-farstop-20261225"
ROOT = STATE = Path.home() / "projects" / NAME
VHD = Path("/mnt/e/wsl/Ubuntu-24.04/ext4.vhdx")
FSID = int(os.environ.get("GSA_ROOT_FSID", "-1"), 0)
HOST_INODE = int(os.environ.get("GSA_VHD_INODE", "-1"))
IDENTITY = dict(
    root=str(ROOT),
    g_ext4=VOLUME_ID,
    state=str(STATE),
    e_vhd=str(VHD),
    vhd_inode=HOST_INODE,
    root_fsid=hex(FSID),
    allocation=48_000_000,
    prior_order_bytes=96_000_000,
    reserve_bytes=365_000_000,
    cushion=128 * 1024**2,
)


def check_free(available, remaining):
    check(remaining in (0, 1), "checkpoint count")
    check(
        available
        > 1536 * 1024**2
        + IDENTITY["prior_order_bytes"] + IDENTITY["reserve_bytes"]
        + remaining * IDENTITY["allocation"]
        + IDENTITY["cushion"],
        "insufficient space on E for F and complete checkpoint",
    )


def state_dir(root):
    check(VOLUME_ID and FSID >= 0 and HOST_INODE > 0, "missing pinned WSL volume identity")
    check(root == ROOT and root.resolve() == ROOT and ROOT.is_dir(), "wrong score path")
    check(
        STATE.resolve() == STATE
        and STATE.is_dir()
        and (STATE / "runs").resolve() == STATE / "runs"
        and (STATE / "runs").is_dir(),
        "wrong checkpoint path",
    )
    check((STATE / "runs/farstop").resolve() == STATE / "runs/farstop", "redirected run")
    check(
        os.statvfs(STATE).f_fsid == FSID
        and (STATE / "runs").stat().st_dev
        == STATE.stat().st_dev
        == Path("/").stat().st_dev,
        "state filesystem changed",
    )
    return STATE


def budget(root, remaining):
    state_dir(root)
    # Previous data volume remains read-only. Verify both physical drives.
    score_budget(Path(os.environ["HW"]), 0)
    check(
        subprocess.check_output(
            ["findmnt", "-n", "-T", str(STATE), "-o", "FSTYPE,TARGET"], text=True
        ).split()
        == ["ext4", "/"],
        "expected distro ext4",
    )
    check(
        subprocess.check_output(
            ["findmnt", "-nr", "-M", "/mnt/e", "-o", "SOURCE,FSTYPE,TARGET"], text=True
        ).split()
        == [r"E:\x5c", "9p", "/mnt/e"],
        "unexpected host E mapping",
    )
    check(
        VHD.is_file() and VHD.stat().st_ino == HOST_INODE and VHD.resolve() == VHD,
        "WSL backing disk changed",
    )
    check_free(
        min(shutil.disk_usage(STATE).free, shutil.disk_usage("/mnt/e").free), remaining
    )


def record(root, arm, step=320):
    check(arm == "farstop" and step == 320, "unexpected arm or step")
    return saved(state_dir(root), arm, step)
