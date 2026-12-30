"""Runs a grid of methods and seeds, several at once, one CPU core each.

    python scripts/sweep.py --preset smoke     # does everything work? a few minutes
    python scripts/sweep.py --preset umaze     # small maze, all methods, 1 seed
    python scripts/sweep.py --preset pilot     # Medium, Cal-QL and RLPD, 1 seed
    python scripts/sweep.py                    # Medium, all methods, 3 seeds
    python scripts/sweep.py --preset weak      # Large, data from an agent that gets lost, 3 seeds

Resumable: finished runs with the same settings are skipped, so the same
command picks up where it stopped (an interrupted run starts over). Flags this
script does not know go to train.py, e.g. --n_actions 10.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from calql import data as D  # noqa: E402
from calql import weak_data  # noqa: E402
from train import METHODS, get_args, run_name  # noqa: E402

PRESETS = {
    "smoke": dict(maze="umaze", methods=METHODS, seeds=[0], results_dir="results/smoke",
                  extra=["--offline_updates", "500", "--online_steps", "1500", "--start_steps", "500",
                         "--offline_eval_every", "250", "--online_eval_every", "500", "--log_every", "250",
                         "--eval_episodes", "5"]),
    "umaze": dict(maze="umaze", methods=METHODS, seeds=[0], results_dir="results/umaze_critic4",
                  extra=["--offline_updates", "10000", "--online_steps", "10000", "--start_steps", "2000",
                         "--offline_eval_every", "2000", "--online_eval_every", "1000"]),
    # The pilot shares its folder with the full grid, which then skips these two runs.
    "pilot": dict(maze="medium", methods=("calql", "rlpd"), seeds=[0], results_dir="results/medium_critic4", extra=[]),
    "full": dict(maze="medium", methods=METHODS, seeds=[0, 1, 2], results_dir="results/medium_critic4", extra=[]),
    # wander 0.7: about half of the episodes reach the goal, against practically all in Minari's data.
    "weak": dict(maze="large", methods=METHODS, seeds=[0, 1, 2], results_dir="results/large_weak",
                 extra=["--wander", "0.7"]),
}
# Settings that don't change the result of a run.
IGNORED = ("results_dir", "multi_thread")


def is_done(argv):
    """Finished with exactly these settings?"""
    want = vars(get_args(argv))
    run_dir = os.path.join(want["results_dir"], run_name(want["maze"], want["method"], want["seed"]))
    if not os.path.exists(os.path.join(run_dir, "final.json")):
        return False
    with open(os.path.join(run_dir, "config.json")) as f:
        have = json.load(f)
    if want["method"] not in ("calql", "cql"):
        want["offline_updates"] = 0
    return all(have.get(k) == v for k, v in want.items() if k not in IGNORED)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="full", choices=list(PRESETS))
    p.add_argument("--maze", choices=list(D.MAZES))
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--results_dir")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)),
                   help="runs at once (default: half the logical cores, at most 4)")
    p.add_argument("--print_only", action="store_true", help="show the commands without running them")
    args, extra = p.parse_known_args()
    preset = PRESETS[args.preset]
    for k in ("maze", "methods", "seeds", "results_dir"):
        if getattr(args, k) is None:
            setattr(args, k, preset[k])

    # Seeds outermost, so stopping early leaves complete comparisons.
    runs = {run_name(args.maze, m, s): ["--method", m, "--maze", args.maze, "--seed", str(s),
                                        "--results_dir", args.results_dir, *preset["extra"], *extra]
            for s in args.seeds for m in args.methods}
    todo = {n: a for n, a in runs.items() if not is_done(a)}    # also rejects unknown flags
    print(f"{len(runs)} runs, {len(runs) - len(todo)} already done, {len(todo)} to go, "
          f"{args.workers} at a time.", flush=True)
    script = os.path.join(ROOT, "scripts", "train.py")
    if args.print_only:
        for argv in todo.values():
            print("python scripts/train.py", " ".join(argv))
        return
    if not todo:
        return

    if any(m != "online" for m in args.methods):    # once, before parallel runs race for it
        settings = get_args(next(iter(todo.values())))
        if settings.wander is None:
            print(f"Fetching {D.MAZES[args.maze]['dataset']} if needed ...", flush=True)
            D.load_minari(args.maze)
        else:
            weak_data.load(args.maze, settings.wander, settings.discount)

    log_dir = os.path.join(args.results_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    def launch(name, argv):
        t0 = time.time()
        with open(os.path.join(log_dir, f"{name}.log"), "w") as log:
            code = subprocess.call([sys.executable, script, *argv], stdout=log, stderr=subprocess.STDOUT)
        return name, code, (time.time() - t0) / 60

    t0, failed = time.time(), []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(launch, n, a) for n, a in todo.items()]
        for i, fut in enumerate(as_completed(futures), 1):
            name, code, minutes = fut.result()
            if code:
                failed.append(name)
            status = "ok" if code == 0 else f"FAILED, see {os.path.join(log_dir, name + '.log')}"
            print(f"[{i}/{len(todo)}] {name}: {status}, {minutes:.0f} min "
                  f"(total {(time.time() - t0) / 3600:.1f} h)", flush=True)
    if failed:
        sys.exit(f"{len(failed)} failed: {', '.join(failed)}")
    print(f"Done. Next: python scripts/analyze.py --results_dir {args.results_dir}")


if __name__ == "__main__":
    main()
