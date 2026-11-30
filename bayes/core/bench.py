"""Speed benchmark of the core. Run before and after an optimization.

Run: python3 bench.py            (about a minute)
     python3 bench.py --quick    (skips the end-to-end model runs)

Single-thread numbers are the best of several repeats, so they are stable even
when other jobs are running. End-to-end numbers are wall time on N_THREADS cores
(or --threads N).

The last table shows how close whole runs are to the ideal, tasks x compute
per task / threads: "threads busy" is the share of the search during which the
worker threads were working, so 100% minus it is everything else (Python in the
search, waiting, uneven finishes of small batches), and "outside search" is the
process's start-up and write-up time.
"""

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import engine  # noqa: E402

REPEATS = 5


def best_time(run):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    args = parser.parse_args()

    data = engine.load_data()
    engine.library()
    n_subj, n_blocks, n_trials = data.obs.shape
    by_width = (data.hit + 2 * (data.width > 90)).astype(np.uint8)
    everyone = np.arange(n_subj)

    print("Learner alone, one thread (microseconds per trial)")
    learners = [
        ("main model", data.hit, engine.main_model()),
        ("main model, multipliers (2, 0.5)", data.hit, engine.main_model((2.0, 0.5))),
        ("constant noise 16.8", data.hit, engine.constant_noise(16.758)),
        ("constant noise 16.8, four multipliers", by_width, engine.constant_noise(16.758, (1.4, 1.0, 0.5, 2.0))),
        ("constant noise 2, multipliers (8, 1)", data.hit, engine.constant_noise(2.0, (8.0, 1.0))),
        # Confidence powers: sharpening only keeps the fast path; any power below 1
        # needs the belief's far tails recomputed exactly on every trial.
        ("constant noise 16.8, powers (1, 1.2)", data.hit, engine.constant_noise(16.758, powers=(1.0, 1.2))),
        ("constant noise 16.8, powers (0.8, 1.2)", data.hit, engine.constant_noise(16.758, powers=(0.8, 1.2))),
    ]
    for label, cond, setting in learners:
        def run():
            for s in range(n_subj):
                for b in range(n_blocks):
                    engine.ideal_locations(data.obs[s, b], cond[s, b], setting)
        print(f"  {label:<40s} {best_time(run) / (n_subj * n_blocks * n_trials) * 1e6:6.2f}")

    print("One task = one participant at one setting, one thread (milliseconds)")
    two_groups = dataclasses.replace(data, groups=data.hit, group_names=("after_miss", "after_hit"))
    tasks = [(label, data, cond, setting) for label, cond, setting in learners[:1] + learners[2:4] + learners[6:]]
    tasks.append(("constant noise 16.8, two response groups", two_groups, data.hit, learners[2][2]))
    # The column model of moving. Four columns: after a caught beam a constant, the error in
    # half paddle widths and whether the previous response was a move; after a missed beam a
    # constant. Eight: those four for each paddle width.
    caught = data.hit.astype(float)
    four = np.stack([caught, caught * engine.relative_error(data), caught * engine.moved_last_time(data),
                     1 - caught], axis=-1)
    is_wide = (data.width > 90)[..., None]
    eight = np.concatenate([four * ~is_wide, four * is_wide], axis=-1)
    for label, columns in (("4 response columns", four), ("8 response columns", eight)):
        names = tuple(f"column_{k}" for k in range(columns.shape[-1]))
        with_columns = dataclasses.replace(data, columns=columns, column_names=names)
        tasks.append((f"constant noise 16.8, {label}", with_columns, data.hit, learners[2][2]))
    # The landing model on top of the four columns, started from the 4-column fit: the aim
    # is pulled toward the beam and toward the paddle's old location, each pull with a
    # constant part and a part that follows the size of the error (4 aim terms).
    with_four = tasks[-2][1]
    _, _, fitted = engine.evaluate(with_four, data.hit, everyone, [learners[2][2]] * n_subj, args.threads)
    error = np.minimum(engine.relative_error(data), 2.0) - 0.7
    ones = np.ones(data.obs.shape)
    terms = [("mix_beam", data.obs, ones, (-1.0, 2.0)), ("mix_old", data.paddle, ones, (-1.0, 1.5)),
             ("mix_beam_error", data.obs, error, (-2.0, 2.0)), ("mix_old_error", data.paddle, error, (-2.0, 2.0))]
    aim_starts = [{"mix_beam": 0.4, "mix_old": 0.4},
                  {"mix_beam": 1.2, "mix_old": 0.5, "mix_beam_error": -1.5, "mix_old_error": -0.5}]
    for label, scatter in (("4 aim terms, one width", "one_width"),
                           ("4 aim terms, two widths by distance", "two_widths_by_distance")):
        model = dataclasses.replace(with_four, landing=engine.Landing(terms, scatter, aim_starts))
        given = np.zeros((*fitted.shape[:2], len(model.param_names)))
        given[..., :4] = fitted[..., :4]
        given[..., model.param_names.index("move_sd_deg")] = fitted[..., 4]
        model.landing_starts, model.landing_floors = engine.landing_starts(model, given)
        tasks.append((f"constant noise 16.8, {label}", model, data.hit, learners[2][2]))
    for label, task_data, cond, setting in tasks:
        run = lambda: engine.evaluate(task_data, cond, everyone, [setting] * n_subj, n_threads=1)
        print(f"  {label:<58s} {best_time(run) / n_subj * 1e3:7.3f}")

    if args.quick:
        return
    print(f"Whole models, {args.threads} threads")
    print(f"  {'':<26s} {'process s':>9s} {'search s':>8s} {'outside search s':>16s} {'tasks':>7s} "
          f"{'ms/task':>7s} {'threads busy':>12s}")
    for model in ("constant_noise", "evidence_mult", "evidence_mult_width", "evidence_mult_near_miss"):
        script = HERE.parent / "models" / model / "evaluate.py"
        best = None
        for _ in range(3 if model == "constant_noise" else 1):
            start = time.perf_counter()
            done = subprocess.run([sys.executable, str(script), "--subjects", str(n_subj),
                                   "--threads", str(args.threads)], check=True, capture_output=True, text=True)
            wall = time.perf_counter() - start
            summary = json.loads(done.stdout[:done.stdout.rindex("}") + 1])
            if best is None or wall < best[0]:
                best = (wall, summary)
        wall, summary = best
        print(f"  {model:<26s} {wall:9.2f} {summary['seconds']:8.2f} {wall - summary['seconds']:16.2f} "
              f"{summary['tasks_run']:7d} {summary['ms_per_task']:7.3f} {summary['threads_busy']:12.1%}")


if __name__ == "__main__":
    main()
