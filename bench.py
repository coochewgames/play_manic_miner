#!/usr/bin/env python3
"""Benchmark go_explore.py configurations, cavern by cavern.

Each cavern starts from a fixed state: the start of that cavern reached by
replaying a known-good route (--routes) from reset. For every cavern, seed and
configuration one headless go_explore.py run searches that cavern alone, under
an iteration cap (a wall-clock cap is only a backstop); runs go in parallel.

Searches are deterministic for a given seed, so results are reproducible and
don't depend on how busy the machine is; the cost of a run is its iterations.
A code change reshuffles every random choice after it, so each seed is one
sample: use many seeds (10+) on a few caverns rather than 3 on many.

The summary gives, per cavern and configuration, seeds solved, the median
iterations to solve (an unsolved run counts as the cap, shown as ">cap") and
the median iterations from holding all keys to the portal. Then each config
is compared with the first one, pairing runs by cavern and seed: the
geometric mean ratio of iterations, wins/losses, and two-sided p-values from
a sign test and a sign-flip permutation test on the log ratios.

Example (run under caffeinate so the Mac does not sleep):
    caffeinate -i python3 bench.py --caverns 0,2,4,5 --seeds 1-10 --configs default death_steps
"""
import argparse, json, math, os, random, re, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = {
    "original": "--selection keys --eugene off --frame-cells off --tally-wait off",
    # "mask" was called "current" in the first benchmark runs (bench_out, bench_more).
    "mask": "--selection mask --eugene on --frame-cells on --tally-wait on",
    "path": "--selection path --eugene on --frame-cells near --tally-wait on --sweep off --barren off",
    "sweep": "--selection path --eugene on --frame-cells near --tally-wait on --sweep on --barren off",
    "barren": "--selection path --eugene on --frame-cells near --tally-wait on --sweep on --barren on --switches off --wall-arcs off",
    "switches": "--selection path --eugene on --frame-cells near --tally-wait on --sweep on --barren on --switches on --wall-arcs on",
    "default": "",
    "no_momentum": "--momentum off",
    "no_edges": "--edge-frames off",
    "edges_everywhere": "--edge-frames on",
    "death_steps": "--death-window steps",
    "no_exploit": "--exploit off",
    "no_extra_floor": "--extra-floor off",
    "no_landing": "--landing off",
    "committed": "--landing off --extra-floor off",
    "committed_no_exploit": "--landing off --extra-floor off --exploit off",
}


def parse_caverns(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_job(job, args):
    cav, seed, name, cap = job["cavern"], job["seed"], job["config"], job["iters"]
    tag = f"c{cav}_s{seed}_{name}"
    route = os.path.join(args.out_dir, tag + ".json")
    log = os.path.join(args.out_dir, tag + ".log")
    done = json.load(open(args.routes))
    if len(done["caverns"]) < cav:
        return dict(job, solved=False, seconds=None, error="no start route")
    done["caverns"] = done["caverns"][:cav]
    for k in [k for k in done if k.startswith("verified")]:
        del done[k]
    json.dump(done, open(route, "w"))
    cmd = [sys.executable, os.path.join(HERE, "go_explore.py"),
           "--fuse", args.fuse, "--snapshot", args.snapshot, "--resume",
           "--caverns", str(cav + 1), "--cavern-iterations", str(cap),
           "--cavern-minutes", str(args.minutes),
           "--seed", str(seed), "--out", route,
           "--sock", os.path.join(args.out_dir, tag + ".sock")] + CONFIGS[name].split() \
        + (["--start-actions", args.start_actions] if args.start_actions else [])
    t = time.time()
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    text = open(log).read()
    m = re.search(r"\n  (?:not )?solved in (\d+)s, (\d+) iterations.*?"
                  r"all keys at iteration (\d+|None)", text)
    ok = bool(m) and "\n  solved in" in text and f"{cav + 1} cavern(s) cleared" in text
    its = int(m.group(2)) if m else None
    keys = int(m.group(3)) if m and m.group(3) != "None" else None
    res = dict(job, solved=ok, seconds=int(m.group(1)) if m else None, iterations=its,
               keys_it=keys, wall=round(time.time() - t))
    print(f"  {tag:24s} {'solved in %6d it' % its if ok else 'not solved'}"
          f"  (all keys at {keys}; {res['wall']}s wall)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caverns", default="0-5", help="e.g. 0-5 or 0,2,4")
    ap.add_argument("--seeds", default="1-10", help="e.g. 1-10 or 1,2,3")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS),
                    help=f"names from {list(CONFIGS)}")
    ap.add_argument("--iters", type=int, default=20000, help="iteration cap per run")
    ap.add_argument("--cap", nargs="*", default=["4:40000", "18:150000"],
                    help="per-cavern iteration caps, e.g. 4:40000")
    ap.add_argument("--minutes", type=float, default=180,
                    help="wall-clock backstop per run")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--routes", default=os.path.join(HERE, "bench_routes.json"),
                    help="known-good route that reaches each cavern's start (kept "
                         "separate so a fresh go_explore run can't change it)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "bench_out"))
    ap.add_argument("--fuse", default="/Users/roddy/Dev/fuse/fuse/fuse")
    ap.add_argument("--snapshot", default=os.path.join(HERE, "manicminer.szx"))
    ap.add_argument("--start-actions", default="",
                    help="start each search part-way into the cavern (go_explore.py "
                         "--start-actions), e.g. with all keys held")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    caps = {int(k): int(v) for k, v in (c.split(":") for c in args.cap)}

    # Longest caverns first; configs interleaved.
    caverns = sorted(parse_caverns(args.caverns), key=lambda c: -caps.get(c, args.iters))
    seeds = parse_caverns(args.seeds)
    jobs = [dict(cavern=c, seed=s, config=n, iters=caps.get(c, args.iters))
            for c in caverns for s in seeds for n in args.configs]
    print(f"{len(jobs)} runs, {args.jobs} at a time", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda j: run_job(j, args), jobs))
    json.dump(results, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)

    summarise(results, args.configs)


def cost(r):
    """Iterations to solve; an unsolved run counts as its cap."""
    return r["iterations"] if r["solved"] else r["iters"]


def summarise(results, configs):
    print(f"\n{'cavern':>6}  " + "  ".join(f"{n:>34}" for n in configs))
    for c in sorted({r["cavern"] for r in results}):
        cells = []
        for n in configs:
            rs = [r for r in results if r["cavern"] == c and r["config"] == n]
            cap = rs[0]["iters"]
            med = statistics.median(cost(r) for r in rs)
            fin = [r["iterations"] - r["keys_it"] for r in rs if r["solved"] and r["keys_it"]]
            cells.append(f"{sum(r['solved'] for r in rs)}/{len(rs)}, median "
                         + (f"{med:6.0f}" if med < cap else f">{cap}")
                         + (f", keys->exit {statistics.median(fin):5.0f}" if fin else ""))
        print(f"{c:>6}  " + "  ".join(f"{x:>34}" for x in cells))
    base = configs[0]
    by = {(r["cavern"], r["seed"], r["config"]): r for r in results}
    for n in configs[1:]:
        logs = [math.log(cost(by[k[0], k[1], n]) / cost(by[k]))
                for k in by if k[2] == base and (k[0], k[1], n) in by]
        logs = logs or [0.0]
        wins, losses = sum(x > 0 for x in logs), sum(x < 0 for x in logs)
        m = wins + losses          # ties (identical runs) carry no sign
        sign_p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(wins, losses) + 1)) / 2 ** m) if m else 1.0
        obs, rng = abs(sum(logs)), random.Random(0)
        perm = sum(abs(sum(x if rng.random() < .5 else -x for x in logs)) >= obs - 1e-12
                   for _ in range(20000)) / 20000
        print(f"\n{base} vs {n}: {n} needs {math.exp(statistics.mean(logs)):.2f}x the "
              f"iterations (geometric mean over {len(logs)} paired runs); {base} cheaper "
              f"in {wins}, dearer in {losses}; sign test p={sign_p:.3f}, "
              f"permutation p={perm:.3f}")


if __name__ == "__main__":
    main()
