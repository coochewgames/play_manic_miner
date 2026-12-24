#!/usr/bin/env python3
"""Benchmark go_explore.py configurations, cavern by cavern.

Each cavern starts from a fixed state: the start of that cavern reached by
replaying a known-good route (--routes) from reset. For every cavern, seed and
configuration one headless go_explore.py run searches that cavern alone, under
a time cap; runs go in parallel. The summary gives, per cavern and
configuration, how many seeds solved it and the median time (an unsolved run
counts as the cap, shown as ">cap").

A change to go_explore.py should be kept only if no cavern gets worse.

Example (run under caffeinate so the Mac does not sleep):
    caffeinate -i python3 bench.py --caverns 0-5 --seeds 1 2 3 --jobs 8
"""
import argparse, json, os, re, statistics, subprocess, sys, time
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
}


def parse_caverns(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_job(job, args):
    cav, seed, name, cap = job["cavern"], job["seed"], job["config"], job["cap"]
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
           "--caverns", str(cav + 1), "--cavern-minutes", str(cap),
           "--seed", str(seed), "--out", route,
           "--sock", os.path.join(args.out_dir, tag + ".sock")] + CONFIGS[name].split()
    t = time.time()
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    text = open(log).read()
    m = re.search(r"\n  solved in (\d+)s", text)
    ok = bool(m) and f"{cav + 1} cavern(s) cleared" in text      # verified from reset
    res = dict(job, solved=ok, seconds=int(m.group(1)) if m else None,
               wall=round(time.time() - t))
    print(f"  {tag:24s} {'solved in %4ds' % res['seconds'] if ok else 'not solved'}"
          f"  ({res['wall']}s wall)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caverns", default="0-5", help="e.g. 0-5 or 0,2,4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS),
                    help=f"names from {list(CONFIGS)}")
    ap.add_argument("--minutes", type=float, default=15, help="cap per run")
    ap.add_argument("--cap", nargs="*", default=["4:30"],
                    help="per-cavern caps in minutes, e.g. 4:30")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--routes", default=os.path.join(HERE, "bench_routes.json"),
                    help="known-good route that reaches each cavern's start (kept "
                         "separate so a fresh go_explore run can't change it)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "bench_out"))
    ap.add_argument("--fuse", default="/Users/roddy/Dev/fuse/fuse/fuse")
    ap.add_argument("--snapshot", default=os.path.join(HERE, "manicminer.szx"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    caps = {int(k): float(v) for k, v in (c.split(":") for c in args.cap)}

    # Longest caverns first; configs interleaved so both see the same load.
    caverns = sorted(parse_caverns(args.caverns), key=lambda c: -caps.get(c, args.minutes))
    jobs = [dict(cavern=c, seed=s, config=n, cap=caps.get(c, args.minutes))
            for c in caverns for s in args.seeds for n in args.configs]
    print(f"{len(jobs)} runs, {args.jobs} at a time", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda j: run_job(j, args), jobs))
    json.dump(results, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)

    print(f"\n{'cavern':>6}  " + "  ".join(f"{n:>24}" for n in args.configs))
    for c in sorted(set(j["cavern"] for j in jobs)):
        cells = []
        for n in args.configs:
            rs = [r for r in results if r["cavern"] == c and r["config"] == n]
            cap = rs[0]["cap"] * 60
            times = [r["seconds"] if r["solved"] else cap for r in rs]
            med = statistics.median(times)
            solved = sum(r["solved"] for r in rs)
            cells.append(f"{solved}/{len(rs)} solved, median "
                         + (f"{med:4.0f}s" if med < cap else f">{cap:.0f}s"))
        print(f"{c:>6}  " + "  ".join(f"{x:>24}" for x in cells))


if __name__ == "__main__":
    main()
