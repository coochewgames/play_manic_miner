#!/usr/bin/env python3
"""Watch a route found by go_explore.py, in the Fuse window, at your chosen speed.

  python3 replay.py --fuse ../fuse/fuse --snapshot manicminer.szx \
      --route route_all.json --pace-ms 20

--pace-ms is the delay per emulated frame (20 = real speed, 10 = 2x, 0 = flat out).
Accepts both route_all.json (multi-cavern) and the older solution.json format.
"""
import argparse, json, time
from go_explore import launch, reset_to_start, read_state, FRAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuse", default="/home/claude/fuse/fuse")
    ap.add_argument("--snapshot", default="/home/claude/play_manic_miner/manicminer.szx")
    ap.add_argument("--sock", default="/tmp/fuse-replay.sock")
    ap.add_argument("--route", default="route_all.json")
    ap.add_argument("--pace-ms", type=int, default=20)
    ap.add_argument("--speed", type=int, default=100)
    ap.add_argument("--hold", type=float, default=3, help="seconds to wait at the end")
    args = ap.parse_args()

    route = json.load(open(args.route))
    segments = route.get("caverns") or [dict(name="route", actions=route["actions"])]
    proc, c = launch(args.fuse, args.snapshot, args.sock, visual=True,
                     speed=args.speed, pace_ms=args.pace_ms)
    reset_to_start(c)
    for seg in segments:
        print(f"{seg.get('name', '')}: {len(seg['actions'])} actions", flush=True)
        for a in seg["actions"]:
            c.step_attrs(a, FRAMES)
    _, level, score, lives = read_state(c, bytes(512))
    print(f"finished: now in cavern {level}, score {score}, lives {lives}")
    time.sleep(args.hold)
    c.cmd("QUIT")
    proc.wait(timeout=10)


if __name__ == "__main__":
    main()
