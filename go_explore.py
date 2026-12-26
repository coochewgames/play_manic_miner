#!/usr/bin/env python3
"""Go-Explore (phase 1) for Manic Miner on the Fuse ML bridge, cavern by cavern.

Needs the bridge's SAVESTATE / LOADSTATE / CLEARSTATES / STATEINFO commands.

Cell: (cavern, willy_x, willy_y, keys_mask), plus detail only where it
decides the outcome:
  - switch states, in caverns with switches (the Kong Beast caverns);
  - Eugene's height (and direction, one key short near the last key) in
    Eugene's Lair;
  - Willy's animation frame and facing when all keys are held and he is near
    the portal (exact take-offs such as Processing Plant's edge jump).
A whole-layout fingerprint is left out: crumbling floors made the archive ~7x
bigger. For each cell the archive keeps the shortest action sequence found so
far plus a save-state slot.

Each iteration picks a keys mask (favouring rarely chosen masks, a mild bonus
per key, masks that stopped producing cells down-weighted), then a cell in it
(favouring rarely chosen cells nearer the next goal by path distance: the
nearest missing item, the portal once all are held, or an unthrown switch when
nothing else is reachable; see Guide, built from pathfinder.py's movement
graph of the live cavern). It restores the cell and takes random "sticky"
actions; next to a goal it first tries a fixed set of last moves (SWEEP).
New or shorter-reached cells are added; cells first reached in the last few
steps before a death are dropped. When the cavern number moves on by one, that
state becomes the new root, the archive and save slots are cleared, and the
search starts on the next cavern.

The switches in OPT (and on the command line) turn each of these on or off,
so bench.py can measure them; a change is kept only if it measures better.

The complete route so far is written to --out after every cavern, and --resume
replays it from the reset snapshot to carry on where a previous run stopped.
--watch replays progress in a second, visible Fuse window.
"""
import argparse, json, math, os, queue, random, subprocess, threading, time
from collections import deque
import numpy as np
from ml_client import FuseMLClient
from pathfinder import build_movement_graph

ACTIONS = ["-", "q", "w", "space", "q+space", "w+space"]
FRAMES = 3
# Switches for the changes made while developing this, so versions can be
# benchmarked as configurations of one file (see bench.py). Set from the
# command line in main(); the defaults are the current behaviour.
OPT = dict(selection="path", eugene=True, frame_cells="near", tally_wait=True,
           sweep=True, barren=True, switches=True, wall_arcs=False, momentum=True,
           edge_frames="needed", death_window="airborne", exploit=True,
           extra_floor=True, landing=True)
# extra_floor and landing: needed for Attack of the Mutant Telephones. From
# all-keys starts (starts/c10_*.json, 20 seeds each) 20/20 and 18/20 solved
# with both, 14/20 and 13/20 without extra_floor, 10/20 and 17/20 without
# landing (each ~1.8x the iterations); no measured change in caverns 0, 2, 4, 5.
# switches (and, with them, walls blocking jump arcs) only act in caverns that
# have switches: needed for Return of the Alien Kong Beast (2/3 solved vs 0/3),
# no measured gain elsewhere, so other caverns keep their benchmarked guidance.
# One move from a goal, try these (pause steps, action, hold steps) in turn
# before falling back to random actions: precise last moves (Processing
# Plant's edge jump) got too few random tries to find the right one.
# A keys mask chosen BARREN_TRIES times since its explorations last produced
# a new cell is down-weighted (e.g. Eugene's Lair: all keys taken too late,
# a few doomed cells that soaked up a quarter of all choices).
BARREN_TRIES, BARREN_WEIGHT = 100, 0.05
# Once all keys are held, a share EXPLOIT_P of choices goes straight to the
# all-keys cells within EXPLOIT_SLACK path moves of the nearest one to the
# portal, least-chosen first, instead of the usual draw over all masks.
EXPLOIT_P, EXPLOIT_SLACK = 0.25, 2
SWEEP = [(pre, a, hold) for pre in (0, 1) for a in range(6) for hold in (1, 2, 4)]
# Edge frames (frame and facing at a platform edge facing the drop) only where
# a take-off needs the exact pixel: Solar Power Generator (D to B) went from
# 0/3 in 2 hours to solved; caverns 0-5 went from 17/18 to 15/18 with it on.
EDGE_CAVERNS = {18}
NEAR_PORTAL = 6            # path moves from the portal for --frame-cells near
WILLY_Y = 0x8068            # Willy's pixel height x 2
WILLY_FRAME = 0x8069        # animation frame (x within the cell); 0x806A bit 0 = facing left
WILLY_PTR, ITEMS, LEVEL, SCORE, LIVES = 0x806C, 0x8075, 0x8407, 0x8429, 0x8457
LAYOUT = 0x5E00
WATCH_EVERY = 20           # seconds between "most promising" watch replays
DEATH_WINDOW = 40          # steps before a death whose new cells are discarded
# --death-window airborne (default): on a death by losing a life, discard only
# cells first reached since Willy last stood on something (the jump or fall
# that killed him). The fixed 40-step window also threw away safe progress next
# to a hazard: Central Cavern's wall top under a poisonous plant, where most
# explorations jump into it a few steps after walking on (search stuck there
# for minutes). Other dead ends (Eugene parked, emulator stall) keep 40 steps.
# Walking into a guardian, the last steps before it may be doomed too (it is
# moving towards Willy), so at least GROUNDED_WINDOW steps are discarded.
GROUNDED_WINDOW = 8
STATE = {}                 # read_state's last airborne byte
# Per-cavern dead ends that the cell can't see, treated like a death so those
# states never enter the archive. Eugene's Lair: once every item is taken,
# Eugene (pixel height at 0x80DC, 1 px per game tick) descends and parks at
# y=87 over the portal's only entrance for good.
EUGENES_LAIR, EUGENE_Y, EUGENE_PARKED = 4, 0x80DC, 87
EUGENE_DIR = 0x80DB        # 0 = moving down, 1 = up (stays 1 while he parks)


NEAR_LAST_KEY = 3          # cells (Chebyshev) from the one missing item


def extra_cell(c, level, mask, n_items, x, y, items):
    """Per-cavern additions to the cell, for state that decides the outcome
    but that (x, y, keys) can't see. Only added where it matters, so the
    archive doesn't grow the way a whole-layout fingerprint made it grow.
    (Kong Beast switches and Skylab timing belong here once checked.)"""
    if level == EUGENES_LAIR and OPT["eugene"]:
        held = bin(mask).count("1")
        if held == n_items:
            # All taken: Eugene heads straight down to park over the portal,
            # so his height alone says how long Willy has.
            return (c.read_bytes(EUGENE_Y, 1)[0] // 8,)
        if held == n_items - 1:
            # One short and close to the missing item: where Eugene will be
            # when it is taken depends on his height and direction now.
            # Elsewhere the timing is irrelevant, and adding it there blew
            # these masks up to thousands of cells.
            i = next(i for i in range(n_items) if not mask >> i & 1)
            iy, ix = divmod((items[i * 5 + 1] | items[i * 5 + 2] << 8) - 0x5C00, 32)
            if max(abs(ix - x), abs(iy - y)) <= NEAR_LAST_KEY:
                d, ey = c.read_bytes(EUGENE_DIR, 2)
                return (ey // 8, d)
    return ()


def dead_end(c, level, mask, full_mask):
    if OPT["eugene"] and level == EUGENES_LAIR and mask == full_mask:
        return c.read_bytes(EUGENE_Y, 1)[0] >= EUGENE_PARKED
    return False


CAVERNS = ["Central Cavern", "The Cold Room", "The Menagerie",
           "Abandoned Uranium Workings", "Eugene's Lair", "Processing Plant",
           "The Vat", "Miner Willy meets the Kong Beast", "Wacky Amoebatrons",
           "The Endorian Forest", "Attack of the Mutant Telephones",
           "Return of the Alien Kong Beast", "Ore Refinery", "Skylab Landing Bay",
           "The Bank", "The Sixteenth Cavern", "The Warehouse",
           "Amoebatrons' Revenge", "Solar Power Generator", "The Final Barrier"]


def launch(fuse_bin, snapshot, sock, visual=False, speed=100000, pace_ms=0):
    # Fuse runs from its own folder, so relative paths must be made absolute.
    fuse_bin, snapshot = os.path.abspath(fuse_bin), os.path.abspath(snapshot)
    if not os.path.isfile(snapshot):
        raise SystemExit(f"snapshot not found: {snapshot}")
    if os.path.exists(sock):
        os.remove(sock)
    env = dict(os.environ, FUSE_ML_MODE="1", FUSE_ML_SOCKET=sock,
               FUSE_ML_VISUAL="1" if visual else "0",
               FUSE_ML_RESET_SNAPSHOT=snapshot)
    p = subprocess.Popen([fuse_bin, "--no-sound", f"--speed={speed}"], env=env,
                         cwd=os.path.dirname(fuse_bin),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if os.path.exists(sock):
            break
        time.sleep(0.1)
    c = FuseMLClient(sock, 30.0)
    if visual:
        c.mode_visual(pace_ms)
    else:
        c.mode_headless()
    return p, c


def read_state(c, root_layout):
    a = c.read_bytes(WILLY_Y, ITEMS - WILLY_Y + 26)
    frame, facing, airborne = a[1] & 3, a[2] & 1, a[3]
    STATE["airborne"] = airborne
    # Pixel height x 2: Willy can only stand where it is a multiple of 16.
    STATE["between_rows"] = a[0] % 16 != 0
    a = a[WILLY_PTR - WILLY_Y:]
    off = (a[0] | a[1] << 8) - 0x5C00
    x, y = off % 32, off // 32
    items = a[ITEMS - WILLY_PTR:]
    mask = 0
    for i in range(5):
        if items[i * 5] == 0xFF:       # end of this cavern's item table
            break
        if items[i * 5] == 0:          # attr byte zeroed when collected
            mask |= 1 << i
    b = c.read_bytes(LEVEL, LIVES - LEVEL + 1)
    level = b[0]
    n_items = next(i for i in range(6) if i == 5 or items[i * 5] == 0xFF)
    cell = (level, x, y, mask)
    swm = 0
    if SWITCHES["cells"]:
        swm = switch_mask(c)
        cell += (swm,)
    cell += extra_cell(c, level, mask, n_items, x, y, items)
    if ((mask == (1 << n_items) - 1
            and (OPT["frame_cells"] == "on"
                 or (OPT["frame_cells"] == "near" and "for" in GUIDE
                     and GUIDE["for"](swm).portal_dist(x, y) <= NEAR_PORTAL)))
            or ((OPT["edge_frames"] == "on" or (OPT["edge_frames"] == "needed"
                                                and level in EDGE_CAVERNS))
                and not airborne and "for" in GUIDE
                and (x, y, facing) in GUIDE["for"](swm).edges)):
        # All items held: the last move into the portal can need an exact
        # take-off (Processing Plant: a right jump from the platform edge on
        # Willy's last animation frame), so keep his frame and facing apart.
        # Likewise standing at a platform edge facing the drop: a jump can
        # need the last pixel before it (Solar Power Generator, D to B).
        cell += (frame, facing)
    score = int("".join(str(v & 15) for v in b[SCORE - LEVEL:SCORE - LEVEL + 6]))
    lives = b[LIVES - LEVEL]
    return cell, level, score, lives


def reset_to_start(c):
    c.reset()
    for _ in range(10):
        c.step_attrs("-", FRAMES)


class Viewer:
    """A second, visible Fuse window that replays progress while the headless
    search runs at full speed. Shows the route to the newest best cell (most
    keys) and, when a cavern is cleared, its whole route; then that end state
    becomes the starting point for replays of the next cavern."""

    def __init__(self, args):
        # Fuse's own timer is left unthrottled (as in the search process) so the
        # per-frame pace alone sets the replay speed: 20 ms = real speed.
        self.proc, self.c = launch(args.fuse, args.snapshot, args.sock + ".watch",
                                   visual=True, speed=100000,
                                   pace_ms=args.watch_pace_ms)
        self._pace = args.watch_pace_ms
        self._stats, self._shown = "", None
        reset_to_start(self.c)
        self.c.cmd("SAVESTATE 0")          # start of the current cavern
        self.q = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def show_best(self, traj, cell):
        self.q.put(("best", list(traj), cell))

    def cavern_done(self, traj, next_level):
        self.q.put(("done", list(traj), next_level))

    def skip_to(self, actions, level):     # used on --resume: no pacing wanted
        self.q.put(("skip", list(actions), level))

    def set_stats(self, text):             # search stats for the overlay
        self._stats = text

    def _overlay(self):
        if self._stats != self._shown:
            self._shown = self._stats
            self.c.cmd("OVERLAY " + self._stats)

    def _check(self, kind, expect):
        """Warn if the replay did not end where the search said it would; the
        window then shows something other than the search found."""
        # Read directly, not with read_state: that runs on the search's
        # thread state (guides, switches, the airborne flag for the death
        # window) and could build a guide over the search's socket.
        a = self.c.read_bytes(WILLY_PTR, ITEMS - WILLY_PTR + 26)
        off = (a[0] | a[1] << 8) - 0x5C00
        items = a[ITEMS - WILLY_PTR:]
        mask = 0
        for i in range(5):
            if items[i * 5] == 0xFF:
                break
            if items[i * 5] == 0:
                mask |= 1 << i
        level = self.c.read_bytes(LEVEL, 1)[0]
        got = (level, off % 32, off // 32, mask) if kind == "best" else level
        want = tuple(expect[:4]) if kind == "best" else expect
        if got != want:
            print(f"    watch window diverged on a '{kind}' replay: "
                  f"got {got}, expected {want}", flush=True)

    def _run(self):
        while True:
            try:
                kind, traj, expect = self.q.get(timeout=0.5)
            except queue.Empty:
                self._overlay()
                continue
            if kind == "stop":
                return
            if kind == "best" and not self.q.empty():
                continue                  # something newer is waiting; skip
            self.c.cmd("LOADSTATE 0")
            if kind == "skip":
                self.c.mode_headless()
            for i, a in enumerate(traj):
                self.c.step_attrs(a if isinstance(a, str) else ACTIONS[a], FRAMES)
                if i % 25 == 0:
                    self._overlay()
            if kind == "skip":
                self.c.mode_visual(self._pace)
            self._check(kind, expect)
            if kind in ("done", "skip"):
                self.c.cmd("CLEARSTATES")
                self.c.cmd("SAVESTATE 0")

    def close(self):
        self.q.put(("stop", None, None))
        self.thread.join(timeout=600)
        self.c.cmd("QUIT")
        self.proc.wait(timeout=10)


PORTAL = 0x80B0            # portal position in the 0x5C00 attribute buffer
CAVERN_BUF, TILE_DEFS = 0x7E00, 0x220   # cavern data (0x7E00 here; items 0x8075 = +0x275); 8 tile records x 9 bytes
CONVEYOR_DIR = 0x806F      # 0 = belt carries Willy left, 1 = right (verified)
SWITCH_RANK = 10           # added to a switch's distance when it is the goal
UNREACHABLE = 60           # path distance used when the graph finds no route
# Measured: a jump lifts Willy about 2.5 rows. His head reaches 3 rows up
# (touching items and portals: Processing Plant's exit, Eugene's item 2) but
# he can only land on floor up to 2 rows higher (Solar Power Generator's
# top-left platform can't be reached from the ledge 3 rows below). A jump
# can carry him 4 columns.
JUMPS = [(dx, dy) for dy in (1, 2) for dx in range(-4, 5)]
TOUCH_RISE = 3


class Guide:
    """Path distances to each goal, from pathfinder.py's movement graph of the
    current cavern (walk, fall, jump arcs, conveyors). The graph treats Willy
    as one cell, so his position is taken as his feet: (x, y + 1) for the
    top-left cell (x, y) of his 2x2 sprite. Distances are approximate and only
    steer the search; Go-Explore still finds the real moves."""

    def __init__(self, c, items, n, portal, switches=()):
        layout = np.frombuffer(c.read_bytes(LAYOUT, 512), dtype=np.uint8).reshape(16, 32)
        tiles = c.read_bytes(CAVERN_BUF + TILE_DEFS, 8 * 9)
        attr = [tiles[i * 9] for i in range(8)]
        # The game holds Willy up on any tile but the background, so the cavern's
        # spare "extra" tile is floor too (Attack of the Mutant Telephones: the
        # top walkway back to the portal ledge), unless it is a Kong Beast
        # switch or drawn as background.
        floor = [attr[i] for i in (1, 2, 3, 4)]
        if OPT["extra_floor"] and not switches and attr[7] != attr[0]:
            floor.append(attr[7])
        solid = np.isin(layout, floor).astype(np.uint8) * 255
        nasty = np.isin(layout, [attr[i] for i in (5, 6)]).astype(np.uint8) * 255
        conveyor = (layout == attr[4]).astype(np.uint8) * 255
        # Crumbling floor holds Willy (stand, jump) but gives way under him
        # (fall through it): join the graphs with it solid and with it open.
        firm = np.isin(layout, [attr[i] for i in (1, 3, 4)]
                       + floor[4:]).astype(np.uint8) * 255
        # Willy is two columns wide: as the cell for his left column, a place is
        # blocked if either column is, and he stands if either has floor below.
        # (One column wide, he seemed to drop past ledges that hold him up.)
        def wide(grid, edge):
            w = grid.copy()
            w[:, :-1] |= grid[:, 1:]
            w[:, -1] = edge
            return w
        solid, firm = wide(solid, 255), wide(firm, 255)
        # Platform edges: (x, y, facing) where Willy stands but one more
        # column that way he wouldn't (facing: 1 = left, 0 = right).
        def stands(x, y):
            return (0 <= x < 32 and y + 2 < 16 and not solid[y, x]
                    and not solid[y + 1, x] and solid[y + 2, x])
        self.stands = stands
        self.edges = {(x, y, f) for y in range(14) for x in range(32)
                      for f, dx in ((1, -1), (0, 1))
                      if stands(x, y) and not stands(x + dx, y)}
        nasty, conveyor = wide(nasty, 0), wide(conveyor, 0)
        belt = 1 if c.read_bytes(CONVEYOR_DIR, 1)[0] else -1     # 0 left, 1 right
        graph = build_movement_graph(solid, nasty, conveyor, JUMPS, belt, False)
        for a, outs in build_movement_graph(firm, nasty, conveyor, JUMPS, belt, False).items():
            merged = graph.setdefault(a, [])
            merged.extend(b for b in outs if b not in merged)
        # A jump arc can't pass through a wall. Model it as a straight rise in
        # Willy's own two columns, then sideways travel along the landing rows
        # (in the game a jump blocked by a wall keeps rising and moves across
        # once clear, e.g. through the gap a Kong Beast switch opens).
        wall = np.isin(layout, [attr[3]])

        def clear(x, y, x2, y2):
            rise = wall[max(0, y2 - 1):y, x:x + 2]
            across = wall[max(0, y2 - 1):y2 + 1, min(x, x2):max(x, x2) + 2]
            return not rise.any() and not across.any()
        for (x, y), outs in graph.items() if OPT["wall_arcs"] or switches else ():
            graph[(x, y)] = [(x2, y2) for (x2, y2) in outs
                             if (y2 >= y and abs(x2 - x) <= 1) or clear(x, y, x2, y2)]
        # Momentum on a belt: arriving on a belt from off it while moving against
        # it, and holding that way, Willy keeps walking against it and can jump
        # off that way (Solar Power Generator: onto K, on to L). Standing on a
        # belt, or arriving with it, he can't turn against it. Such positions
        # are ("mom", x, y) nodes.
        if OPT["momentum"] and conveyor.any():
            against = -belt
            on_belt = lambda x, y: y + 1 < 16 and conveyor[y + 1, x] != 0
            rev = build_movement_graph(solid, nasty, conveyor, JUMPS, against, False)
            for (x, y), outs in list(graph.items()):
                if on_belt(x, y):
                    continue
                for (x2, y2) in list(outs):
                    if on_belt(x2, y2) and (x2 - x) * against > 0:
                        outs.append(("mom", x2, y2))
            for (x, y) in [k for k in graph if k[0] != "air" and on_belt(*k)]:
                node, nxt = ("mom", x, y), []
                for (x2, y2) in rev.get((x, y), []):
                    if (x2 - x) * against > 0 or (x2 == x and y2 < y):
                        if y2 == y and abs(x2 - x) == 1 and on_belt(x2, y2):
                            nxt.append(("mom", x2, y2))      # keep walking against
                        else:
                            nxt.append((x2, y2))              # step off, or jump
                nxt.append((x, y))                            # stop: belt takes over
                graph[node] = nxt
        # The top of a jump, TOUCH_RISE rows up: a mid-air node ("air", x, y)
        # that touches what is there and can only fall, never stand.
        free = (solid == 0) & (nasty == 0)
        for key in list(graph):
            if len(key) != 2:
                continue                                  # belt-momentum nodes
            x, y = key
            if y + 1 < 16 and not solid[y + 1, x]:
                continue                                  # jumps start from floor
            on_belt = y + 1 < 16 and conveyor[y + 1, x]
            for dx in range(-4, 5):
                x2, y2 = x + dx, y - TOUCH_RISE
                if not (0 <= x2 < 32 and y2 >= 0 and free[y2, x2]):
                    continue
                if on_belt and dx * belt < 0:
                    continue
                if (OPT["wall_arcs"] or switches) and not clear(x, y, x2, y2):
                    continue
                apex = ("air", x2, y2)
                graph[(x, y)].append(apex)
                below = (x2, y2 + 1)
                graph[apex] = [below] if below in graph else []
        self.reverse = {}
        for a, outs in graph.items():
            for b in outs:
                self.reverse.setdefault(b, []).append(a)
        self.graph = graph
        self.item_fields = []
        for i in range(n):
            iy, ix = divmod((items[i * 5 + 1] | items[i * 5 + 2] << 8) - 0x5C00, 32)
            # Willy (x..x+1, y..y+1) overlaps the item: feet x in {ix-1, ix},
            # feet y in {iy, iy+1}.
            self.item_fields.append(self._field(
                [(fx, fy) for fx in (ix - 1, ix) for fy in (iy, iy + 1)]))
        py, px = portal
        self.portal_field = self._field([(px, py + 1)])   # Willy's cell == portal
        self.switch_fields = [self._field([(fx, fy) for fx in (sx - 1, sx)
                                           for fy in (sy, sy + 1)])
                              for sy, sx in switches]

    def _field(self, targets):
        """Multi-source BFS backwards from the targets: steps to reach one.
        A target is reached standing or at the top of a jump ("air" node)."""
        dist = {t: 0 for t in targets if t in self.graph}
        dist.update({(k,) + t: 0 for t in targets for k in ("air", "mom")
                     if (k,) + t in self.graph})
        q = deque(dist)
        while q:
            cur = q.popleft()
            for prev in self.reverse.get(cur, []):
                if prev not in dist:
                    dist[prev] = dist[cur] + 1
                    q.append(prev)
        return dist

    def goal_dist(self, x, y, mask, n, swm=0):
        feet = (x, y + 1)
        missing = [f for i, f in enumerate(self.item_fields) if not mask >> i & 1]
        fields = missing or [self.portal_field]
        d = min(f.get(feet, UNREACHABLE) for f in fields)
        if d >= UNREACHABLE:
            # Nothing left is reachable in this layout: head for a switch not
            # yet thrown (it may open the way), ranked behind real goals.
            sw = [f.get(feet, UNREACHABLE) for i, f in enumerate(self.switch_fields)
                  if not swm >> i & 1]
            if sw and min(sw) < UNREACHABLE:
                d = min(UNREACHABLE - 1, SWITCH_RANK + min(sw))
        return d

    def landing(self, x, y):
        """Where Willy would come to rest dropping straight down from (x, y)."""
        while y < 14 and not self.stands(x, y):
            y += 1
        return y

    def portal_dist(self, x, y):
        return self.portal_field.get((x, y + 1), UNREACHABLE)


GUIDE = {}                 # the current cavern's Guide lookup, for read_state

# Switches (the Kong Beast caverns): cavern tiles of the "extra" kind whose
# graphic flips when Willy throws them. Thrown is read from the game's sprite-
# free background buffer at 0x6000: the bottom pixel row of the tile is
# mirrored (0x60 -> 0x06). Their effects (a wall opening, a ledge vanishing)
# change the layout, so they go into the cell and select the guidance graph.
SWITCHES = {"cells": [], "thrown": []}
BG_BUF = 0x6000


def find_switches(c, layout, tiles):
    attr, g7 = tiles[7 * 9], tiles[7 * 9 + 8]          # extra tile, bottom row
    flipped = int(f"{g7:08b}"[::-1], 2)
    cells = [divmod(i, 32) for i in range(512) if layout[i] == attr]
    if not OPT["switches"] or flipped == g7 or not 1 <= len(cells) <= 4:
        return [], []
    return cells, [flipped] * len(cells)


def switch_mask(c):
    m = 0
    for i, ((r, col), thrown) in enumerate(zip(SWITCHES["cells"], SWITCHES["thrown"])):
        addr = BG_BUF + ((r & 0x18) << 8) + ((r & 7) << 5) + col + 7 * 256
        if c.read_bytes(addr, 1)[0] == thrown:
            m |= 1 << i
    return m


def dump_archive(c, archive, level, path):
    """When a cavern times out: save every cell, and print per keys mask how
    many cells hold it and how close the nearest one got to the portal."""
    b = c.read_bytes(PORTAL, 2)
    py, px = divmod((b[0] | b[1] << 8) - 0x5C00, 32)
    items = c.read_bytes(ITEMS, 26)
    pos = []
    for i in range(5):
        if items[i * 5] == 0xFF:
            break
        pos.append(divmod((items[i * 5 + 1] | items[i * 5 + 2] << 8) - 0x5C00, 32))
    print(f"    portal at row/col ({py}, {px}); items at "
          + ", ".join(f"{i}:{r},{q}" for i, (r, q) in enumerate(pos)), flush=True)
    by_mask = {}
    for k, e in archive.items():
        by_mask.setdefault(k[3], []).append((k, e))
    for mask in sorted(by_mask, key=lambda m: (-bin(m).count("1"), m)):
        cells = by_mask[mask]
        held = [i for i in range(len(pos)) if mask >> i & 1]
        missing = [i for i in range(len(pos)) if not mask >> i & 1]
        k, e = min(cells, key=lambda ke: abs(ke[0][1] - px) + abs(ke[0][2] - py))
        line = (f"    held {held} missing {missing}: {len(cells)} cells, chosen "
                f"{sum(e['chosen'] for _, e in cells)} times; nearest portal "
                f"({k[2]},{k[1]}) dist {abs(k[1] - px) + abs(k[2] - py)}")
        bands = sorted({k[4] for k, _ in cells if len(k) > 4})
        if bands:
            line += f"; Eugene bands {bands}"
        print(line, flush=True)
    json.dump(dict(portal=[py, px], items=pos,
                   cells=[dict(cell=list(k), steps=len(e["traj"]), chosen=e["chosen"],
                               seen=e["seen"], lives=e["lives"],
                               # routes only for all-keys cells, to keep it small
                               **({"traj": [ACTIONS[a] for a in e["traj"]]}
                                  if k[3] == (1 << len(pos)) - 1 else {}))
                          for k, e in archive.items()]),
              open(path, "w"))
    print(f"    archive written to {path}", flush=True)


def search_cavern(c, args, t_limit, viewer=None):
    """Search from the current emulator state until the cavern changes.
    Returns (actions, stats) on success or (None, stats) on timeout."""
    c.cmd("CLEARSTATES")
    c.cmd("SAVESTATE 0")                   # cavern root: the returned route starts here
    # After a cavern is cleared the game spends ~45 steps adding the leftover
    # air to the score. The cavern number has already moved on but the item
    # table still holds the old cavern's items, all collected, so the start
    # would look like an all-keys cell. Wait it out; the waiting steps are part
    # of every route, so replays from slot 0 stay in step.
    wait = []
    while True:
        items = c.read_bytes(ITEMS, 26)
        n = next(i for i in range(6) if i == 5 or items[i * 5] == 0xFF)
        if (not OPT["tally_wait"] or args.start_actions or len(wait) >= 300
                or any(items[i * 5] for i in range(n))):
            break
        c.step_attrs(ACTIONS[0], FRAMES)
        wait.append(0)
    full_mask = (1 << n) - 1
    pb = c.read_bytes(PORTAL, 2)
    portal_rc = divmod((pb[0] | pb[1] << 8) - 0x5C00, 32)
    sw_cells, sw_thrown = find_switches(c, c.read_bytes(LAYOUT, 512),
                                        c.read_bytes(CAVERN_BUF + TILE_DEFS, 8 * 9))
    SWITCHES.update(cells=sw_cells, thrown=sw_thrown)
    if sw_cells:
        print(f"    switches at {sw_cells}", flush=True)
    guides = {}

    def guide_for(swm):
        """Guidance for a switch state, built from the layout when that state
        is first seen (walls opened, ledges gone)."""
        if swm not in guides:
            guides[swm] = Guide(c, items, n, portal_rc, sw_cells)
        return guides[swm]
    GUIDE["for"] = guide_for
    guide = guide_for(0)
    root_layout = c.read_bytes(LAYOUT, 512)
    cell0, level0, _, lives0 = read_state(c, root_layout)
    # Random streams per cavern, and separate for choosing cells and for
    # exploring from them: a cavern's search then doesn't depend on how many
    # draws the caverns before it used, so a full run matches the benchmark.
    sel_rng = random.Random(f"select:{args.seed}:{level0}")
    rng = random.Random(f"explore:{args.seed}:{level0}")
    c.cmd("SAVESTATE 1")
    archive = {cell0: dict(slot=1, traj=wait, chosen=0, seen=1, lives=lives0,
                           d=guide.goal_dist(cell0[1], cell0[2], cell0[3], n,
                                             cell0[4] if sw_cells else 0))}
    next_slot, free_slots = 2, []
    t0, it, steps_total, best_keys = time.time(), 0, 0, 0
    pb = c.read_bytes(PORTAL, 2)
    py, px = divmod((pb[0] | pb[1] << 8) - 0x5C00, 32)
    item_pos = [divmod((items[i * 5 + 1] | items[i * 5 + 2] << 8) - 0x5C00, 32)
                for i in range(n)]

    def goal_dist(cell, air=False, between=False):
        """Path distance to the next goal: the nearest missing item, or the
        portal once every item is held (it is shut until then). A jump can't be
        steered, so a cell saved in mid-air is scored from where Willy would
        land dropping straight down: scored as if he stood there, a jump from
        below that passes a ledge it can't land on looked a move from the
        goal (Attack of the Mutant Telephones, under the portal ledge). A jump
        that does land saves its landing cell with its own distance. Between
        two rows Willy is lower than his cell's row says, so the drop starts a
        row down (a jump from below passing a ledge it is too low to land on)."""
        swm = cell[4] if sw_cells else 0
        g = guide_for(swm)
        y = cell[2]
        if air and OPT["landing"]:
            y = g.landing(cell[1], y + 1 if between else y)
        return g.goal_dist(cell[1], y, cell[3], n, swm)

    # Most promising cell so far: most keys, then nearest its next goal. The
    # watch window replays it when it improves (at most every WATCH_EVERY
    # seconds), so long stretches at the same key count still show progress.
    near, shown_near, last_show = None, None, 0.0

    mask_chosen = {}
    mask_idle = {}             # choices of each mask since it last produced a cell
    keys_it = None              # iteration at which all keys were first held
    while (time.time() - t0 < t_limit
           and not (args.cavern_iterations and it >= args.cavern_iterations)):
        it += 1
        # Two-level choice: first a keys mask, then a cell holding it. Masks
        # are favoured when rarely chosen, with only a mild bonus per key, so
        # a small mask (a different collection order) is not drowned out by
        # the hundreds of cells of the order found first.
        if OPT["selection"] == "keys":
            # Original: one choice over all cells, favouring more keys.
            cells = list(archive)
            weights = [(1 / math.sqrt(1 + archive[k]["chosen"])
                        + 0.5 / math.sqrt(1 + archive[k]["seen"]))
                       * (1 + bin(k[3]).count("1")) ** 2 for k in cells]
        elif (OPT["exploit"] and keys_it is not None
              and sel_rng.random() < EXPLOIT_P):
            cells = [k for k in archive if k[3] == full_mask]
            dmin = min(archive[k]["d"] for k in cells)
            cells = [k for k in cells if archive[k]["d"] <= dmin + EXPLOIT_SLACK]
            weights = [1 / (1 + archive[k]["chosen"]) for k in cells]
        else:
            groups = {}
            for k in archive:
                groups.setdefault(k[3], []).append(k)
            masks = list(groups)
            mw = [(1 + bin(m).count("1")) / math.sqrt(1 + mask_chosen.get(m, 0))
                  * (BARREN_WEIGHT if OPT["barren"]
                     and mask_idle.get(m, 0) >= BARREN_TRIES else 1)
                  for m in masks]
            m = sel_rng.choices(masks, mw)[0]
            mask_chosen[m] = mask_chosen.get(m, 0) + 1
            cells = groups[m]
            weights = []
            for k in cells:
                e = archive[k]
                w = 1 / math.sqrt(1 + e["chosen"]) + 0.5 / math.sqrt(1 + e["seen"])
                if OPT["selection"] == "path":
                    # Prefer cells nearer the next goal by path (Guide), while
                    # the rarely-chosen term keeps others in rotation.
                    w /= 1 + e["d"] / 3
                if OPT["sweep"] and e["d"] <= 1 and e.get("sw", 0) < len(SWEEP):
                    w *= 4                 # finish sweeping the last move first
                weights.append(w)
        k0 = sel_rng.choices(cells, weights)[0]
        e0 = archive[k0]
        mask_idle[k0[3]] = mask_idle.get(k0[3], 0) + 1
        e0["chosen"] += 1
        c.cmd(f"LOADSTATE {e0['slot']}")
        traj, lives_prev = list(e0["traj"]), e0["lives"]
        pending = []
        a = rng.randrange(len(ACTIONS))
        died = False
        ground = -1                # last step Willy stood on something
        window = DEATH_WINDOW
        plan = []
        if OPT["sweep"] and e0["d"] <= 1 and e0.get("sw", 0) < len(SWEEP):
            e0["sw"] = e0.get("sw", 0) + 1
            pre, act, hold = SWEEP[e0["sw"] - 1]
            plan = [0] * pre + [act] * hold + [0] * 12
        for s in range(args.explore_steps):
            if s < len(plan):
                a = plan[s]
            elif rng.random() > args.repeat_p:
                a = rng.randrange(len(ACTIONS))
            try:
                c.step_attrs(ACTIONS[a], FRAMES)
            except RuntimeError as err:
                if "stalled" not in str(err):
                    raise
                # The emulator stopped completing frames. Keep what is needed
                # to reproduce it (this cavern's route from its root, i.e. the
                # end of the caverns already in --out), then treat it as a
                # death; the next LOADSTATE restores a clean machine.
                path = f"{args.out}.stall.json"
                json.dump(dict(cavern=level0, error=str(err),
                               actions=[ACTIONS[x] for x in traj + [a]]),
                          open(path, "w"))
                print(f"    [{time.time()-t0:5.0f}s] emulator stalled ({err}); "
                      f"route saved to {path}", flush=True)
                died = True
                break
            traj.append(a)
            steps_total += 1
            cell, level, score, lives = read_state(c, root_layout)
            if level != level0:
                # Only the next cavern counts. A death on the last life does
                # not lower the lives byte: the game shows Game Over and goes
                # back to the title screen with the cavern reset to 0.
                if level == level0 + 1:
                    return traj, dict(seconds=time.time() - t0, iterations=it, keys_it=keys_it,
                                      steps=steps_total, cells=len(archive))
                died = True
                break
            if lives < lives_prev or dead_end(c, level, cell[3], full_mask):
                died = True
                if lives < lives_prev and OPT["death_window"] == "airborne":
                    # (checked before this step's state: by the time the
                    # lives byte drops Willy has respawned, standing)
                    window = max(s - ground, GROUNDED_WINDOW)
                break
            if STATE["airborne"] == 0:
                ground = s
            lives_prev = lives             # extra lives are fine
            if cell in archive:
                archive[cell]["seen"] += 1
                if len(traj) >= len(archive[cell]["traj"]):
                    continue
            elif any(p[1] == cell for p in pending):
                continue
            if free_slots:
                slot = free_slots.pop()
            else:
                slot, next_slot = next_slot, next_slot + 1
            c.cmd(f"SAVESTATE {slot}")
            pending.append((s, cell, list(traj), slot, lives,
                            (STATE["airborne"] != 0, STATE["between_rows"])))
        cutoff = s - window if died else args.explore_steps
        for (si, cell, tr, slot, lv, air) in pending:
            if si > cutoff:
                free_slots.append(slot)
                continue
            if cell in archive:
                free_slots.append(archive[cell]["slot"])
                archive[cell].update(traj=tr, slot=slot, lives=lv,
                                     d=goal_dist(cell, *air))
            else:
                mask_idle[k0[3]] = 0       # the starting mask is still productive
                archive[cell] = dict(slot=slot, traj=tr, chosen=0, seen=1, lives=lv,
                                     d=goal_dist(cell, *air))
                nk = bin(cell[3]).count("1")
                dist = archive[cell]["d"]
                if near is None or (nk, -dist) > (near[0], -near[1]):
                    near = (nk, dist, cell, tr)
                if nk > best_keys:
                    best_keys = nk
                    if nk == n and keys_it is None:
                        keys_it = it
                    if viewer:
                        viewer.show_best(tr, cell)
                        shown_near, last_show = (nk, dist), time.time()
                    print(f"    [{time.time()-t0:5.0f}s] {nk} key(s), "
                          f"route {len(tr)} steps", flush=True)
        if (viewer and near and (near[0], near[1]) != shown_near
                and time.time() - last_show >= WATCH_EVERY):
            viewer.show_best(near[3], near[2])
            shown_near, last_show = (near[0], near[1]), time.time()
            goal = "the portal" if near[0] == n else "the next item"
            print(f"    [{time.time()-t0:5.0f}s] watch: replaying {near[0]} key(s), "
                  f"{near[1]} from {goal}", flush=True)
        if viewer and it % 200 == 0:
            info = c.cmd("STATEINFO").split()
            viewer.set_stats(f"CAVERN {level0} KEYS {best_keys} "
                             f"GOAL {near[1] if near else '-'} CELLS {len(archive)} "
                             f"SAVES {info[1]} {int(info[2])/2**20:.1f}MB "
                             f"{time.time()-t0:.0f}S")
        if it % 1000 == 0:
            info = c.cmd("STATEINFO").split()
            print(f"    [{time.time()-t0:5.0f}s] it {it} cells {len(archive)} "
                  f"best_keys {best_keys} saves {info[1]} "
                  f"({int(info[2])/2**20:.0f} MB)", flush=True)
    dump_archive(c, archive, level0, f"{args.out}.cavern{level0}.archive.json")
    return None, dict(seconds=time.time() - t0, iterations=it, keys_it=keys_it, steps=steps_total,
                      cells=len(archive), best_keys=best_keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuse", default="/home/claude/fuse/fuse")
    ap.add_argument("--snapshot", default="/home/claude/play_manic_miner/manicminer.szx")
    ap.add_argument("--sock", default="/tmp/fuse-ml.sock")
    ap.add_argument("--caverns", type=int, default=20, help="stop after this many")
    ap.add_argument("--cavern-iterations", type=int, default=0,
                    help="give up on a cavern after this many iterations (0 = no "
                         "limit); unlike minutes, unaffected by how busy the machine is")
    ap.add_argument("--cavern-minutes", type=float, default=30,
                    help="give up on a cavern after this long")
    ap.add_argument("--total-minutes", type=float, default=0,
                    help="stop the whole run after this long (0 = no limit)")
    ap.add_argument("--start-actions", default="",
                    help="JSON list of actions to play after --resume before searching "
                         "(start part-way into a cavern, for benchmarking)")
    ap.add_argument("--explore-steps", type=int, default=60)
    ap.add_argument("--repeat-p", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default="route_all.json")
    ap.add_argument("--resume", action="store_true",
                    help="replay the route in --out, then keep going")
    ap.add_argument("--visual", action="store_true",
                    help="show the emulator window while searching")
    ap.add_argument("--speed", type=int, default=100000, help="Fuse speed %%")
    ap.add_argument("--pace-ms", type=int, default=0,
                    help="visual mode: delay per emulated frame")
    ap.add_argument("--watch", action="store_true",
                    help="search headless, and replay progress in a second window")
    ap.add_argument("--watch-pace-ms", type=int, default=10,
                    help="watch window: delay per frame (20 = real speed, 10 = 2x)")
    ap.add_argument("--selection", choices=["mask", "keys", "path"], default="path",
                    help="cell choice: keys mask first (mask); mask first, then "
                         "cells nearer the next goal by path (path); or one "
                         "weighted choice favouring more keys (keys, the original)")
    for name, what in (("momentum", "guidance: Willy keeps moving against a belt he lands on that way"),
                       ("wall-arcs", "guidance: jumps can't pass through walls"),
                       ("switches", "switch state in cells and switch-aware guidance"),
                       ("barren", "down-weight keys masks that stopped producing cells"),
                       ("extra-floor", "guidance: Willy can stand on the cavern's extra tile"),
                       ("landing", "guidance: score a mid-jump cell from where Willy would land"),
                       ("exploit", "once all keys are held, often choose the cells nearest the portal"),
                       ("sweep", "try a fixed set of last moves next to a goal"),
                       ("eugene", "Eugene's Lair timing cells and parked rule"),
                       ("tally-wait", "wait out the score tally at cavern start")):
        ap.add_argument(f"--{name}", choices=["on", "off"],
                        default="on" if OPT[name.replace("-", "_")] else "off", help=what)
    ap.add_argument("--edge-frames", choices=["on", "off", "needed"], default="needed",
                    help="frame and facing in cells at a platform edge facing the "
                         f"drop: always, never, or only in caverns {sorted(EDGE_CAVERNS)}")
    ap.add_argument("--death-window", choices=["airborne", "steps"], default="airborne",
                    help="on a death, discard new cells from the fatal jump or fall "
                         f"(airborne) or from the last {DEATH_WINDOW} steps (steps)")
    ap.add_argument("--frame-cells", choices=["on", "off", "near"], default="near",
                    help="Willy's frame and facing in all-keys cells: always, "
                         f"never, or within {NEAR_PORTAL} path moves of the portal")
    args = ap.parse_args()
    OPT.update(selection=args.selection, eugene=args.eugene == "on",
               frame_cells=args.frame_cells, tally_wait=args.tally_wait == "on",
               sweep=args.sweep == "on", barren=args.barren == "on",
               switches=args.switches == "on", wall_arcs=args.wall_arcs == "on",
               momentum=args.momentum == "on", edge_frames=args.edge_frames, death_window=args.death_window,
               exploit=args.exploit == "on", extra_floor=args.extra_floor == "on",
               landing=args.landing == "on")

    proc, c = launch(args.fuse, args.snapshot, args.sock, args.visual,
                     args.speed, args.pace_ms)
    reset_to_start(c)
    done = dict(frames_per_action=FRAMES,
                warmup="10 x ('-', 3 frames) after RESET", caverns=[])
    if args.resume and os.path.exists(args.out):
        done = json.load(open(args.out))
        for seg in done["caverns"]:
            for a in seg["actions"]:
                c.step_attrs(a, FRAMES)
        print(f"resumed after {len(done['caverns'])} cavern(s)", flush=True)

    prefix = []
    if args.start_actions:
        # Benchmarking one phase of a cavern: start the search part-way in,
        # e.g. with all keys held. The prefix is kept in the saved route so the
        # route still verifies from reset.
        prefix = json.load(open(args.start_actions))
        for a in prefix:
            c.step_attrs(a, FRAMES)
        print(f"started {len(prefix)} steps into the cavern", flush=True)

    viewer = Viewer(args) if args.watch else None
    if viewer and done["caverns"]:
        viewer.skip_to([a for seg in done["caverns"] for a in seg["actions"]],
                       done["caverns"][-1]["cavern"] + 1)

    t_start = time.time()
    while len(done["caverns"]) < args.caverns:
        _, level, score, lives = read_state(c, bytes(512))
        left = args.cavern_minutes * 60
        if args.total_minutes:
            left = min(left, args.total_minutes * 60 - (time.time() - t_start))
            if left <= 5:
                print("total time used up", flush=True)
                break
        name = CAVERNS[level] if level < len(CAVERNS) else f"cavern {level}"
        print(f"cavern {level} ({name}): score {score}, lives {lives}", flush=True)
        traj, stats = search_cavern(c, args, left, viewer)
        if traj is None:
            print(f"  not solved in {stats['seconds']:.0f}s, {stats['iterations']} iterations "
                  f"(best keys {stats['best_keys']}, cells {stats['cells']}; "
                  f"all keys at iteration {stats['keys_it']})", flush=True)
            break
        print(f"  solved in {stats['seconds']:.0f}s, {stats['iterations']} iterations; "
              f"route {len(traj)} actions ({len(traj)*FRAMES/50:.0f}s game time); "
              f"all keys at iteration {stats['keys_it']}", flush=True)
        # Leave the emulator at the end of this cavern's route for the next search.
        c.cmd("LOADSTATE 0")
        for a in traj:
            c.step_attrs(ACTIONS[a], FRAMES)
        if viewer:
            viewer.cavern_done(traj, level + 1)
        done["caverns"].append(dict(cavern=level, name=name,
                                    actions=prefix + [ACTIONS[a] for a in traj],
                                    search_seconds=round(stats["seconds"])))
        json.dump(done, open(args.out, "w"))
        prefix = []

    # Verify the whole route from a clean reset, with no save states involved.
    if done["caverns"]:
        reset_to_start(c)
        for seg in done["caverns"]:
            for a in seg["actions"]:
                c.step_attrs(a, FRAMES)
        _, level, score, lives = read_state(c, bytes(512))
        done["verified_end_cavern"], done["verified_score"] = level, score
        json.dump(done, open(args.out, "w"))
        print(f"verified from reset: {len(done['caverns'])} cavern(s) cleared, "
              f"now in cavern {level}, score {score}, lives {lives}", flush=True)
    if viewer:
        print("waiting for the watch window to finish its replay...", flush=True)
        viewer.close()
    c.cmd("QUIT")
    proc.wait(timeout=10)


if __name__ == "__main__":
    main()
