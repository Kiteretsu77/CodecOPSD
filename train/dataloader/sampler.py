"""Build one reproducible global batch and supervision interval per update."""

import random
from collections import defaultdict

from ..config import ANYFLOW, STEPS, teacher_for_update, world_size
from .audio import is_audio
from .dataset import PICTURES

BALANCE_WINDOW = 128


def sample_cost(row):
    refs = row["references"]
    audio = sum(is_audio(ref) for ref in refs)
    videos = sum(not ref.lower().endswith(PICTURES) and not is_audio(ref) for ref in refs)
    images = len(refs) - videos - audio
    return row["frames"] * row["height"] * row["width"] * (1 + 0.65 * videos + 0.07 * (images + audio))


def make_plan(cfg, rows):
    """One long batch per four updates, with the same draws for both world sizes."""
    world_size(cfg)
    rng = random.Random(cfg["seed"])
    pools, decks, cost = defaultdict(list), defaultdict(list), {}
    for i, row in enumerate(rows):
        refs, frames = row["references"], row["frames"]
        pools[frames > 56, len(refs) > 1].append(i)
        cost[i] = sample_cost(row)
    for long in (False, True):
        if len(pools[long, False]) < 2 or len(pools[long, True]) < 6:
            raise ValueError(
                "Each length pool (<=56 and >56 frames) needs at least 2 single and 6 multi-reference inputs"
            )

    def take(key, n):
        deck = decks[key]
        if len(deck) < n:
            # At a wrap, prefer new IDs over IDs left at the tail of the previous deck.
            remaining = set(deck)
            new = pools[key].copy()
            rng.shuffle(new)
            new.sort(key=lambda i: i in remaining, reverse=True)
            deck[:0] = new
        return [deck.pop() for _ in range(n)]

    plan = []
    for step in range(cfg["updates"]):
        if step % 4 == 0:
            # Keep the original RNG draws so resumed runs see the same sample IDs.
            intervals = list(range(STEPS[ANYFLOW]))
            rng.shuffle(intervals)
            lengths = [False, False, False, True]
            if step:
                rng.shuffle(lengths)
        long = lengths[step % 4]
        batch = take((long, False), 2) + take((long, True), 6)
        rng.shuffle(batch)
        batch.sort(key=cost.__getitem__)
        ranks = list(range(4))
        rng.shuffle(ranks)
        # Pair a small sample with a large one on each GPU.
        indices = tuple(batch[i] for i in ranks) + tuple(batch[7 - i] for i in ranks)
        plan.append((intervals[step % 4], indices))
    return plan


def training_plan(cfg, rows):
    """Draw interval decks independently for each teacher that uses the batch plan."""
    plan = make_plan(cfg, rows)
    sampler = cfg["codecopsd"]["sampler"]
    if sampler != ANYFLOW:
        rng = random.Random(cfg["seed"])
        decks = {teacher: [] for teacher in STEPS}
        for step, (_, batch) in enumerate(plan):
            teacher = teacher_for_update(sampler, step)
            if not decks[teacher]:
                decks[teacher] = list(range(STEPS[teacher]))
                rng.shuffle(decks[teacher])
            plan[step] = decks[teacher].pop(), batch
    if cfg.get("balance_batches", False):
        balance_plan(plan, rows, sampler)
    return plan


def balance_plan(plan, rows, sampler):
    """Regroup draws within each teacher, interval, length and reference-count pool."""
    costs = [sample_cost(row) for row in rows]
    multiple = [len(row["references"]) > 1 for row in rows]

    def peak(batch):
        return max(costs[idx] for idx in batch)

    for begin in range(0, len(plan), BALANCE_WINDOW):
        groups = defaultdict(list)
        for step in range(begin, min(begin + BALANCE_WINDOW, len(plan))):
            interval, batch = plan[step]
            groups[teacher_for_update(sampler, step), interval, rows[batch[0]]["frames"] > 56].append(step)
        for slots in groups.values():
            if len(slots) < 2:
                continue
            original = [plan[step][1] for step in slots]
            single = sorted((idx for batch in original for idx in batch if not multiple[idx]), key=costs.__getitem__)
            multi = sorted((idx for batch in original for idx in batch if multiple[idx]), key=costs.__getitem__)
            batches = [tuple(single[2 * i : 2 * i + 2] + multi[6 * i : 6 * i + 6]) for i in range(len(slots))]
            if any(len(set(batch)) != 8 for batch in batches):
                # A window can straddle a reshuffled deck. Keep its valid original draws.
                continue
            if sum(map(peak, batches)) >= sum(map(peak, original)):
                continue
            slots.sort(key=lambda step: peak(plan[step][1]))
            for step, batch in zip(slots, sorted(batches, key=peak), strict=True):
                rotation = step % len(batch)
                plan[step] = (plan[step][0], batch[rotation:] + batch[:rotation])
