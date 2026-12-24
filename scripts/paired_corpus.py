"""Deterministic paired-corpus selection shared by cloud and local benchmarks."""
import random

SHARDS = 4
N = 80
FLUID_N = 200

def select(rows, *, fluid_pair=False):
    """Select 80 or 200 checksum-distinct clips, balanced by direction and origin."""
    if len(rows) != 1000 or len({r["id"] for r in rows}) != 1000:
        raise ValueError("Expected the prepared 1000-recording corpus")
    rng = random.Random(20261222)
    groups = []
    size = 50 if fluid_pair else 20
    for language in ("es", "en"):
        subset = [r for r in rows if r["source"] == language]
        for origin, condition, count in (("FLEURS", "original", size),
                                          ("synthetic", "clean", 30 if fluid_pair else 10),
                                          ("synthetic", "quiet", 10 if fluid_pair else 5),
                                          ("synthetic", "noise-15db", 10 if fluid_pair else 5)):
            eligible = sorted((r for r in subset if r["origin"] == origin
                               and r["condition"] == condition), key=lambda r: r["id"])
            groups.extend(rng.sample(eligible, count))
    rng.shuffle(groups)
    # Distribute language and origin evenly across all four workers.
    ordered = []
    for language in ("es", "en"):
        for origin in ("FLEURS", "synthetic"):
            ordered.append([r for r in groups if r["source"] == language and r["origin"] == origin])
    selected = []
    for shard in range(SHARDS):
        shard_rows = [r for group_index, group in enumerate(ordered)
                      for i, r in enumerate(group) if (i + group_index) % SHARDS == shard]
        if not fluid_pair:
            shard_rows = [r for group in ordered for r in group[shard*5:(shard+1)*5]]
        rng.shuffle(shard_rows)
        selected.extend(dict(r, provider_shard=shard) for r in shard_rows)
    count = FLUID_N if fluid_pair else N
    if len(selected) != count or len({r["sha256"] for r in selected}) != count:
        raise ValueError(f"Expected {count} distinct waveforms")
    if any(not 0 < r["duration_ms"] <= 25000 for r in selected):
        raise ValueError("Invalid audio duration")
    return selected
