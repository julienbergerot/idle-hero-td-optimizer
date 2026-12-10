"""Exhaustive best-team search, vectorised with numpy.

`evaluate` rebuilds Counters and dataclasses for every team, which is fine for one
team and far too slow for millions. This module compiles the dataset once for a
given config, ranks and levels:

* every hero's **milestones** become a fixed per-copy vector (they never depend on
  the rest of the team), so a batch's milestone totals are one matrix product;
* every **synergy** becomes an owner, a list of eligible partners and a threshold,
  so its activation over a whole batch is a handful of array operations.

With `personal`, gold, boss gold and damage are scored on the team's best tower
(`calc.evaluate(personal=True)`): each hero's personal bonuses are compiled apart,
added to the global totals of the teams that field that hero, and the best wins.

Teams are enumerated as count vectors (how many copies of each hero), never as
orderings, so each composition is scored exactly once. Only the stats that feed the
chosen metric are compiled. The formulas mirror `calc.evaluate` term for term; the
tests check the two agree.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .calc import (
    MIN_PARTNERS_FOR_DISCOUNT,
    OVERFLOW_AMOUNT_PER_PERCENT,
    PERSONAL_METRICS,
    SUPER_FACTOR,
    ULTRA_FACTOR,
    Team,
)
from .config import PlayerConfig
from .data import MAX_LEVEL, MAX_RANK, Dataset, load

TEAM_SIZE = 10
MAX_COPIES = 3

#: Stats each metric reads. Anything else cannot change the metric, so it is not compiled.
METRIC_STATS: dict[str, tuple[str, ...]] = {
    "exp": ("killExp", "expSuperChance", "expSuperAmount", "expUltraChance",
            "expUltraAmount"),
    "boss_exp": ("killExp", "expSuperChance", "expSuperAmount", "expUltraChance",
                 "expUltraAmount", "bossExp"),
    "gold": ("killGold", "goldSuperChance", "goldSuperAmount", "goldUltraChance",
             "goldUltraAmount"),
    "boss_gold": ("killGold", "goldSuperChance", "goldSuperAmount", "goldUltraChance",
                  "goldUltraAmount", "bossGold"),
    "energy": ("energyIncome", "energySuperChance", "energySuperAmount",
               "energyUltraChance", "energyUltraAmount"),
    "mage_energy": ("energyIncome", "energySuperChance", "energySuperAmount",
                    "energyUltraChance", "energyUltraAmount", "powerMageEnergy"),
    "damage": ("damage", "critChance", "critDmg", "superCritChance", "superCritDmg",
               "ultraCritChance", "ultraCritDmg"),
}

#: Rows scored per numpy batch. Bounds memory at roughly batch * heroes * 8 bytes.
BATCH_ROWS = 250_000
#: Largest pre-built suffix table (see `_enumerate`).
SUFFIX_ROWS = 2_000_000


# ------------------------------------------------------------------ compilation


@dataclass(frozen=True)
class _Synergy:
    owner: int
    partners: tuple[tuple[int, int], ...]  # (hero index, copies required), eligible only
    needed: int  # partner slots that must be filled, after any discount
    stat: int
    values: np.ndarray  # per stack count: additive amount, or log1p for amounts

    def fires(self, counts: np.ndarray) -> np.ndarray:
        """Per team, whether a copy of the owner sees enough partners.

        Every copy sees the same partners (the team minus itself), so either all
        copies of the owner fire or none do.
        """
        owned = counts[:, self.owner]
        matched = np.zeros(len(counts))
        for p, n in self.partners:
            avail = owned - 1 if p == self.owner else counts[:, p]
            matched += np.minimum(avail, n)
        return matched >= self.needed


@dataclass
class Compiled:
    """The dataset reduced to arrays for one metric, config, ranks and levels."""

    heroes: tuple[str, ...]
    stats: tuple[str, ...]
    multiplicative: np.ndarray  # bool per stat
    milestones: np.ndarray  # stack counts x heroes x stats, per copy
    synergies: list[_Synergy] = field(default_factory=list)
    #: Stack count of each table row. A fixed count compiles a single row.
    stack_counts: tuple[int, ...] = (0,)
    #: Per hero copy: holds a stack source / could hold the exp item for free.
    holds_stack: np.ndarray | None = None
    holds_exp_item: np.ndarray | None = None
    exp: bool = False
    #: Personal bonuses, one tower's worth: milestones like `milestones`, and per
    #: hero the personal synergies it owns. Unset unless built with `personal`.
    personal_milestones: np.ndarray | None = None
    personal_synergies: dict[int, list[_Synergy]] = field(default_factory=dict)
    #: Score this hero's tower only, instead of the best one.
    tower: int | None = None

    @classmethod
    def build(cls, metric: str, config: PlayerConfig, data: Dataset,
              ranks: dict[str, int], levels: dict[str, int],
              size: int = 10, personal: bool = False) -> Compiled:
        if metric not in METRIC_STATS:
            raise KeyError(f"unknown metric {metric!r}; pick one of {sorted(METRIC_STATS)}")
        mods = config.modifiers
        heroes = tuple(data.heroes)
        index = {h: i for i, h in enumerate(heroes)}
        stats = METRIC_STATS[metric]
        stat_index = {s: i for i, s in enumerate(stats)}
        multiplicative = np.array([data.stats[s].combine == "multiplicative" for s in stats])
        rank = lambda h: ranks.get(h, MAX_RANK)
        level = lambda h: levels.get(h, MAX_LEVEL)

        # Stack factors are not linear once log-encoded, so one table per count.
        exp = metric in ("exp", "boss_exp")
        per_team = exp and mods.stack_min_rank is not None
        stack_counts = tuple(range(size + 1)) if per_team else (mods.stacks,)
        table = [replace(mods, stacks=n) for n in stack_counts]

        def encode(stat: str, values: np.ndarray) -> np.ndarray:
            return np.log1p(values / 100) if multiplicative[stat_index[stat]] else values

        personal = personal and metric in PERSONAL_METRICS
        milestones = np.zeros((len(table), len(heroes), len(stats)))
        own_milestones = np.zeros_like(milestones)
        synergies: list[_Synergy] = []
        own_synergies: dict[int, list[_Synergy]] = {}
        for hero in heroes:
            h = index[hero]
            discount = mods.partner_discount(hero)
            for bonus in data.by_hero[hero]:
                own = bonus.scope != "global"
                if (own and not personal) or bonus.stat not in stat_index:
                    continue
                s = stat_index[bonus.stat]
                if bonus.source == "milestone":
                    if bonus.level_required <= level(hero):
                        values = np.array([bonus.value * m.milestone_factor(hero)
                                           for m in table])
                        target = own_milestones if own else milestones
                        target[:, h, s] += encode(bonus.stat, values)
                    continue

                if bonus.rank_required > rank(hero):
                    continue
                needed = len(bonus.requires)
                if discount and needed >= MIN_PARTNERS_FOR_DISCOUNT:
                    needed -= min(discount, needed - 1)
                # A partner below the synergy's rank never counts, so drop it here.
                partners = tuple(
                    (index[p], n) for p, n in Counter(bonus.requires).items()
                    if rank(p) >= bonus.rank_required
                )
                if sum(n for _, n in partners) < needed:
                    continue  # can never fire with these ranks
                values = np.array([bonus.value * m.synergy_factor(hero, bonus.tier)
                                   for m in table])
                syn = _Synergy(owner=h, partners=partners, needed=needed, stat=s,
                               values=encode(bonus.stat, values))
                (own_synergies.setdefault(h, []) if own else synergies).append(syn)

        compiled = cls(heroes=heroes, stats=stats, multiplicative=multiplicative,
                       milestones=milestones, synergies=synergies, stack_counts=stack_counts,
                       exp=exp)
        if personal:
            compiled.personal_milestones = own_milestones
            compiled.personal_synergies = own_synergies
        if per_team:
            r = np.array([rank(h) for h in heroes])
            compiled.holds_stack = r >= mods.stack_min_rank
            if mods.exp_item_min_rank is not None:
                compiled.holds_exp_item = ((r >= mods.exp_item_min_rank)
                                           & (r < mods.stack_min_rank))
        return compiled

    def stack_rows(self, counts: np.ndarray) -> np.ndarray:
        """Per team, the table row of its stack count (`Modifiers.team_stacks`)."""
        if self.holds_stack is None:
            return np.zeros(len(counts), dtype=np.int64)
        held = counts[:, self.holds_stack].sum(axis=1, dtype=np.int64)
        if self.exp and self.holds_exp_item is not None:
            spare = counts[:, self.holds_exp_item].sum(axis=1) > 0
            held = np.where(spare, held, np.maximum(held - 1, 0))
        return held

    def totals(self, counts: np.ndarray) -> np.ndarray:
        """Per-team stat totals (rows x stats): sums, or log-products for amounts."""
        rows = self.stack_rows(counts)
        counts = counts.astype(np.float64, copy=False)
        out = np.empty((len(counts), len(self.stats)))
        for row in np.unique(rows):
            pick = rows == row
            out[pick] = counts[pick] @ self.milestones[row]
        for syn in self.synergies:
            out[:, syn.stat] += np.where(syn.fires(counts),
                                         counts[:, syn.owner] * syn.values[rows], 0.0)
        return out

    def towers(self, counts: np.ndarray, totals: np.ndarray):
        """Yield (team mask, totals) per hero tower: global + that hero's personal bonuses.

        Only heroes with personal bonuses in the compiled stats are yielded; any other
        tower scores exactly the global totals.
        """
        if self.personal_milestones is None:
            return
        rows = self.stack_rows(counts)
        for h in range(len(self.heroes)) if self.tower is None else (self.tower,):
            syns = self.personal_synergies.get(h, [])
            if not syns and not self.personal_milestones[:, h].any():
                continue
            mask = counts[:, h] > 0
            if not mask.any():
                continue
            sub, sub_rows = counts[mask].astype(np.float64), rows[mask]
            tower = totals[mask] + self.personal_milestones[sub_rows, h]
            for syn in syns:
                tower[:, syn.stat] += np.where(syn.fires(sub), syn.values[sub_rows], 0.0)
            yield mask, tower


# ---------------------------------------------------------------------- metrics


def _layer(chance: np.ndarray, amount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vector `calc.resolve_layer`: clamp at 100%, excess becomes amount."""
    overflow = np.maximum(chance - 100.0, 0.0)
    probability = np.clip(chance, 0.0, 100.0) / 100.0
    return probability, amount * (1 + OVERFLOW_AMOUNT_PER_PERCENT * overflow)


def _chain(ps, sa, pu, ua) -> np.ndarray:
    """Vector `calc.chain_value`."""
    return ((1 - ps) + ps * (1 - pu) * SUPER_FACTOR * sa
            + ps * pu * SUPER_FACTOR * ULTRA_FACTOR * sa * ua)


def team_values(metric: str, compiled: Compiled, counts: np.ndarray,
                config: PlayerConfig) -> np.ndarray:
    """Per team, the metric value; the best tower's when personal bonuses are compiled."""
    totals = compiled.totals(counts)
    values = metric_values(metric, compiled, totals, config)
    # Personal bonuses only add, so a tower never scores below the global totals.
    for mask, tower in compiled.towers(counts, totals):
        values[mask] = np.maximum(values[mask], metric_values(metric, compiled, tower, config))
    return values


def metric_values(metric: str, compiled: Compiled, totals: np.ndarray,
                  config: PlayerConfig) -> np.ndarray:
    """Vector `evaluate(...)[metric].value` from compiled totals."""
    idx = {s: i for i, s in enumerate(compiled.stats)}

    def add(stat: str) -> np.ndarray:
        return totals[:, idx[stat]]

    def mult(stat: str) -> np.ndarray:
        return np.exp(totals[:, idx[stat]])

    def chain(cfg, prefix: str, sup: str, ultra: str) -> np.ndarray:
        ps, sa = _layer(cfg.super_chance + add(f"{prefix}Super{sup}"),
                        cfg.super_amount * mult(f"{prefix}Super{ultra}"))
        pu, ua = _layer(cfg.ultra_chance + add(f"{prefix}Ultra{sup}"),
                        cfg.ultra_amount * mult(f"{prefix}Ultra{ultra}"))
        return _chain(ps, sa, pu, ua)

    if metric in ("exp", "boss_exp"):
        cfg = config.exp
        value = ((cfg.base_rank_exp + add("killExp")) * cfg.base_multiplier
                 * chain(cfg, "exp", "Chance", "Amount"))
        if metric == "boss_exp":
            value = value * cfg.base_boss_multiplier * mult("bossExp")
        return value
    if metric in ("gold", "boss_gold"):
        cfg = config.gold
        value = cfg.base_multiplier * mult("killGold") * chain(cfg, "gold", "Chance", "Amount")
        if metric == "boss_gold":
            value = value * cfg.base_boss_multiplier * mult("bossGold")
        return value
    if metric in ("energy", "mage_energy"):
        cfg = config.energy
        value = ((cfg.base_energy_income + add("energyIncome")) * cfg.base_multiplier
                 * chain(cfg, "energy", "Chance", "Amount"))
        if metric == "mage_energy":
            value = value * cfg.power_mage_base * mult("powerMageEnergy")
        return value

    cfg = config.damage
    pc, cd = _layer(cfg.crit_chance + add("critChance"), cfg.crit_damage * mult("critDmg"))
    ps, sa = _layer(cfg.super_chance + add("superCritChance"),
                    cfg.super_amount * mult("superCritDmg"))
    pu, ua = _layer(cfg.ultra_chance + add("ultraCritChance"),
                    cfg.ultra_amount * mult("ultraCritDmg"))
    return (cfg.base_multiplier * mult("damage")
            * ((1 - pc) + pc * cd * _chain(ps, sa, pu, ua)))


# ------------------------------------------------------------------ enumeration


def count_teams(caps: list[int], k: int) -> int:
    """How many count vectors with 0 <= c_i <= caps[i] sum to exactly k."""
    ways = [1] + [0] * k
    for cap in caps:
        ways = [sum(ways[t - j] for j in range(min(cap, t) + 1)) for t in range(k + 1)]
    return ways[k]


def _bounded_vectors(caps: list[int], k: int) -> np.ndarray:
    """All count vectors over `caps` with sum <= k, as an int8 matrix."""
    rows = np.zeros((1, 0), dtype=np.int8)
    sums = np.zeros(1, dtype=np.int64)
    for cap in caps:
        parts, part_sums = [], []
        for c in range(cap + 1):
            keep = sums + c <= k
            block = np.empty((int(keep.sum()), rows.shape[1] + 1), dtype=np.int8)
            block[:, :-1] = rows[keep]
            block[:, -1] = c
            parts.append(block)
            part_sums.append(sums[keep] + c)
        rows, sums = np.concatenate(parts), np.concatenate(part_sums)
    return rows


def _enumerate(caps: list[int], k: int):
    """Yield int8 batches of every count vector summing to k, in column order of caps.

    The heroes are split into a prefix and a long suffix, each pre-built once; each
    batch is a slab of prefixes with sum s crossed with the suffix rows summing to k-s.
    """
    split = 0  # longest suffix whose table (all sums <= k) stays under SUFFIX_ROWS
    while split < len(caps) and \
            sum(count_teams(caps[split:], r) for r in range(k + 1)) > SUFFIX_ROWS:
        split += 1
    prefix_caps, suffix_caps = caps[:split], caps[split:]

    suffix = _bounded_vectors(suffix_caps, k)
    suffix_sum = suffix.sum(axis=1, dtype=np.int64)
    by_rest = {r: suffix[suffix_sum == r] for r in range(k + 1)}

    # Built the same pruned way as the suffix: a full product over the prefix would
    # be 4**split rows, almost all over budget.
    prefix = _bounded_vectors(prefix_caps, k)
    prefix_sum = prefix.sum(axis=1, dtype=np.int64)

    for s in range(k + 1):
        tail, head = by_rest[k - s], prefix[prefix_sum == s]
        if not len(tail) or not len(head):
            continue
        # A tail longer than one batch is sliced too, so no batch exceeds BATCH_ROWS.
        for j in range(0, len(tail), BATCH_ROWS):
            piece = tail[j:j + BATCH_ROWS]
            step = max(1, BATCH_ROWS // len(piece))
            for i in range(0, len(head), step):
                chunk = head[i:i + step]
                batch = np.empty((len(chunk) * len(piece), len(caps)), dtype=np.int8)
                batch[:, :split] = np.repeat(chunk, len(piece), axis=0)
                batch[:, split:] = np.tile(piece, (len(chunk), 1))
                yield batch


# ----------------------------------------------------------------------- search


@dataclass(frozen=True)
class Result:
    team: Team
    value: float


def search(config: PlayerConfig | None = None, metric: str = "boss_exp",
           required: dict[str, int] | None = None, banned: set[str] | None = None,
           ranks: dict[str, int] | None = None, levels: dict[str, int] | None = None,
           top: int = 20, size: int = TEAM_SIZE, max_copies: int = MAX_COPIES,
           data: Dataset | None = None,
           progress: Callable[[int, int], None] | None = None,
           personal: bool = False, tower: str | None = None) -> list[Result]:
    """Every legal team, scored on `metric`; returns the `top` best, best first.

    `required` maps hero -> minimum copies (more are allowed, up to `max_copies`).
    `banned` heroes never appear. Names or ids are accepted throughout.
    `progress(scored, total)` is called after each batch, e.g. to drive a progress bar.
    `personal` scores gold, boss gold and damage on the team's best tower, as
    `evaluate(personal=True)` does; other metrics are unaffected. `tower` instead
    scores that one hero's tower (it is then required): "what if X is the main DPS".
    """
    data = data or load()
    config = config or PlayerConfig()
    ids = lambda m: {data.hero(h).id: v for h, v in (m or {}).items()}
    required, ranks, levels = ids(required), ids(ranks), ids(levels)
    banned = {data.hero(h).id for h in (banned or ())}
    if tower is not None:
        tower, personal = data.hero(tower).id, True
        required.setdefault(tower, 1)

    compiled = Compiled.build(metric, config, data, ranks, levels, size=size,
                              personal=personal)
    if tower is not None:
        compiled.tower = compiled.heroes.index(tower)
    heroes = compiled.heroes
    floor = np.array([required.get(h, 0) for h in heroes], dtype=np.int8)
    if (floor > max_copies).any():
        raise ValueError(f"at most {max_copies} copies of a hero")
    if set(required) & banned:
        raise ValueError(f"heroes both required and banned: {sorted(set(required) & banned)}")
    k = size - int(floor.sum())
    if k < 0:
        raise ValueError(f"required heroes exceed the team size of {size}")

    free = [i for i, h in enumerate(heroes) if h not in banned and floor[i] < max_copies]
    caps = [max_copies - int(floor[i]) for i in free]
    total, scored = count_teams(caps, k), 0

    best_counts = np.empty((0, len(heroes)), dtype=np.int8)
    best_values = np.empty(0)
    for extra in _enumerate(caps, k):
        counts = np.repeat(floor[None, :], len(extra), axis=0)
        counts[:, free] += extra
        values = team_values(metric, compiled, counts, config)
        if len(values) > top:
            keep = np.argpartition(values, -top)[-top:]
            counts, values = counts[keep], values[keep]
        best_counts = np.concatenate([best_counts, counts])
        best_values = np.concatenate([best_values, values])
        if len(best_values) > top:
            keep = np.argpartition(best_values, -top)[-top:]
            best_counts, best_values = best_counts[keep], best_values[keep]
        scored += len(extra)
        if progress:
            progress(scored, total)

    order = np.argsort(-best_values)
    return [
        Result(
            team=Team(heroes=tuple(h for h, c in zip(heroes, row) for _ in range(c)),
                      ranks=ranks, levels=levels),
            value=float(value),
        )
        for row, value in zip(best_counts[order], best_values[order])
    ]
