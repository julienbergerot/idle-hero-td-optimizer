"""Team bonus aggregation and expected-value metrics.

Model (confirmed against the in-game FAQ and by the player):

* By default only **global** bonuses are counted. Personal bonuses apply to a single
  tower; with ``personal=True`` gold, boss gold and damage are instead scored on the
  team's best tower: global bonuses plus that one hero's own personal bonuses.
* A hero contributes its milestones (gated on hero **level**) and its synergies (gated on
  hero **rank** *and* on partner heroes being on the field).
* Synergy requirements are a **multiset**, and the owning instance never counts towards
  its own requirement.
* Duplicate heroes each contribute their own bonuses.

Stacking:
    role "chance" / "flat" -> additive
    role "amount"          -> multiplicative, prod(1 + v/100)

Chance over 100% is clamped and the excess converts to amount at **+5% per 1% over**.

A super hit is 3x the normal hit; an ultra hit is 3x the super hit. Super/ultra replace
the normal outcome rather than adding to it, so the expected multiplier for a chain is

    (1-ps)*1 + ps*(1-pu)*3*As + ps*pu*9*As*Au

Damage has an extra crit layer in front of that chain (4 layers total: normal -> crit ->
super crit -> ultra crit):

    (1-pc)*1 + pc*CD*[ (1-ps) + ps*(1-pu)*3*As + ps*pu*9*As*Au ]
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

from .config import Modifiers, PlayerConfig
from .data import MAX_LEVEL, MAX_RANK, Bonus, Dataset, load

SUPER_FACTOR = 3.0
ULTRA_FACTOR = 3.0
OVERFLOW_AMOUNT_PER_PERCENT = 0.05  # 1% chance over 100% -> +5% amount


# --------------------------------------------------------------------------- team


@dataclass(frozen=True)
class Team:
    """A composition. Duplicates are allowed and meaningful."""

    heroes: tuple[str, ...]
    ranks: dict[str, int] = field(default_factory=dict)
    levels: dict[str, int] = field(default_factory=dict)

    @classmethod
    def of(cls, *names: str, data: Dataset | None = None,
           ranks: dict[str, int] | None = None,
           levels: dict[str, int] | None = None) -> Team:
        data = data or load()
        flat: list[str] = []
        for n in names:
            flat.extend(n) if isinstance(n, (list, tuple)) else flat.append(n)
        ids = tuple(data.hero(n).id for n in flat)
        return cls(heroes=ids, ranks=dict(ranks or {}), levels=dict(levels or {}))

    @property
    def counts(self) -> Counter[str]:
        return Counter(self.heroes)

    def rank_of(self, hero: str) -> int:
        return self.ranks.get(hero, MAX_RANK)

    def level_of(self, hero: str) -> int:
        return self.levels.get(hero, MAX_LEVEL)


@dataclass(frozen=True)
class ActiveBonus:
    """A bonus that is live for this team, tagged with the instance that granted it."""

    bonus: Bonus
    hero: str
    instance: int  # 0-based index among copies of that hero


#: A partner discount only applies to synergies needing at least this many partners.
MIN_PARTNERS_FOR_DISCOUNT = 2


def partners_matched(required: tuple[str, ...], available: Counter[str]) -> int:
    """How many of the required partner slots the available heroes can fill."""
    need = Counter(required)
    return sum(min(available[hero], count) for hero, count in need.items())


def requirement_met(required: tuple[str, ...], available: Counter[str],
                    discount: int = 0) -> bool:
    """Whether `available` satisfies `required`, allowing `discount` missing partners.

    The discount lets a hero do without one of the listed partners, but only for
    synergies needing 2 or 3 of them - a single-partner synergy still needs its
    partner. Which partner is dropped does not matter: any `len-discount` of them
    will do.
    """
    needed = len(required)
    if discount and needed >= MIN_PARTNERS_FOR_DISCOUNT:
        needed -= min(discount, needed - 1)
    return partners_matched(required, available) >= needed


def active_bonuses(team: Team, data: Dataset | None = None,
                   modifiers: Modifiers | None = None,
                   include_personal: bool = False) -> list[ActiveBonus]:
    """Every bonus currently granted by the team, one entry per contributing instance."""
    data = data or load()
    modifiers = modifiers or Modifiers()
    counts = team.counts
    out: list[ActiveBonus] = []

    seen: Counter[str] = Counter()
    for hero_id in team.heroes:
        instance = seen[hero_id]
        seen[hero_id] += 1

        # Partners available to this instance: the team minus this one copy.
        available = counts.copy()
        available[hero_id] -= 1

        rank = team.rank_of(hero_id)
        level = team.level_of(hero_id)
        discount = modifiers.partner_discount(hero_id)

        for bonus in data.by_hero[hero_id]:
            if bonus.scope != "global" and not include_personal:
                continue
            if bonus.source == "milestone":
                if bonus.level_required > level:
                    continue
            else:
                if bonus.rank_required > rank:
                    continue
                # A partner only counts if it has itself reached the synergy's rank.
                # An under-ranked Viking cannot complete Veteran's tier IX, even
                # though it is standing on the field.
                eligible = Counter({
                    hero: count for hero, count in available.items()
                    if count > 0 and team.rank_of(hero) >= bonus.rank_required
                })
                if not requirement_met(bonus.requires, eligible, discount):
                    continue
            out.append(ActiveBonus(bonus=bonus, hero=hero_id, instance=instance))

    return out


# ---------------------------------------------------------------- stat aggregation


@dataclass
class StatTotals:
    """Aggregated team contribution per stat key."""

    additive: dict[str, float] = field(default_factory=dict)
    multiplier: dict[str, float] = field(default_factory=dict)
    contributions: dict[str, list[ActiveBonus]] = field(default_factory=dict)

    def sum_of(self, stat: str) -> float:
        return self.additive.get(stat, 0.0)

    def mult_of(self, stat: str) -> float:
        return self.multiplier.get(stat, 1.0)


def scaled_value(active: ActiveBonus, modifiers: Modifiers) -> float:
    """A bonus's value after synergy/milestone modifiers scale it."""
    bonus = active.bonus
    if bonus.source == "synergy":
        factor = modifiers.synergy_factor(bonus.hero, bonus.tier)
    else:
        factor = modifiers.milestone_factor(bonus.hero)
    return bonus.value * factor


def aggregate(actives: list[ActiveBonus], data: Dataset | None = None,
              modifiers: Modifiers | None = None) -> StatTotals:
    """Fold active bonuses into per-stat totals using each stat's combine rule."""
    data = data or load()
    modifiers = modifiers or Modifiers()
    totals = StatTotals()

    for active in actives:
        stat = active.bonus.stat
        meta = data.stats[stat]
        totals.contributions.setdefault(stat, []).append(active)
        value = scaled_value(active, modifiers)

        if meta.combine == "multiplicative":
            totals.multiplier[stat] = totals.mult_of(stat) * (1 + value / 100)
        else:
            totals.additive[stat] = totals.sum_of(stat) + value

    return totals


# ------------------------------------------------------------------------ metrics


@dataclass(frozen=True)
class Layer:
    """One resolved probability/amount pair, after clamping and overflow."""

    chance_pct: float  # raw total before clamping
    probability: float  # clamped to [0, 1]
    overflow_pct: float  # amount above 100%
    amount: float  # final amount multiplier, overflow folded in

    @property
    def clamped(self) -> bool:
        return self.overflow_pct > 0


def resolve_layer(chance_pct: float, amount: float) -> Layer:
    """Clamp a chance at 100% and convert the excess into amount at 5% per 1%."""
    overflow = max(0.0, chance_pct - 100.0)
    probability = min(max(chance_pct, 0.0), 100.0) / 100.0
    return Layer(
        chance_pct=chance_pct,
        probability=probability,
        overflow_pct=overflow,
        amount=amount * (1 + OVERFLOW_AMOUNT_PER_PERCENT * overflow),
    )


def chain_value(sup: Layer, ultra: Layer) -> float:
    """Expected multiplier of a super/ultra chain, relative to a normal hit of 1."""
    ps, pu = sup.probability, ultra.probability
    return (
        (1 - ps)
        + ps * (1 - pu) * SUPER_FACTOR * sup.amount
        + ps * pu * SUPER_FACTOR * ULTRA_FACTOR * sup.amount * ultra.amount
    )


@dataclass(frozen=True)
class Metric:
    """One headline number plus every component that produced it.

        value = (base_flat + flat_bonus) * base_multiplier * chain

    For damage and gold the flat terms are 0/1 and `value` is a pure multiplier.
    For exp and energy `base_flat` carries the per-kill base, so `value` is an
    absolute per-kill figure rather than a ratio.
    """

    name: str
    chain: float  # expected multiplier of the super/ultra chain
    base_multiplier: float = 1.0  # kill gold, damage, power mage, ...
    base_flat: float = 0.0  # base rank exp / energy income
    flat_bonus: float = 0.0  # flat added by the team
    flat_label: str = ""
    layers: dict[str, Layer] = field(default_factory=dict)
    #: With personal bonuses on: the hero whose own bonuses gave the best value.
    carrier: str = ""

    @property
    def flat_total(self) -> float:
        return self.base_flat + self.flat_bonus

    @property
    def value(self) -> float:
        scale = self.flat_total if self.flat_label else 1.0
        return scale * self.base_multiplier * self.chain

    @property
    def is_absolute(self) -> bool:
        """True when `value` is a per-kill quantity rather than a multiplier."""
        return bool(self.flat_label)


def _layer(totals: StatTotals, base_chance: float, base_amount: float,
           chance_stat: str, amount_stat: str) -> Layer:
    chance = base_chance + totals.sum_of(chance_stat)
    amount = base_amount * totals.mult_of(amount_stat)
    return resolve_layer(chance, amount)


@dataclass(frozen=True)
class TeamReport:
    team: Team
    totals: StatTotals  # non-exp metrics
    metrics: dict[str, Metric]
    actives: list[ActiveBonus]
    #: The team's own modifiers, stack count resolved, keyed "exp" and "other".
    modifiers: dict[str, Modifiers] = field(default_factory=dict)
    exp_totals: StatTotals | None = None

    def __getitem__(self, key: str) -> Metric:
        return self.metrics[key]


#: Metrics a single tower's personal bonuses can raise (see `evaluate`).
PERSONAL_METRICS = ("damage", "gold", "boss_gold")


def _damage(totals: StatTotals, config: PlayerConfig) -> Metric:
    """Damage: normal -> crit -> super crit -> ultra crit."""
    cfg = config.damage
    crit = resolve_layer(
        cfg.crit_chance + totals.sum_of("critChance"),
        cfg.crit_damage * totals.mult_of("critDmg"),
    )
    sup = _layer(totals, cfg.super_chance, cfg.super_amount,
                 "superCritChance", "superCritDmg")
    ultra = _layer(totals, cfg.ultra_chance, cfg.ultra_amount,
                   "ultraCritChance", "ultraCritDmg")
    pc = crit.probability
    return Metric(
        name="Damage",
        chain=(1 - pc) + pc * crit.amount * chain_value(sup, ultra),
        base_multiplier=cfg.base_multiplier * totals.mult_of("damage"),
        layers={"crit": crit, "super": sup, "ultra": ultra},
    )


def _gold(totals: StatTotals, config: PlayerConfig) -> Metric:
    cfg = config.gold
    sup = _layer(totals, cfg.super_chance, cfg.super_amount,
                 "goldSuperChance", "goldSuperAmount")
    ultra = _layer(totals, cfg.ultra_chance, cfg.ultra_amount,
                   "goldUltraChance", "goldUltraAmount")
    return Metric(
        name="Gold",
        chain=chain_value(sup, ultra),
        base_multiplier=cfg.base_multiplier * totals.mult_of("killGold"),
        layers={"super": sup, "ultra": ultra},
    )


def _boss_gold(totals: StatTotals, config: PlayerConfig) -> Metric:
    gold = _gold(totals, config)
    return replace(
        gold,
        name="Boss Gold",
        base_multiplier=(gold.base_multiplier
                         * config.gold.base_boss_multiplier * totals.mult_of("bossGold")),
    )


_PERSONAL_BUILDERS = {"damage": _damage, "gold": _gold, "boss_gold": _boss_gold}


def evaluate(team: Team, config: PlayerConfig | None = None,
             data: Dataset | None = None, personal: bool = False,
             tower: str | None = None) -> TeamReport:
    """Compute every headline metric for a team.

    With `personal`, damage, gold and boss gold are each the best over the team's
    heroes of (global bonuses + that hero's personal bonuses): the strongest tower is
    the one doing the killing. Copies of a hero are identical, so one copy is used.
    `tower` scores that hero's tower instead of the best one (it must be on the team).
    """
    data = data or load()
    config = config or PlayerConfig()
    actives = active_bonuses(team, data, config.modifiers)

    # Repeated sources sit on individual heroes, so the count depends on the team,
    # and exp teams give one slot to their own item.
    ranks = [team.rank_of(h) for h in team.heroes]
    mods = {
        family: replace(config.modifiers,
                        stacks=config.modifiers.team_stacks(ranks, exp=family == "exp"))
        for family in ("exp", "other")
    }
    totals = aggregate(actives, data, mods["other"])
    exp_totals = (totals if mods["exp"].stacks == mods["other"].stacks
                  else aggregate(actives, data, mods["exp"]))

    metrics: dict[str, Metric] = {key: build(totals, config)
                                  for key, build in _PERSONAL_BUILDERS.items()}

    if tower is not None:
        tower = data.hero(tower).id
        if tower not in team.heroes:
            raise ValueError(f"tower {tower!r} is not on the team")
    if personal or tower is not None:
        everything = active_bonuses(team, data, config.modifiers, include_personal=True)
        for hero in dict.fromkeys(team.heroes) if tower is None else (tower,):
            own = [a for a in everything if a.bonus.scope != "global"
                   and a.hero == hero and a.instance == 0]
            totals_of = aggregate(actives + own, data, mods["other"])
            for key, build in _PERSONAL_BUILDERS.items():
                metric = build(totals_of, config)
                # A forced tower always reports; otherwise only a strict improvement.
                if tower is not None or metric.value > metrics[key].value:
                    metrics[key] = replace(metric, carrier=hero)

    # --- exp -----------------------------------------------------------------
    cfg = config.exp
    totals, other_totals = exp_totals, totals
    sup = _layer(totals, cfg.super_chance, cfg.super_amount,
                 "expSuperChance", "expSuperAmount")
    ultra = _layer(totals, cfg.ultra_chance, cfg.ultra_amount,
                   "expUltraChance", "expUltraAmount")
    metrics["exp"] = Metric(
        name="Exp",
        chain=chain_value(sup, ultra),
        base_multiplier=cfg.base_multiplier,
        base_flat=cfg.base_rank_exp,
        flat_bonus=totals.sum_of("killExp"),
        flat_label="Rank Exp",
        layers={"super": sup, "ultra": ultra},
    )

    # --- boss exp ------------------------------------------------------------
    # Boss kills award far more than trash, so the boss figure is the one worth
    # comparing builds on. It multiplies the whole per-kill exp value.
    metrics["boss_exp"] = replace(
        metrics["exp"],
        name="Boss Exp",
        base_multiplier=(metrics["exp"].base_multiplier
                         * config.exp.base_boss_multiplier * totals.mult_of("bossExp")),
    )

    # --- energy --------------------------------------------------------------
    cfg = config.energy
    totals = other_totals
    sup = _layer(totals, cfg.super_chance, cfg.super_amount,
                 "energySuperChance", "energySuperAmount")
    ultra = _layer(totals, cfg.ultra_chance, cfg.ultra_amount,
                   "energyUltraChance", "energyUltraAmount")
    energy_chain = chain_value(sup, ultra)
    energy_flat = totals.sum_of("energyIncome")
    metrics["energy"] = Metric(
        name="Energy",
        chain=energy_chain,
        base_multiplier=cfg.base_multiplier,
        base_flat=cfg.base_energy_income,
        flat_bonus=energy_flat,
        flat_label="Energy Income",
        layers={"super": sup, "ultra": ultra},
    )

    # --- power mage energy ---------------------------------------------------
    # Power mage energy scales off energy income, so it rides the same chain.
    metrics["mage_energy"] = Metric(
        name="Mage Energy",
        chain=energy_chain,
        base_multiplier=(cfg.base_multiplier * cfg.power_mage_base
                         * totals.mult_of("powerMageEnergy")),
        base_flat=cfg.base_energy_income,
        flat_bonus=energy_flat,
        flat_label="Energy Income",
        layers={"super": sup, "ultra": ultra},
    )

    return TeamReport(team=team, totals=totals, metrics=metrics, actives=actives,
                      modifiers=mods, exp_totals=exp_totals)
