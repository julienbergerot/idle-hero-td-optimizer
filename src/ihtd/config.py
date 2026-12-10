"""Player-side configuration: base stats outside the hero data, plus modifiers.

Everything here is editable in one JSON file (see config/player.example.json) so the
numbers can be refreshed as the account progresses without touching code.

Two distinct kinds of input:

1. **Base chain values** - what a kill is worth before any hero bonus, and the
   super/ultra chances and amounts already on the account (research, runes, tech,
   gems, wave perks...). These matter because chances are additive and clamp at
   100%: once the base is high, extra chance from a comp is nearly dead weight.

2. **Modifiers** - multipliers that scale the hero bonuses themselves, e.g.
   "+50% to all synergies" or "+X% to tier VII synergies". These scale a bonus's
   listed value before it is aggregated.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, is_dataclass


@dataclass
class Chain:
    """A super/ultra chain. Chances in %, amounts as multipliers (1.0 = no bonus)."""

    super_chance: float = 0.0
    super_amount: float = 1.0
    ultra_chance: float = 0.0
    ultra_amount: float = 1.0


@dataclass
class DamageConfig(Chain):
    """Damage has a crit stage in front of the super/ultra chain."""

    crit_chance: float = 0.0
    crit_damage: float = 1.0
    base_multiplier: float = 1.0


@dataclass
class GoldConfig(Chain):
    base_multiplier: float = 1.0
    #: Account-side Boss Gold multiplier, i.e. 1 + pct/100.
    base_boss_multiplier: float = 1.0


@dataclass
class ExpConfig(Chain):
    """Exp applies a flat base first, then a percentage multiplier.

    In game: ``Effective Kill Exp = Exp Bonus (Base) * (1 + Exp Bonus (%) / 100)``.
    Hero bonuses add into the flat base (the ``Rank Exp`` stat), so the order matters.
    """

    #: "Exp Bonus (Base)" - rank exp per kill before hero bonuses are added.
    base_rank_exp: float = 1.0
    #: "Exp Bonus (%)" as a multiplier, i.e. 1 + pct/100.
    base_multiplier: float = 1.0
    #: Account-side Boss Exp multiplier, i.e. 1 + pct/100.
    base_boss_multiplier: float = 1.0


@dataclass
class EnergyConfig(Chain):
    #: "Energy Income" before hero bonuses are added.
    base_energy_income: float = 1.0
    #: Any flat-to-multiplier energy bonus, i.e. 1 + pct/100.
    base_multiplier: float = 1.0
    #: Power mage energy multiplier already on the account.
    power_mage_base: float = 1.0


@dataclass
class HeroModifier:
    """Per-hero attributes affecting that hero's own contributions."""

    synergy_pct: float = 0.0
    milestone_pct: float = 0.0
    #: How many required partners this hero may do without. Only applies to
    #: synergies needing 2 or 3 partners; one-partner synergies are never reduced.
    partner_discount: int = 0


def compound(percentages: Iterable[float]) -> float:
    """Combine independent percentage sources multiplicatively.

    Each source is its own multiplier, so 5%, 5%, 5% is 1.05^3, not 1.15.
    """
    factor = 1.0
    for pct in percentages:
        factor *= 1 + pct / 100
    return factor


@dataclass
class Modifiers:
    """Scaling applied to hero bonus values before aggregation.

    Every source is an **independent multiplier**:

        synergy   factor = prod(1 + p/100 for fixed)
                           * (1 + stack/100)**stacks
                           * (1 + tier/100) * (1 + per_hero/100)

    So 5% + 5% + 5% plus ten 10% sources is 1.05^3 * 1.1^10 = x3.00, i.e. +200%
    (not the +115% that summing would give).

    `stacks` is the count of repeated same-size sources. It is shared by synergies
    and milestones, so an uncertain count can be swept from one place.
    """

    #: Fixed "+X% to all synergies" sources, each its own multiplier.
    synergy_pct: list[float] = field(default_factory=list)
    #: Size of one repeated synergy source, applied `stacks` times.
    synergy_stack_pct: float = 0.0
    #: "+X% to tier N synergies", keyed by roman tier, e.g. {"VII": 20}
    synergy_tier_pct: dict[str, float] = field(default_factory=dict)
    #: Fixed "+X% to all milestones" sources, each its own multiplier.
    milestone_pct: list[float] = field(default_factory=list)
    #: Size of one repeated milestone source, applied `stacks` times.
    milestone_stack_pct: float = 0.0
    #: How many of those repeated sources are owned. Same count for both tracks.
    #: With `stack_min_rank` set, this is the count for non-exp metrics only.
    stacks: int = 0
    #: Exp metrics only: each hero copy at or above this rank holds one repeated
    #: source, so the count comes from the team. Unset means `stacks` everywhere.
    #: (Gold, damage and energy teams are run at full rank, so they keep `stacks`.)
    stack_min_rank: int | None = None
    #: Exp only: a separate required item must sit on a hero at or above this rank.
    #: It takes a stack slot unless a hero ranked below `stack_min_rank` can hold it.
    exp_item_min_rank: int | None = None
    #: per-hero overrides, keyed by hero id
    per_hero: dict[str, HeroModifier] = field(default_factory=dict)

    def team_stacks(self, ranks: Iterable[int], exp: bool) -> int:
        """Repeated sources a team actually holds, given each copy's rank.

        Exp only; other metrics use the fixed `stacks`. With everyone at 5000 an exp
        team holds 9 (the exp item takes a slot). Three Veterans at rank 1500 hold
        the exp item for free but cannot hold a source, leaving 7.
        """
        if self.stack_min_rank is None or not exp:
            return self.stacks
        ranks = list(ranks)
        held = sum(r >= self.stack_min_rank for r in ranks)
        if self.exp_item_min_rank is None:
            return held
        spare = any(self.exp_item_min_rank <= r < self.stack_min_rank for r in ranks)
        return held if spare else max(held - 1, 0)

    @property
    def synergy_base_factor(self) -> float:
        """Account-wide synergy multiplier, before tier and per-hero scaling."""
        return compound(self.synergy_pct) * (1 + self.synergy_stack_pct / 100) ** self.stacks

    @property
    def milestone_base_factor(self) -> float:
        return compound(self.milestone_pct) * (1 + self.milestone_stack_pct / 100) ** self.stacks

    @property
    def synergy_total_pct(self) -> float:
        return 100 * (self.synergy_base_factor - 1)

    @property
    def milestone_total_pct(self) -> float:
        return 100 * (self.milestone_base_factor - 1)

    def synergy_factor(self, hero: str, tier: str | None) -> float:
        factor = self.synergy_base_factor
        if tier:
            factor *= 1 + self.synergy_tier_pct.get(tier, 0.0) / 100
        if hero in self.per_hero:
            factor *= 1 + self.per_hero[hero].synergy_pct / 100
        return factor

    def milestone_factor(self, hero: str) -> float:
        factor = self.milestone_base_factor
        if hero in self.per_hero:
            factor *= 1 + self.per_hero[hero].milestone_pct / 100
        return factor

    def partner_discount(self, hero: str) -> int:
        if hero in self.per_hero:
            return self.per_hero[hero].partner_discount
        return 0


@dataclass
class PlayerConfig:
    """Everything about the account that is not in the hero data."""

    damage: DamageConfig = field(default_factory=DamageConfig)
    gold: GoldConfig = field(default_factory=GoldConfig)
    exp: ExpConfig = field(default_factory=ExpConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    modifiers: Modifiers = field(default_factory=Modifiers)

    @staticmethod
    def _clean(raw: dict, key: str) -> dict:
        """Section `key` of `raw`, with `_`-prefixed keys dropped.

        JSON has no comments, so a leading underscore marks a note - it lets the
        config record what each number was read from without breaking loading.
        """
        section = raw.get(key) or {}
        return {k: v for k, v in section.items() if not k.startswith("_")}

    @classmethod
    def from_dict(cls, raw: dict) -> PlayerConfig:
        mods_raw = cls._clean(raw, "modifiers")
        per_hero_raw = mods_raw.pop("per_hero", {})
        per_hero = {
            hero: HeroModifier(**{k: v for k, v in values.items() if not k.startswith("_")})
            for hero, values in per_hero_raw.items()
            if not hero.startswith("_")  # a note alongside the hero entries
        }
        return cls(
            damage=DamageConfig(**cls._clean(raw, "damage")),
            gold=GoldConfig(**cls._clean(raw, "gold")),
            exp=ExpConfig(**cls._clean(raw, "exp")),
            energy=EnergyConfig(**cls._clean(raw, "energy")),
            modifiers=Modifiers(per_hero=per_hero, **mods_raw),
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> PlayerConfig:
        return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        def unpack(obj):
            if is_dataclass(obj):
                return {f.name: unpack(getattr(obj, f.name)) for f in fields(obj)}
            if isinstance(obj, dict):
                return {k: unpack(v) for k, v in obj.items()}
            return obj

        return unpack(self)
