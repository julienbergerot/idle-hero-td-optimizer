"""Loading and models for the normalized Idle Hero TD dataset."""

from __future__ import annotations

import functools
import json
import pathlib
from dataclasses import dataclass, field

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "data"

# Ranks/levels at which everything is unlocked. The player's heroes sit well past both.
MAX_RANK = 5000
MAX_LEVEL = 12000


@dataclass(frozen=True)
class Hero:
    id: str
    name: str
    rarity: str
    hero_class: str
    order: int


@dataclass(frozen=True)
class Bonus:
    """One bonus granted by a synergy or a milestone."""

    hero: str
    stat: str
    stat_name: str
    scope: str  # "global" | "personal"
    value: float
    unit: str  # "percent" | "flat" | "seconds"
    description: str
    source: str  # "synergy" | "milestone"
    # synergy only
    level: int | None = None
    tier: str | None = None
    rank_required: int = 0
    requires: tuple[str, ...] = ()
    # milestone only
    milestone: int | None = None
    level_required: int = 0


@dataclass(frozen=True)
class StatMeta:
    key: str
    name: str
    family: str  # exp | gold | damage | energy | mage_energy | crit | attack_speed | skill | misc
    role: str  # chance | amount | flat
    combine: str  # additive | multiplicative


@dataclass(frozen=True)
class Dataset:
    heroes: dict[str, Hero]
    synergies: tuple[Bonus, ...]
    milestones: tuple[Bonus, ...]
    stats: dict[str, StatMeta]
    by_hero: dict[str, tuple[Bonus, ...]] = field(default_factory=dict)

    def hero(self, name_or_id: str) -> Hero:
        """Resolve a hero by id or display name, case-insensitively."""
        key = name_or_id.strip().lower().replace(" ", "")
        if key in self.heroes:
            return self.heroes[key]
        for hero in self.heroes.values():
            if hero.name.lower().replace(" ", "") == key:
                return hero
        raise KeyError(f"unknown hero: {name_or_id!r}")


def _load(name: str):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load() -> Dataset:
    """Load the dataset. Cached - the JSON files are static at runtime."""
    heroes = {
        h["id"]: Hero(
            id=h["id"],
            name=h["name"],
            rarity=h["rarity"],
            hero_class=h["class"],
            order=h["order"],
        )
        for h in _load("heroes")
    }

    synergies = tuple(
        Bonus(
            hero=s["hero"],
            stat=s["stat"],
            stat_name=s["stat_name"],
            scope=s["scope"],
            value=s["value"],
            unit=s["unit"],
            description=s["description"],
            source="synergy",
            level=s["level"],
            tier=s["tier"],
            rank_required=s["rank_required"],
            requires=tuple(s["requires"]),
        )
        for s in _load("synergies")
    )

    milestones = tuple(
        Bonus(
            hero=m["hero"],
            stat=m["stat"],
            stat_name=m["stat_name"],
            scope=m["scope"],
            value=m["value"],
            unit=m["unit"],
            description=m["description"],
            source="milestone",
            milestone=m["milestone"],
            level_required=m["level_required"],
        )
        for m in _load("milestones")
    )

    stats = {
        key: StatMeta(key=key, name=v["name"], family=v["family"],
                      role=v["role"], combine=v["combine"])
        for key, v in _load("stats").items()
    }

    by_hero: dict[str, tuple[Bonus, ...]] = {}
    for hero_id in heroes:
        by_hero[hero_id] = tuple(
            b for b in synergies + milestones if b.hero == hero_id
        )

    return Dataset(heroes=heroes, synergies=synergies, milestones=milestones,
                   stats=stats, by_hero=by_hero)
