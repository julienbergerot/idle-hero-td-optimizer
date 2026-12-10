"""Tests for the vectorised search: it must agree with `evaluate` and miss no team."""

from __future__ import annotations

import itertools
import random
from collections import Counter

import numpy as np
import pytest

from ihtd import HeroModifier, Modifiers, PlayerConfig, Team, evaluate, load
from ihtd.calc import PERSONAL_METRICS
from ihtd.config import ExpConfig, GoldConfig
from ihtd.search import (
    METRIC_STATS,
    Compiled,
    _enumerate,
    count_teams,
    metric_values,
    search,
    team_values,
)


@pytest.fixture(scope="module")
def data():
    return load()


@pytest.fixture(scope="module")
def config():
    """Non-trivial everywhere the fast path could diverge: scaling, tiers, discounts,
    chances near and over 100%."""
    return PlayerConfig(
        exp=ExpConfig(base_rank_exp=1000.0, base_multiplier=3.0, base_boss_multiplier=5.0,
                      super_chance=90.0, super_amount=4.0, ultra_chance=40.0, ultra_amount=3.0),
        gold=GoldConfig(super_chance=45.0, super_amount=19.0, ultra_chance=48.0,
                        ultra_amount=9.0, base_boss_multiplier=5.0),
        modifiers=Modifiers(
            synergy_pct=[16.0], milestone_pct=[88.0],
            synergy_stack_pct=10.0, milestone_stack_pct=10.0,
            stack_min_rank=4500, exp_item_min_rank=1000,
            synergy_tier_pct={"VII": 76.0, "V": 115.0},
            per_hero={"ranger": HeroModifier(milestone_pct=30.0),
                      "viking": HeroModifier(partner_discount=1),
                      "ballista": HeroModifier(partner_discount=1)},
        ),
    )


def random_teams(data, n: int, seed: int) -> list[Counter[str]]:
    rng = random.Random(seed)
    heroes = list(data.heroes)
    teams = []
    for _ in range(n):
        team: Counter[str] = Counter()
        while sum(team.values()) < 10:
            hero = rng.choice(heroes)
            if team[hero] < 3:
                team[hero] += 1
        teams.append(team)
    return teams


@pytest.mark.parametrize("metric", sorted(METRIC_STATS))
def test_fast_path_matches_evaluate(data, config, metric):
    # Mixed ranks so stack counts differ team to team, exp and non-exp alike.
    ranks = {"viking": 600, "veteran": 120, "druid": 900, "ranger": 1500, "wizard": 4500}
    levels = {"ranger": 3000, "archer": 100}
    compiled = Compiled.build(metric, config, data, ranks, levels)
    index = {h: i for i, h in enumerate(compiled.heroes)}

    teams = random_teams(data, 200, seed=hash(metric) % 1000)
    counts = np.zeros((len(teams), len(index)), dtype=np.int8)
    for row, team in enumerate(teams):
        for hero, n in team.items():
            counts[row, index[hero]] = n
    fast = metric_values(metric, compiled, compiled.totals(counts), config)

    for row, team in enumerate(teams):
        slow = evaluate(Team(tuple(team.elements()), ranks, levels), config, data)
        assert fast[row] == pytest.approx(slow[metric].value, rel=1e-12)


def test_enumeration_is_complete_and_unique():
    caps, k = [3, 2, 3, 1, 3, 0, 2, 3], 6
    rows = np.concatenate(list(_enumerate(caps, k)))
    assert len(rows) == count_teams(caps, k)
    assert len({tuple(r) for r in rows}) == len(rows)
    assert (rows.sum(axis=1) == k).all()
    assert (rows <= np.array(caps)).all()


def test_search_matches_brute_force(data, config):
    """On a small pool, the best team equals an `evaluate` loop over every team."""
    pool = ["ballista", "ranger", "archer", "veteran", "militia", "templar", "viking"]
    banned = set(data.heroes) - set(pool)
    required = {"viking": 1, "veteran": 1}
    ranks = {"viking": 600}

    best, best_value = None, -1.0
    for combo in itertools.combinations_with_replacement(pool, 8):
        heroes = ("viking", "veteran") + combo
        if max(Counter(heroes).values()) > 3:
            continue
        value = evaluate(Team(heroes, ranks), config, data)["boss_exp"].value
        if value > best_value:
            best, best_value = Counter(heroes), value

    results = search(config, "boss_exp", required=required, banned=banned,
                     ranks=ranks, top=3, data=data)
    assert Counter(results[0].team.heroes) == best
    assert results[0].value == pytest.approx(best_value, rel=1e-12)
    assert [r.value for r in results] == sorted((r.value for r in results), reverse=True)


def test_search_respects_constraints(data, config):
    # A small pool keeps this fast; the full 42-hero space is millions of teams.
    pool = {"viking", "archer", "ballista", "veteran", "militia", "templar", "ranger"}
    banned = (set(data.heroes) - pool) | {"ranger"}
    results = search(config, "boss_exp", required={"Viking": 2, "archer": 1},
                     banned=banned, ranks={"viking": 600}, top=10, data=data)
    assert len(results) == 10
    for result in results:
        counts = Counter(result.team.heroes)
        assert sum(counts.values()) == 10
        assert max(counts.values()) <= 3
        assert counts["viking"] >= 2 and counts["archer"] >= 1
        assert not set(counts) & banned
        assert result.team.rank_of("viking") == 600


def test_progress_reports_every_team(data, config):
    pool = {"viking", "archer", "ballista", "veteran", "ranger"}
    calls = []
    search(config, banned=set(data.heroes) - pool, data=data,
           progress=lambda scored, total: calls.append((scored, total)))
    assert calls[-1][0] == calls[-1][1] == count_teams([3] * len(pool), 10)


def test_search_rejects_impossible_constraints(data, config):
    with pytest.raises(ValueError):
        search(config, required={"viking": 4}, data=data)
    with pytest.raises(ValueError):
        search(config, required={"viking": 1}, banned={"viking"}, data=data)
    with pytest.raises(ValueError):
        search(config, required=dict.fromkeys(["viking", "archer", "veteran", "ballista"], 3),
               data=data)


@pytest.mark.parametrize("metric", PERSONAL_METRICS)
def test_personal_fast_path_matches_evaluate(data, config, metric):
    """Best-tower scoring: global + one hero's personal bonuses, best hero wins."""
    ranks = {"rogue": 400, "paladin": 1200, "hunter": 4500}
    levels = {"rogue": 600, "sovereign": 2000}
    compiled = Compiled.build(metric, config, data, ranks, levels, personal=True)
    index = {h: i for i, h in enumerate(compiled.heroes)}

    teams = random_teams(data, 200, seed=7 + len(metric))
    counts = np.zeros((len(teams), len(index)), dtype=np.int8)
    for row, team in enumerate(teams):
        for hero, n in team.items():
            counts[row, index[hero]] = n
    fast = team_values(metric, compiled, counts, config)

    for row, team in enumerate(teams):
        slow = evaluate(Team(tuple(team.elements()), ranks, levels), config, data,
                        personal=True)
        assert fast[row] == pytest.approx(slow[metric].value, rel=1e-9)


def test_personal_never_lowers_and_only_touches_tower_metrics(data, config):
    team = Team.of(["paladin"] * 2 + ["rogue"] * 3
                   + ["crusader", "sovereign", "hunter", "scout", "elementalist"])
    plain, best = evaluate(team, config, data), evaluate(team, config, data, personal=True)
    for key in PERSONAL_METRICS:
        assert best[key].value >= plain[key].value
        assert best[key].carrier in team.heroes
    for key in ("exp", "boss_exp", "energy", "mage_energy"):
        assert best[key].value == plain[key].value


def test_forced_tower_matches_evaluate(data, config):
    """`tower` scores one hero's tower, even when another hero's would be better."""
    compiled = Compiled.build("damage", config, data, {}, {}, personal=True)
    index = {h: i for i, h in enumerate(compiled.heroes)}
    compiled.tower = index["assassin"]
    teams = [t for t in random_teams(data, 400, seed=11) if t["assassin"]][:40]
    teams.append(Counter({"assassin": 1, "druid": 3, "witch": 3, "sorcerer": 3}))
    counts = np.zeros((len(teams), len(index)), dtype=np.int8)
    for row, team in enumerate(teams):
        for hero, n in team.items():
            counts[row, index[hero]] = n
    fast = team_values("damage", compiled, counts, config)
    for row, team in enumerate(teams):
        slow = evaluate(Team(tuple(team.elements())), config, data, tower="assassin")
        assert slow["damage"].carrier == "assassin"
        assert fast[row] == pytest.approx(slow["damage"].value, rel=1e-9)
