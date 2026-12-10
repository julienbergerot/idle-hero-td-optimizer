"""Tests for player config, bonus modifiers and the flat-base metrics."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from ihtd import EnergyConfig, ExpConfig, HeroModifier, Modifiers, PlayerConfig, Team, evaluate
from ihtd.calc import ActiveBonus, active_bonuses, aggregate, scaled_value
from ihtd.config import DamageConfig, GoldConfig, compound


@pytest.fixture(scope="module")
def data():
    from ihtd import load

    return load()


def find(data, hero, level):
    return next(s for s in data.synergies if s.hero == hero and s.level == level)


# ------------------------------------------------------------------- modifiers


def test_synergy_all_pct_scales_values(data):
    bonus = find(data, "sovereign", 15)  # +3000% Ultra Gold Amount
    active = ActiveBonus(bonus=bonus, hero="sovereign", instance=0)

    assert scaled_value(active, Modifiers()) == pytest.approx(3000.0)
    assert scaled_value(active, Modifiers(synergy_pct=[50.0])) == pytest.approx(4500.0)


def test_independent_sources_compound(data):
    """5% + 5% + 5% is 1.05^3, not 1.15."""
    assert compound([5.0, 5.0, 5.0]) == pytest.approx(1.157625)
    assert compound([]) == pytest.approx(1.0)


def test_tier_and_global_and_per_hero_modifiers_multiply(data):
    bonus = find(data, "sovereign", 15)  # tier VIII
    active = ActiveBonus(bonus=bonus, hero="sovereign", instance=0)
    mods = Modifiers(
        synergy_pct=[50.0],
        synergy_tier_pct={"VIII": 20.0},
        per_hero={"sovereign": HeroModifier(synergy_pct=30.0)},
    )
    # 1.5 * 1.2 * 1.3 = 2.34, not 1 + (50+20+30)/100 = 2.0
    assert scaled_value(active, mods) == pytest.approx(3000.0 * 2.34)


def test_tier_modifier_only_hits_that_tier(data):
    tier_viii = ActiveBonus(bonus=find(data, "sovereign", 15), hero="sovereign", instance=0)
    tier_i = ActiveBonus(bonus=find(data, "sovereign", 1), hero="sovereign", instance=0)
    mods = Modifiers(synergy_tier_pct={"VIII": 100.0})

    assert scaled_value(tier_viii, mods) == pytest.approx(tier_viii.bonus.value * 2)
    assert scaled_value(tier_i, mods) == pytest.approx(tier_i.bonus.value)


def test_milestone_modifier_does_not_touch_synergies(data):
    synergy = ActiveBonus(bonus=find(data, "sovereign", 15), hero="sovereign", instance=0)
    milestone = ActiveBonus(
        bonus=next(m for m in data.milestones if m.hero == "sovereign"),
        hero="sovereign",
        instance=0,
    )
    mods = Modifiers(milestone_pct=[100.0])

    assert scaled_value(synergy, mods) == pytest.approx(synergy.bonus.value)
    assert scaled_value(milestone, mods) == pytest.approx(milestone.bonus.value * 2)


def test_per_hero_modifier_is_isolated(data):
    mods = Modifiers(per_hero={"crusader": HeroModifier(synergy_pct=100.0)})
    assert mods.synergy_factor("crusader", "I") == pytest.approx(2.0)
    assert mods.synergy_factor("sovereign", "I") == pytest.approx(1.0)


def test_modifiers_flow_through_aggregation(data):
    team = Team.of("sovereign", "crusader", "crusader", "crusader", data=data)
    actives = active_bonuses(team, data)

    plain = aggregate(actives, data)
    boosted = aggregate(actives, data, Modifiers(synergy_pct=[100.0]))

    # Chance stat: 3 x +7% -> 21%, doubled -> 42%.
    assert plain.sum_of("goldUltraChance") == pytest.approx(21.0)
    assert boosted.sum_of("goldUltraChance") == pytest.approx(42.0)
    # Amount stat: +3000% -> x31, doubled value +6000% -> x61.
    assert boosted.mult_of("goldUltraAmount") > plain.mult_of("goldUltraAmount")


# ------------------------------------------------------------------ flat bases


def test_exp_base_is_added_then_multiplied(data):
    team = Team.of("militia", "apprentice", data=data)
    config = PlayerConfig(exp=ExpConfig(base_rank_exp=100.0))
    metric = evaluate(team, config=config, data=data)["exp"]

    assert metric.base_flat == pytest.approx(100.0)
    assert metric.flat_total == pytest.approx(100.0 + metric.flat_bonus)
    assert metric.value == pytest.approx(metric.flat_total * metric.chain)
    assert metric.is_absolute


def test_energy_base_is_added_then_multiplied(data):
    team = Team.of("militia", "apprentice", data=data)
    config = PlayerConfig(energy=EnergyConfig(base_energy_income=500.0))
    metric = evaluate(team, config=config, data=data)["energy"]

    assert metric.value == pytest.approx((500.0 + metric.flat_bonus) * metric.chain)


def test_damage_and_gold_stay_multipliers(data):
    team = Team.of("militia", "apprentice", data=data)
    report = evaluate(team, data=data)
    for key in ("damage", "gold"):
        metric = report[key]
        assert not metric.is_absolute
        assert metric.value == pytest.approx(metric.base_multiplier * metric.chain)


# --------------------------------------------------------------------- loading


def test_config_roundtrips_through_json(tmp_path):
    config = PlayerConfig(
        damage=DamageConfig(crit_chance=140.0, crit_damage=2.5),
        gold=GoldConfig(super_chance=120.0),
        exp=ExpConfig(base_rank_exp=42.0),
        energy=EnergyConfig(base_energy_income=1234.0, power_mage_base=1.5),
        modifiers=Modifiers(
            synergy_pct=[50.0, 10.0],
            synergy_tier_pct={"IX": 25.0},
            per_hero={"ballista": HeroModifier(synergy_pct=10.0, milestone_pct=5.0)},
        ),
    )
    path = tmp_path / "player.json"
    path.write_text(json.dumps(config.to_dict()), encoding="utf-8")

    loaded = PlayerConfig.load(path)
    assert loaded == config


def test_example_config_loads():
    config = PlayerConfig.load("config/player.example.json")
    assert config.modifiers.synergy_base_factor == pytest.approx(1.0)
    assert "ballista" in config.modifiers.per_hero


def test_unknown_top_level_keys_are_ignored():
    """The example file carries a _comment key; it must not break loading."""
    config = PlayerConfig.from_dict({"_comment": "hi", "exp": {"base_rank_exp": 7.0}})
    assert config.exp.base_rank_exp == pytest.approx(7.0)


def test_underscore_keys_are_treated_as_comments():
    """JSON has no comments; a leading underscore marks a note in any section."""
    config = PlayerConfig.from_dict({
        "_source": "screenshot",
        "exp": {"_display": "+28870%", "base_rank_exp": 5.0, "base_multiplier": 289.7},
        "modifiers": {"_todo": "later", "synergy_pct": [10.0],
                      "per_hero": {"militia": {"_note": "x", "synergy_pct": 5.0}}},
    })
    assert config.exp.base_rank_exp == pytest.approx(5.0)
    assert config.modifiers.synergy_base_factor == pytest.approx(1.1)
    assert config.modifiers.per_hero["militia"].synergy_pct == pytest.approx(5.0)


def test_real_player_config_matches_the_game_readout():
    """config/player.json reproduces the in-game 'Effective Kill Exp' of 10.80B."""
    config = PlayerConfig.load("config/player.json")
    effective_kill_exp = config.exp.base_rank_exp * config.exp.base_multiplier
    assert effective_kill_exp == pytest.approx(10.80e9, rel=1e-3)


def _real_mods(stacks):
    """The player's actual modifier sources: 5/5/5 and 50/25, each x1.10 per stack."""
    return Modifiers(synergy_pct=[5.0, 5.0, 5.0], synergy_stack_pct=10.0,
                     milestone_pct=[50.0, 25.0], milestone_stack_pct=10.0, stacks=stacks)


def test_stacks_apply_to_both_tracks_from_one_variable():
    mods = _real_mods(10)
    assert mods.synergy_base_factor == pytest.approx(1.05**3 * 1.10**10)
    assert mods.milestone_base_factor == pytest.approx(1.50 * 1.25 * 1.10**10)
    assert mods.synergy_factor("militia", "I") == pytest.approx(mods.synergy_base_factor)


@pytest.mark.parametrize(("stacks", "synergy_pct", "milestone_pct"), [
    (8, 148.1, 301.9),
    (9, 173.0, 342.1),
    (10, 200.3, 386.3),
])
def test_stack_count_sweep(stacks, synergy_pct, milestone_pct):
    """The player confirmed stacks=10 gives +200% synergies and +386% milestones."""
    mods = _real_mods(stacks)
    assert mods.synergy_total_pct == pytest.approx(synergy_pct, abs=0.1)
    assert mods.milestone_total_pct == pytest.approx(milestone_pct, abs=0.1)


def test_player_super_sources_combine_by_role():
    """Panel value plus the extra source: chances add, amounts multiply."""
    config = PlayerConfig.load("config/player.json")
    assert config.exp.super_chance == pytest.approx(60.0 + 100.0)
    assert config.exp.super_amount == pytest.approx(10.55 * 6.19, rel=1e-3)
    assert config.energy.super_chance == pytest.approx(30.0 + 100.0)
    assert config.energy.super_amount == pytest.approx(4.22 * 6.19, rel=1e-3)


def test_tier_bonus_multiplies_with_the_base_factor():
    """Tier V/VI at +115% and VII at +76% compound with the account-wide factor."""
    config = PlayerConfig.load("config/player.json")
    mods = config.modifiers
    base = mods.synergy_base_factor

    assert mods.synergy_factor("militia", "V") == pytest.approx(base * 2.15)
    assert mods.synergy_factor("militia", "VI") == pytest.approx(base * 2.15)
    assert mods.synergy_factor("militia", "VII") == pytest.approx(base * 1.76)
    for untouched in ("I", "IV", "VIII", "IX"):
        assert mods.synergy_factor("militia", untouched) == pytest.approx(base)


def test_underscore_hero_key_in_per_hero_is_a_comment():
    """A note sitting alongside the hero entries must not be parsed as a hero."""
    config = PlayerConfig.from_dict({
        "modifiers": {"per_hero": {"_note": "explanation", "ranger": {"milestone_pct": 30.0}}}
    })
    assert set(config.modifiers.per_hero) == {"ranger"}
    assert config.modifiers.per_hero["ranger"].milestone_pct == pytest.approx(30.0)


def test_ranger_personal_milestone_scaling():
    """Ranger, Ballista, Veteran, Arbalest, Archer and Ninja carry +50%; others have none."""
    mods = PlayerConfig.load("config/player.json").modifiers
    for hero in ("ranger", "ballista", "veteran", "arbalest", "archer", "ninja"):
        assert mods.milestone_factor(hero) == pytest.approx(mods.milestone_base_factor * 1.50)
    assert mods.milestone_factor("druid") == pytest.approx(mods.milestone_base_factor)


def test_personal_synergy_upgrades():
    per_hero = PlayerConfig.load("config/player.json").modifiers.per_hero
    expected = {"ranger": 25, "ballista": 25, "veteran": 25, "arbalest": 25,
                "archer": 20, "ninja": 15}
    for hero, pct in expected.items():
        assert per_hero[hero].synergy_pct == pytest.approx(pct)


def test_account_boss_bonuses():
    """Panel shows +400% for both; gold has another +250% source on top."""
    config = PlayerConfig.load("config/player.json")
    assert config.exp.base_boss_multiplier == pytest.approx(5.0)
    assert config.gold.base_boss_multiplier == pytest.approx(5.0 * 3.5)


def test_measured_modifier_factors():
    """final.png showed synergies x2.50 and milestones x4.00 for a team holding 8 stacks.

    The no-hero bases (+16%, +88%) are read from a display that truncates, so the
    rebuilt factors only agree to within 1%. Ballista IX, 3 copies x 10%, isolates
    the synergy factor: the game showed 75 Ultra Exp Chance.
    """
    mods = PlayerConfig.load("config/player.json").modifiers
    at_8 = replace(mods, stacks=mods.team_stacks([5000] * 9 + [1], exp=True))
    assert at_8.stacks == 8
    assert at_8.synergy_base_factor == pytest.approx(2.50, rel=0.01)
    assert at_8.milestone_base_factor == pytest.approx(4.00, rel=0.01)
    assert 3 * 10 * at_8.synergy_base_factor == pytest.approx(75.0, rel=0.01)


def test_partner_discounts():
    mods = PlayerConfig.load("config/player.json").modifiers
    for hero in ("viking", "ballista", "ranger", "wizard", "veteran", "arbalest", "militia",
                 "rogue", "paladin", "hunter", "sovereign", "peacekeeper"):
        assert mods.partner_discount(hero) == 1
    assert mods.partner_discount("archer") == 0


# ------------------------------------------------------------- per-team stacks


def _ranked_mods():
    return Modifiers(synergy_pct=[16.0], milestone_pct=[88.0], synergy_stack_pct=10.0,
                     milestone_stack_pct=10.0, stacks=10, stack_min_rank=4500,
                     exp_item_min_rank=1000)


@pytest.mark.parametrize(("ranks", "exp"), [
    ([5000] * 10, 9),              # exp item takes one 5000 slot
    ([5000] * 9 + [1], 8),         # rank-1 hero holds nothing, item still needs a slot
    ([5000] * 9 + [500], 8),       # likewise below the exp item's 1000
    ([5000] * 7 + [1500] * 3, 7),  # a 1500 hero holds the exp item for free
    ([5000] * 9 + [1200], 9),
    ([600] * 10, 0),
])
def test_team_stacks(ranks, exp):
    mods = _ranked_mods()
    assert mods.team_stacks(ranks, exp=True) == exp
    assert mods.team_stacks(ranks, exp=False) == 10, "non-exp metrics are fixed"


def test_fixed_stacks_ignore_ranks():
    assert Modifiers(stacks=4).team_stacks([1] * 10, exp=True) == 4
