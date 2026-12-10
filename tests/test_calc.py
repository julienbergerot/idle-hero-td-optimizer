"""Tests for team bonus aggregation and the expected-value metrics."""

from __future__ import annotations

import pytest

from ihtd import (
    DamageConfig,
    EnergyConfig,
    HeroModifier,
    Modifiers,
    PlayerConfig,
    Team,
    evaluate,
    load,
)
from ihtd.calc import (
    OVERFLOW_AMOUNT_PER_PERCENT,
    active_bonuses,
    aggregate,
    chain_value,
    resolve_layer,
)


@pytest.fixture(scope="module")
def data():
    return load()


def synergy(data, hero, level):
    return next(s for s in data.synergies if s.hero == hero and s.level == level)


# ----------------------------------------------------------------- requirements


def test_owner_never_satisfies_its_own_requirement(data):
    """Crusader VIII needs [sovereign, crusader, crusader]; the owner does not count."""
    req = synergy(data, "crusader", 15)
    assert req.requires == ("sovereign", "crusader", "crusader")

    two = Team.of("crusader", "crusader", "sovereign", data=data)
    fired = [a for a in active_bonuses(two, data) if a.bonus is req]
    assert fired == [], "2 crusaders must not trigger a 2-crusader requirement"

    three = Team.of("crusader", "crusader", "crusader", "sovereign", data=data)
    fired = [a for a in active_bonuses(three, data) if a.bonus is req]
    assert len(fired) == 3, "each of the 3 crusaders triggers it once"


def test_mutual_tier_ix_cluster(data):
    """{warlord, titan, warlock x2} triggers all three mutually-referencing synergies."""
    team = Team.of("warlord", "titan", "warlock", "warlock", data=data)
    fired = {
        (a.hero, a.bonus.level)
        for a in active_bonuses(team, data)
        if a.bonus.source == "synergy" and a.bonus.level == 16
    }
    assert ("warlord", 16) in fired
    assert ("titan", 16) in fired
    assert ("warlock", 16) in fired


def test_duplicate_heroes_each_contribute(data):
    one = aggregate(active_bonuses(Team.of("militia", "apprentice", data=data), data), data)
    two = aggregate(
        active_bonuses(Team.of("militia", "militia", "apprentice", data=data), data), data
    )
    # Militia I: +10% Damage (global), needs apprentice. Multiplicative stat.
    assert two.mult_of("damage") > one.mult_of("damage")


def test_missing_partner_means_no_synergy(data):
    alone = Team.of("militia", data=data)
    fired = [a for a in active_bonuses(alone, data) if a.bonus.source == "synergy"]
    assert fired == []


# ------------------------------------------------------------------- rank gating


def test_synergy_rank_gating(data):
    """Synergies gate on rank; milestones gate on level. They are separate tracks."""
    target = synergy(data, "crusader", 15)
    assert target.rank_required == 1000

    roster = ("crusader", "crusader", "crusader", "sovereign")

    def fired(rank):
        team = Team.of(*roster, data=data, ranks=dict.fromkeys(roster, rank))
        return [a for a in active_bonuses(team, data) if a.bonus is target]

    assert fired(999) == [], "below the rank requirement the synergy must not apply"
    assert len(fired(1000)) == 3, "at the rank requirement every copy applies it"


def test_milestone_level_gating(data):
    def n_milestones(level):
        team = Team.of("militia", data=data, levels={"militia": level})
        actives = active_bonuses(team, data, include_personal=True)
        return sum(1 for a in actives if a.bonus.source == "milestone")

    assert n_milestones(24) == 0
    assert n_milestones(25) == 1
    assert n_milestones(10000) == 17


def test_personal_bonuses_excluded_by_default(data):
    team = Team.of("militia", "apprentice", data=data)
    assert all(a.bonus.scope == "global" for a in active_bonuses(team, data))
    with_personal = active_bonuses(team, data, include_personal=True)
    assert any(a.bonus.scope == "personal" for a in with_personal)


# -------------------------------------------------------------------- stacking


def test_amounts_multiply_chances_add(data):
    team = Team.of("sovereign", "crusader", "crusader", "crusader", data=data)
    totals = aggregate(active_bonuses(team, data), data)

    # Sovereign VIII grants +3000% Ultra Gold Amount -> x31 multiplicatively.
    assert totals.mult_of("goldUltraAmount") >= 31.0
    # Crusader VIII grants +7% Ultra Gold Chance, three times -> additive 21%.
    assert totals.sum_of("goldUltraChance") == pytest.approx(21.0)


# --------------------------------------------------------------------- overflow


def test_chance_below_100_is_untouched():
    layer = resolve_layer(60.0, 2.0)
    assert layer.probability == pytest.approx(0.60)
    assert layer.amount == pytest.approx(2.0)
    assert not layer.clamped


def test_chance_over_100_overflows_into_amount():
    layer = resolve_layer(130.0, 2.0)
    assert layer.probability == pytest.approx(1.0)
    assert layer.overflow_pct == pytest.approx(30.0)
    # 30% over -> +150% amount -> x2.5
    assert layer.amount == pytest.approx(2.0 * (1 + OVERFLOW_AMOUNT_PER_PERCENT * 30))
    assert layer.clamped


# --------------------------------------------------------------- expected value


def test_chain_is_replacement_not_additive():
    """Super/ultra replace the normal outcome rather than stacking on top of it."""
    sup = resolve_layer(100.0, 1.0)  # always super, no ultra
    ultra = resolve_layer(0.0, 1.0)
    assert chain_value(sup, ultra) == pytest.approx(3.0)

    both = resolve_layer(100.0, 1.0)
    assert chain_value(both, both) == pytest.approx(9.0)  # ultra is 3x super


def test_chain_with_no_chance_is_neutral():
    none = resolve_layer(0.0, 1.0)
    assert chain_value(none, none) == pytest.approx(1.0)


def test_chain_matches_hand_computation():
    sup = resolve_layer(20.0, 2.0)
    ultra = resolve_layer(10.0, 4.0)
    ps, pu, a_s, a_u = 0.20, 0.10, 2.0, 4.0
    expected = (1 - ps) + ps * (1 - pu) * 3 * a_s + ps * pu * 9 * a_s * a_u
    assert chain_value(sup, ultra) == pytest.approx(expected)


def test_damage_has_four_layers(data):
    """Damage chains normal -> crit -> super crit -> ultra crit."""
    team = Team.of("militia", data=data)
    config = PlayerConfig(damage=DamageConfig(
        crit_chance=100.0, crit_damage=2.0, super_chance=100.0, ultra_chance=100.0))
    metric = evaluate(team, config=config, data=data)["damage"]
    crit, sup, ultra = metric.layers["crit"], metric.layers["super"], metric.layers["ultra"]
    assert (crit.probability, sup.probability, ultra.probability) == (1.0, 1.0, 1.0)
    # Every layer certain, so the chain collapses to the product of all four stages.
    expected = metric.base_multiplier * crit.amount * 3 * sup.amount * 3 * ultra.amount
    assert metric.value == pytest.approx(expected)
    # Militia's own global crit milestones ride on top of the player base amounts.
    assert sup.amount > 1.0 or ultra.amount > 1.0


def test_mage_energy_rides_the_energy_chain(data):
    team = Team.of("arbalest", "militia", "spelldancer", data=data)
    config = PlayerConfig(energy=EnergyConfig(super_chance=100.0))
    report = evaluate(team, config=config, data=data)
    energy, mage = report["energy"], report["mage_energy"]
    # Arbalest VII grants +12% Power Mage Energy.
    assert mage.base_multiplier == pytest.approx(1.12)
    assert mage.value == pytest.approx(mage.base_multiplier * energy.value)


# ------------------------------------------------------------------ data sanity


def test_no_personal_exp_bonuses(data):
    """The one upstream personal exp bonus is corrected to global in the build."""
    assert all(
        b.scope == "global"
        for b in data.synergies + data.milestones
        if b.stat.startswith("exp")
    )


def test_hero_lookup_accepts_names_and_ids(data):
    assert data.hero("militia").id == "militia"
    assert data.hero("Militia").id == "militia"
    assert data.hero("  mIlItIa ").id == "militia"
    with pytest.raises(KeyError):
        data.hero("nosuchhero")


def test_boss_exp_multiplies_the_regular_exp_value(data):
    """Viking VIII grants +40% Boss Exp; boss exp is regular exp times that."""
    team = Team.of("viking", "wizard", "necromancer", "ballista", data=data)
    report = evaluate(team, data=data)
    regular, boss = report["exp"], report["boss_exp"]

    assert boss.chain == pytest.approx(regular.chain)
    assert boss.value > regular.value
    assert boss.value == pytest.approx(
        regular.value * boss.base_multiplier / regular.base_multiplier
    )


def test_boss_exp_equals_regular_without_boss_sources(data):
    team = Team.of("militia", "apprentice", data=data)
    report = evaluate(team, data=data)
    assert report["boss_exp"].value == pytest.approx(report["exp"].value)
    assert report["boss_gold"].value == pytest.approx(report["gold"].value)


def test_boss_gold_uses_only_global_boss_sources(data):
    """Ranger VIII (+800% Boss Gold, global) counts; Ninja VIII is personal."""
    team = Team.of("ranger", "samurai", "berserker", "forester", data=data)
    report = evaluate(team, data=data)
    ratio = report["boss_gold"].base_multiplier / report["gold"].base_multiplier
    assert ratio == pytest.approx(9.0)  # +800% -> x9


# ------------------------------------------------------- partner discount


def test_discount_drops_one_partner_of_a_two_partner_synergy(data):
    """Ballista VII needs Dicemaster+Ranger; with the discount, Ranger alone does."""
    target = synergy(data, "ballista", 14)
    assert target.requires == ("dicemaster", "ranger")

    roster = ("ballista", "ranger")  # no dicemaster
    team = Team.of(*roster, data=data)

    without = [a for a in active_bonuses(team, data) if a.bonus is target]
    assert without == []

    mods = Modifiers(per_hero={"ballista": HeroModifier(partner_discount=1)})
    with_discount = [a for a in active_bonuses(team, data, mods) if a.bonus is target]
    assert len(with_discount) == 1


def test_discount_is_per_hero(data):
    """Ballista has the attribute; Ranger does not, so Ranger's synergies are unchanged."""
    mods = Modifiers(per_hero={"ballista": HeroModifier(partner_discount=1)})
    assert mods.partner_discount("ballista") == 1
    assert mods.partner_discount("ranger") == 0


def test_discount_needs_any_two_of_three(data):
    """Ballista IX needs Viking+Archer+Veteran; with the discount any two suffice."""
    target = synergy(data, "ballista", 16)
    assert target.requires == ("viking", "archer", "veteran")
    mods = Modifiers(per_hero={"ballista": HeroModifier(partner_discount=1)})

    def fires(*roster):
        team = Team.of("ballista", *roster, data=data)
        return bool([a for a in active_bonuses(team, data, mods) if a.bonus is target])

    assert fires("archer", "veteran")  # two of three
    assert fires("viking", "archer")
    assert not fires("archer")  # one is not enough


def test_discount_never_applies_to_single_partner_synergies(data):
    """Ballista VII (Militia) has one partner, so the discount must not free it."""
    target = synergy(data, "ballista", 13)
    assert len(target.requires) == 1
    mods = Modifiers(per_hero={"ballista": HeroModifier(partner_discount=1)})

    team = Team.of("ballista", "ranger", data=data)  # no militia
    assert [a for a in active_bonuses(team, data, mods) if a.bonus is target] == []


def test_discount_on_duplicate_requirement(data):
    """Sovereign VIII needs 3 Crusaders; a discount brings it down to 2."""
    target = synergy(data, "sovereign", 15)
    mods = Modifiers(per_hero={"sovereign": HeroModifier(partner_discount=1)})

    two = Team.of("sovereign", "crusader", "crusader", data=data)
    assert [a for a in active_bonuses(two, data) if a.bonus is target] == []
    assert len([a for a in active_bonuses(two, data, mods) if a.bonus is target]) == 1


# ------------------------------------------------- partner rank eligibility


def test_partner_must_reach_the_synergy_rank(data):
    """Veteran IX needs Viking+Archer+Ballista at rank 1500. An under-ranked
    Viking is on the field but cannot complete it."""
    target = synergy(data, "veteran", 16)
    assert target.requires == ("viking", "archer", "ballista")
    assert target.rank_required == 1500

    roster = ("veteran", "viking", "archer", "ballista")

    def fires(**ranks):
        team = Team.of(*roster, data=data, ranks=ranks)
        return bool([a for a in active_bonuses(team, data) if a.bonus is target])

    assert fires()  # everyone at the default 5000
    assert not fires(viking=700), "rank-700 Viking must not complete a rank-1500 synergy"
    assert not fires(archer=1499)
    assert fires(viking=1500), "exactly at the requirement is enough"


def test_owner_rank_and_partner_rank_are_both_required(data):
    target = synergy(data, "veteran", 16)
    roster = ("veteran", "viking", "archer", "ballista")

    def fires(**ranks):
        team = Team.of(*roster, data=data, ranks=ranks)
        return bool([a for a in active_bonuses(team, data) if a.bonus is target])

    assert not fires(veteran=700), "owner below rank blocks it"
    assert not fires(viking=700), "partner below rank blocks it"


def test_low_rank_partner_only_blocks_synergies_above_its_rank(data):
    """A rank-700 Viking still completes synergies requiring rank 500, but not 1500."""
    low_tier = synergy(data, "veteran", 14)  # rank 500, Viking + Forester
    high_tier = synergy(data, "veteran", 16)  # rank 1500, Viking + Archer + Ballista
    assert (low_tier.rank_required, high_tier.rank_required) == (500, 1500)

    team = Team.of("veteran", "viking", "forester", "archer", "ballista",
                   data=data, ranks={"viking": 700})
    fired = {a.bonus for a in active_bonuses(team, data)}

    assert low_tier in fired, "rank 500 <= 700, Viking still counts"
    assert high_tier not in fired, "rank 1500 > 700, Viking no longer counts"


def test_discount_can_cover_an_underranked_partner(data):
    """With a discount, two eligible partners carry a three-partner synergy."""
    target = synergy(data, "ballista", 16)  # Viking+Archer+Veteran, rank 1500
    mods = Modifiers(per_hero={"ballista": HeroModifier(partner_discount=1)})
    team = Team.of("ballista", "viking", "archer", "veteran", data=data, ranks={"viking": 700})

    assert [a for a in active_bonuses(team, data) if a.bonus is target] == []
    assert len([a for a in active_bonuses(team, data, mods) if a.bonus is target]) == 1
