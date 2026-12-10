"""Build normalized hero/synergy/milestone JSON from the IHTDData source dataset.

Upstream: https://github.com/princeandrew01/IHTDData  (src/data/heroes.json)
rendered at https://princeandrew01.github.io/IHTDData/

The raw upstream file is vendored in data/raw/ so builds are reproducible offline.
Refresh it with:  uv run scripts/build_data.py --fetch
"""

from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "heroes.json"

UPSTREAM = "https://raw.githubusercontent.com/princeandrew01/IHTDData/HEAD/src/data/heroes.json"

# Stat taxonomy. Encodes how each stat aggregates across a team.
#   family  : which user-facing metric it feeds
#   role    : chance -> probability | amount -> payout multiplier | flat -> additive constant
#   combine : additive       -> sum the values
#             multiplicative -> product of (1 + value/100)
STATS: dict[str, tuple[str, str, str]] = {
    # --- exp -------------------------------------------------------------
    "killExp": ("exp", "flat", "additive"),  # displayed in game as "Rank Exp"
    "expSuperChance": ("exp", "chance", "additive"),
    "expSuperAmount": ("exp", "amount", "multiplicative"),
    "expUltraChance": ("exp", "chance", "additive"),
    "expUltraAmount": ("exp", "amount", "multiplicative"),
    "bossExp": ("exp", "amount", "multiplicative"),
    "battlepassExp": ("exp", "flat", "additive"),
    # --- gold ------------------------------------------------------------
    "killGold": ("gold", "amount", "multiplicative"),
    "goldSuperChance": ("gold", "chance", "additive"),
    "goldSuperAmount": ("gold", "amount", "multiplicative"),
    "goldUltraChance": ("gold", "chance", "additive"),
    "goldUltraAmount": ("gold", "amount", "multiplicative"),
    "bossGold": ("gold", "amount", "multiplicative"),
    "goblinHoarderGold": ("gold", "amount", "multiplicative"),
    # --- energy ----------------------------------------------------------
    "energyIncome": ("energy", "flat", "additive"),
    "energySuperChance": ("energy", "chance", "additive"),
    "energySuperAmount": ("energy", "amount", "multiplicative"),
    "energyUltraChance": ("energy", "chance", "additive"),
    "energyUltraAmount": ("energy", "amount", "multiplicative"),
    # --- power mage energy -----------------------------------------------
    "powerMageEnergy": ("mage_energy", "amount", "multiplicative"),
    # --- damage ----------------------------------------------------------
    "damage": ("damage", "amount", "multiplicative"),
    "bossDmg": ("damage", "amount", "multiplicative"),
    "ultraBossDmg": ("damage", "amount", "multiplicative"),
    # --- crit ------------------------------------------------------------
    "critChance": ("crit", "chance", "additive"),
    "critDmg": ("crit", "amount", "multiplicative"),
    "superCritChance": ("crit", "chance", "additive"),
    "superCritDmg": ("crit", "amount", "multiplicative"),
    "ultraCritChance": ("crit", "chance", "additive"),
    "ultraCritDmg": ("crit", "amount", "multiplicative"),
    # --- attack speed ----------------------------------------------------
    "attSpeed": ("attack_speed", "amount", "multiplicative"),
    # --- skill -----------------------------------------------------------
    "skillPower": ("skill", "flat", "additive"),
    "skillCd": ("skill", "amount", "multiplicative"),
    "skillDuration": ("skill", "flat", "additive"),
    "instantSkillChance": ("skill", "chance", "additive"),
    # --- misc / one-off currencies ---------------------------------------
    "range": ("misc", "amount", "multiplicative"),
    "alienTech": ("misc", "flat", "additive"),
    "shadowRunes": ("misc", "flat", "additive"),
    "instantRagsToRiches": ("misc", "flat", "additive"),
    "instantSpell_powerPlant": ("misc", "flat", "additive"),
    "instantSpell_timeWarp": ("misc", "flat", "additive"),
}


# Corrections to known upstream data errors, keyed by (hero, milestone index).
# Each entry documents what we override and why, so it can be dropped once fixed upstream.
MILESTONE_SCOPE_FIXES: dict[tuple[str, int], str] = {
    # Upstream marks this personal; in game it is global (confirmed by the player).
    # It is the only non-global exp bonus in the whole dataset, which is what flagged it.
    ("apprentice", 10): "global",  # level 2500, +10% Super Exp Amount
}


def unit_for(stat: str, description: str) -> str:
    """Derive the unit. The upstream description string is authoritative."""
    if stat == "skillDuration":
        return "seconds"
    return "percent" if "%" in description else "flat"


def fetch_raw() -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UPSTREAM) as resp:
        RAW.write_bytes(resp.read())
    print(f"fetched upstream -> {RAW.relative_to(ROOT)}")


def partners(entry: dict) -> list[str]:
    return [h for h in (entry.get("hero1"), entry.get("hero2"), entry.get("hero3")) if h]


def build() -> None:
    raw = json.loads(RAW.read_text(encoding="utf-8"))

    heroes: list[dict] = []
    synergies: list[dict] = []
    milestones: list[dict] = []

    for h in raw["heroes"]:
        heroes.append({
            "id": h["id"],
            "name": h["name"],
            "rarity": h["rarity"],
            "class": h["class"],
            "order": h["order"],
            "unlock_tier": h.get("unlockTier"),
            "base_stats": h.get("baseStats", {}),
            "skill_name": (h.get("skill") or {}).get("name"),
        })

        for s in h["synergies"]:
            synergies.append({
                "hero": h["id"],
                "level": s["synergyLevel"],  # 1..16, unique per hero
                "tier": s["tier"],  # roman I..IX; tiers I-VII hold two synergies each
                "rank_required": s["rankRequired"],
                "requires": partners(s),  # partners; the owner instance never self-counts
                "stat": s["type"],
                "stat_name": s["name"],
                "scope": s["scope"],  # global | personal
                "value": float(s["amount"]),
                "unit": unit_for(s["type"], s["description"]),
                "description": s["description"],
            })

        for m in h["milestones"]:
            index = m["milestone"]
            scope = MILESTONE_SCOPE_FIXES.get((h["id"], index), m["scope"])
            milestones.append({
                "hero": h["id"],
                "milestone": index,  # 1..17
                # Milestones gate on hero LEVEL (max 10000), synergies gate on RANK
                # (max 1500). Two separate progression tracks - do not conflate them.
                "level_required": m["requirement"],
                "stat": m["type"],
                "stat_name": m["name"],
                "scope": scope,
                "value": float(m["amount"]),
                "unit": unit_for(m["type"], m["description"]),
                "description": m["description"],
            })

    records = synergies + milestones
    stats = {
        stat: {
            "name": next((r["stat_name"] for r in records if r["stat"] == stat), stat),
            "family": family,
            "role": role,
            "combine": combine,
        }
        for stat, (family, role, combine) in STATS.items()
    }

    for name, payload in (
        ("heroes", heroes),
        ("synergies", synergies),
        ("milestones", milestones),
        ("stats", stats),
    ):
        (DATA / f"{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # --- validation ------------------------------------------------------
    ids = {h["id"] for h in heroes}
    assert len(heroes) == 42, len(heroes)
    assert len(synergies) == 42 * 16, len(synergies)
    assert len(milestones) == 42 * 17, len(milestones)
    unknown = {p for s in synergies for p in s["requires"]} - ids
    assert not unknown, f"unknown partner heroes: {sorted(unknown)}"
    missing = {r["stat"] for r in records} - set(STATS)
    assert not missing, f"stats missing from STATS taxonomy: {sorted(missing)}"

    applied = sum(1 for m in milestones
                  if (m["hero"], m["milestone"]) in MILESTONE_SCOPE_FIXES)
    assert applied == len(MILESTONE_SCOPE_FIXES), "a scope fix did not match any record"
    personal_exp = [m for m in milestones
                    if m["stat"].startswith("exp") and m["scope"] == "personal"]
    assert not personal_exp, f"unexpected personal exp bonus: {personal_exp}"

    print(f"heroes={len(heroes)} synergies={len(synergies)} milestones={len(milestones)}")
    print(f"synergy unlock ranks:   {sorted({s['rank_required'] for s in synergies})}")
    print(f"milestone unlock levels:{sorted({m['level_required'] for m in milestones})}")
    print(f"stats taxonomized:      {len(stats)}")
    print(f"upstream fixes applied: {applied}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build normalized IHTD data files.")
    ap.add_argument("--fetch", action="store_true", help="re-download the upstream dataset first")
    args = ap.parse_args()
    if args.fetch or not RAW.exists():
        fetch_raw()
    build()


if __name__ == "__main__":
    main()
