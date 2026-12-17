# Idle Hero TD — team optimizer

> Finds the best 10-hero team for the mobile game *Idle Hero TD* by scoring **every** legal team exactly, not heuristically.

Given a team of 10 heroes, `ihtd` computes the expected **exp**, **gold**, **damage**, **energy**
and **mage energy** multipliers produced by its synergies and milestones. `ihtd-search` then
scans all teams to find the best one for a chosen metric.

## Highlights

- **Exhaustive search, vectorised**: the game data is compiled once into NumPy matrices, so teams are scored in batches at ~4 µs each instead of ~1.8 ms; tens of millions of teams in minutes.
- **Faithful game model**: additive vs. multiplicative stacking, chance clamping with overflow converted to amount, crit / super / ultra chains. Validated against the in-game stat screen.
- **Tested**: the fast path and the reference implementation agree to 1e-12 on every metric (pytest, ruff).
- **Reproducible data**: built from a vendored community dataset, with documented corrections of upstream errors.

**Stack**: Python · NumPy · uv · pytest · ruff

![In-game stat screen used to calibrate the model](screenshots.png)

---

## Setup

Managed with [uv](https://docs.astral.sh/uv/). Standalone project (not a member of the
parent `idle-hero-td` Poetry workspace).

```bash
uv sync                 # create .venv and install deps
uv run pytest           # tests
uv run ruff check .     # lint
```

## Usage

```bash
uv run ihtd Warlord Titan Warlock Warlock Crusader Crusader Crusader Sovereign Templar Scout
uv run ihtd <heroes...> --sources                      # list every active synergy
uv run ihtd <heroes...> --config config/player.json     # with your own numbers
```

Repeat a name for duplicates. Names and ids both work, case-insensitively.

```python
from ihtd import PlayerConfig, Team, evaluate

team = Team.of("ballista", "ballista", "ballista", "ranger", "ranger",
               "wizard", "archer", "viking", "veteran", "templar")
report = evaluate(team, config=PlayerConfig.load("config/player.json"))
print(report["exp"].value)
```

### Best-team search

```bash
uv run ihtd-search -c config/player.json -m boss_exp \
    -r viking -r archer -r veteran -r ballista --rank viking=600 --top 15
```

Scores **every** legal team (10 heroes, at most 3 copies each) and lists the best,
so the answer is exact rather than heuristic. `-r HERO[=N]` requires at least N copies
(more are still allowed), `--ban HERO` excludes one, `--rank` / `--level` gate synergies
and milestones as in `ihtd`. A progress bar shows the ETA.

It is fast because `ihtd.search` compiles the data once: milestones become a per-copy
matrix and each synergy an owner / partners / threshold rule, so millions of teams are
scored as numpy batches (~4 µs per team vs ~1.8 ms for `evaluate`). The tests check the
two agree to 1e-12 on every metric. Four required heroes leave ~10.6M teams (~45 s),
three leave ~73M (~5 min), two ~440M (~30 min). Long runs are worth backgrounding.

```python
from ihtd import PlayerConfig, search
results = search(PlayerConfig.load("config/player.json"), "boss_exp",
                 required={"viking": 1, "archer": 1}, ranks={"viking": 600})
```

### Player config

Hero bonuses are *bonuses on top of a base* that comes from research, runes, tech and
gems — none of which live in the hero data. Copy `config/player.example.json` to
`config/player.json`, fill it from the in-game stat screen, pass `--config`.

Two kinds of input:

**Base chain values** — what a kill is worth before hero bonuses, plus the super/ultra
chances and amounts already on the account. These matter most for clamping: once a
chance passes 100% further chance is nearly dead weight, so the base decides which
comps actually win.

Chances are entered as displayed (`+65%` → `65.0`). Amounts are converted to
multipliers, where `1.0` means no bonus (`+659%` → `7.59`) — a bare super hit is
already worth 3x before any amount bonus.

Exp applies its flat base first and its percentage second, which the game confirms:

```
Effective Kill Exp = Exp Bonus (Base) * (1 + Exp Bonus (%) / 100)
       10.80B      =      37.28M      * (1 + 28870/100)
```

so `exp.base_rank_exp` and `exp.base_multiplier` are separate fields. Hero `Rank Exp`
bonuses add into the flat base, *before* the percentage.

JSON has no comments, so any key starting with `_` is ignored on load — use it to
record where a number came from (`"_display": "+659%"`).

**Modifiers** — multipliers that scale the hero bonuses themselves:

| key | meaning |
|---|---|
| `synergy_pct` | list of fixed "+X% to all synergies" sources |
| `synergy_stack_pct` | size of one *repeated* synergy source |
| `synergy_tier_pct` | "+X% to tier N synergies", keyed by roman tier |
| `milestone_pct` | list of fixed "+X% to all milestones" sources |
| `milestone_stack_pct` | size of one repeated milestone source |
| `stacks` | how many repeated sources are owned (shared by both) |
| `per_hero.<id>.synergy_pct` | per-hero synergy scaling (hero attributes) |
| `per_hero.<id>.milestone_pct` | per-hero milestone scaling |

Every source is an **independent multiplier** - they compound, they do not sum:

```
synergy   factor = prod(1 + p/100) * (1 + stack/100)**stacks
                   * (1 + tier/100) * (1 + per_hero/100)
milestone factor = prod(1 + p/100) * (1 + stack/100)**stacks
                   * (1 + per_hero/100)
```

So 5%, 5%, 5% plus ten 10% sources is `1.05^3 * 1.1^10 = x3.00` (**+200%**), not the
+115% that summing would give. Milestones at `1.5 * 1.25 * 1.1^10 = x4.86` (**+386%**).

A +50% synergy modifier turns a `+3000% Ultra Gold Amount` into `+4500%` *before* it
enters the multiplicative pool, and applies to **chance** stats the same way.

`stacks` exists so an uncertain count of identical sources ("10% each, and I have 8,
9 or 10 of them") can be swept from one place:

```python
from dataclasses import replace
for n in (8, 9, 10):
    cfg = replace(config, modifiers=replace(config.modifiers, stacks=n))
```

## Model

* Only **global** bonuses count. Personal bonuses apply to a single tower and are
  ignored (`include_personal=True` on `active_bonuses` if ever needed).
* A hero contributes its **milestones** (gated on hero *level*) and its **synergies**
  (gated on hero *rank*, and on partner heroes being on the field).
* Synergy requirements are a **multiset** — `[crusader, crusader, crusader]` means three
  Crusaders — and the owning instance **never counts towards its own requirement**.
* Duplicate heroes each contribute their own bonuses.

Stacking, per `data/stats.json`:

| role | rule |
|---|---|
| `chance` | additive |
| `flat` | additive (energy income, rank exp, skill power) |
| `amount` | multiplicative, `prod(1 + v/100)` |

Chance over 100% is clamped, and the excess converts to amount at **+5% per 1% over**.

A super hit is 3x a normal hit; an ultra hit is 3x a super hit. Super and ultra
**replace** the normal outcome rather than adding to it:

```
chain = (1-ps)*1 + ps*(1-pu)*3*As + ps*pu*9*As*Au
```

Damage has an extra crit stage in front of that chain (4 layers: normal → crit →
super crit → ultra crit):

```
damage = damage_mult * [ (1-pc)*1 + pc*CD*chain ]
```

Gold rides the chain under a `Kill Gold` multiplier. Exp and energy use the chain
directly, with `Rank Exp` / `Energy Income` reported separately as flat additions.
Power Mage energy scales off energy income, so it is the energy chain times the
Power Mage multiplier.

## Data

Source: [princeandrew01/IHTDData](https://github.com/princeandrew01/IHTDData), rendered at
<https://princeandrew01.github.io/IHTDData/>. The upstream file is vendored at
`data/raw/heroes.json` so builds are reproducible offline.

```bash
uv run scripts/build_data.py            # rebuild from the vendored copy
uv run scripts/build_data.py --fetch    # re-download upstream first, then rebuild
```

| File | Contents |
|---|---|
| `data/heroes.json` | 42 heroes: rarity, class, base stats, skill |
| `data/synergies.json` | 672 records (42 heroes x 16 synergies) |
| `data/milestones.json` | 714 records (42 heroes x 17 milestones) |
| `data/stats.json` | stat taxonomy: family / role / combine rule |

Unlock thresholds:

* synergies, by **rank**: `0, 15, 50, 100, 150, 250, 500, 1000, 1500` (tiers I–IX).
  Tiers I–VII hold **two** synergies sharing a rank requirement, so `level` (1..16) is
  the unique key, not `tier`.
* milestones, by **level**: `25 … 10000` (17 steps).

Defaults assume rank 5000 / level 12000, i.e. everything unlocked. Override per hero
with `Team.of(..., ranks={...}, levels={...})`.

### Upstream corrections

`MILESTONE_SCOPE_FIXES` in `scripts/build_data.py` patches known upstream errors:

* Apprentice milestone 10 (level 2500, `+10% Super Exp Amount`) is marked *personal*
  upstream but is *global* in game. It was the only non-global exp bonus in the whole
  dataset, which is what flagged it.

### Superseded

`IdleHeroTD Data Sheet - *.csv` are the old community spreadsheet exports (game v11.4,
Dec 2024). Kept for reference only; **not** used by the build.
