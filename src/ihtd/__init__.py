"""Idle Hero TD team composition analysis."""

from __future__ import annotations

import argparse
import pathlib
from collections import Counter

from tqdm import tqdm

from .calc import ActiveBonus, Metric, StatTotals, Team, TeamReport, evaluate
from .config import (
    Chain,
    DamageConfig,
    EnergyConfig,
    ExpConfig,
    GoldConfig,
    HeroModifier,
    Modifiers,
    PlayerConfig,
)
from .data import MAX_LEVEL, MAX_RANK, Dataset, load
from .report import format_report
from .search import METRIC_STATS, Result, search

__all__ = [
    "ActiveBonus",
    "Chain",
    "DamageConfig",
    "Dataset",
    "EnergyConfig",
    "ExpConfig",
    "GoldConfig",
    "HeroModifier",
    "Metric",
    "Modifiers",
    "PlayerConfig",
    "Result",
    "StatTotals",
    "Team",
    "TeamReport",
    "evaluate",
    "format_report",
    "load",
    "main",
    "search",
    "search_main",
]


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="ihtd",
        description="Evaluate an Idle Hero TD team composition.",
    )
    ap.add_argument("heroes", nargs="+", help="hero names or ids (repeat for duplicates)")
    ap.add_argument("--config", "-c", type=pathlib.Path,
                    help="player config JSON (see config/player.example.json)")
    ap.add_argument("--rank", action="append", metavar="HERO=N", default=[],
                    help=f"override a hero's rank (default {MAX_RANK}); repeatable. "
                         "A synergy needs its partners at its rank too.")
    ap.add_argument("--level", action="append", metavar="HERO=N", default=[],
                    help=f"override a hero's level (default {MAX_LEVEL}); repeatable")
    ap.add_argument("--sources", action="store_true",
                    help="list every active synergy and what triggered it")
    ap.add_argument("--personal", action="store_true",
                    help="score gold, boss gold and damage on the best tower: global "
                         "bonuses plus that hero's own personal bonuses")
    ap.add_argument("--tower", metavar="HERO",
                    help="like --personal, but score this hero's tower (the main DPS)")
    args = ap.parse_args()

    config = PlayerConfig.load(args.config) if args.config else PlayerConfig()
    data = load()

    team = Team.of(*args.heroes, data=data,
                   ranks=_overrides(ap, data, args.rank), levels=_overrides(ap, data, args.level))
    print(format_report(evaluate(team, config=config, data=data, personal=args.personal,
                                 tower=args.tower),
                        show_sources=args.sources))


def _overrides(ap: argparse.ArgumentParser, data: Dataset, pairs: list[str],
               default: int | None = None) -> dict[str, int]:
    """Parse repeated HERO=N flags. With `default`, a bare HERO means HERO=default."""
    out: dict[str, int] = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if not value:
            if default is None:
                ap.error(f"expected HERO=N, got {pair!r}")
            value = str(default)
        out[data.hero(name).id] = int(value)
    return out


def search_main() -> None:
    ap = argparse.ArgumentParser(
        prog="ihtd-search",
        description="Find the best Idle Hero TD team for one metric by exhaustive search.",
    )
    ap.add_argument("--metric", "-m", default="boss_exp", choices=sorted(METRIC_STATS))
    ap.add_argument("--config", "-c", type=pathlib.Path,
                    help="player config JSON (see config/player.example.json)")
    ap.add_argument("--require", "-r", action="append", metavar="HERO[=N]", default=[],
                    help="hero that must be in the team, at least N copies (default 1); "
                         "repeatable. More copies are still allowed.")
    ap.add_argument("--ban", action="append", metavar="HERO", default=[],
                    help="hero that must not be in the team; repeatable")
    ap.add_argument("--rank", action="append", metavar="HERO=N", default=[],
                    help=f"override a hero's rank (default {MAX_RANK}); repeatable")
    ap.add_argument("--level", action="append", metavar="HERO=N", default=[],
                    help=f"override a hero's level (default {MAX_LEVEL}); repeatable")
    ap.add_argument("--top", type=int, default=15, help="how many teams to list")
    ap.add_argument("--sources", action="store_true",
                    help="list every active synergy of the best team")
    ap.add_argument("--personal", action="store_true",
                    help="score gold, boss gold and damage on the best tower: global "
                         "bonuses plus that hero's own personal bonuses")
    ap.add_argument("--tower", metavar="HERO",
                    help="like --personal, but score this hero's tower (the main DPS)")
    args = ap.parse_args()

    config = PlayerConfig.load(args.config) if args.config else PlayerConfig()
    data = load()
    bar = tqdm(unit=" teams", unit_scale=True, smoothing=0.1)

    def progress(scored: int, total: int) -> None:
        bar.total = total
        bar.update(scored - bar.n)

    results = search(
        config, args.metric,
        required=_overrides(ap, data, args.require, default=1),
        banned={data.hero(h).id for h in args.ban},
        ranks=_overrides(ap, data, args.rank), levels=_overrides(ap, data, args.level),
        top=args.top, data=data, progress=progress, personal=args.personal,
        tower=args.tower,
    )
    bar.close()
    if not results:
        print("no legal team")
        return

    best = results[0].value
    for i, result in enumerate(results, 1):
        counts = Counter(result.team.heroes)
        names = ", ".join(f"{n}x {data.heroes[h].name}" if n > 1 else data.heroes[h].name
                          for h, n in counts.most_common())
        print(f"{i:3d}. {result.value:.4e}  {result.value / best:6.1%}  {names}")
    print()
    print(format_report(evaluate(results[0].team, config=config, data=data,
                                 personal=args.personal, tower=args.tower),
                        show_sources=args.sources))
