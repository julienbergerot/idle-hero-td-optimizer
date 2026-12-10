"""Human-readable rendering of a TeamReport."""

from __future__ import annotations

from collections import Counter

from .calc import Metric, TeamReport
from .data import MAX_LEVEL, MAX_RANK, load

METRIC_ORDER = ("exp", "boss_exp", "gold", "boss_gold", "damage", "energy", "mage_energy")


def _fmt(value: float) -> str:
    """Format like the game does: scientific past a million, plain below."""
    magnitude = abs(value)
    if magnitude >= 1e6:
        mantissa, _, exponent = f"{value:.4e}".partition("e")
        return f"{mantissa}E+{int(exponent)}"
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:,.1f}"
    return f"{value:,.3f}"


def _layer_line(label: str, layer) -> str:
    flag = "  [CLAMPED]" if layer.clamped else ""
    overflow = f" (+{layer.overflow_pct:.1f}% over -> amount x{1 + 0.05 * layer.overflow_pct:.2f})" if layer.clamped else ""
    return (f"      {label:<6} chance {layer.chance_pct:7.2f}% -> p={layer.probability:.4f}"
            f"   amount x{layer.amount:,.3f}{flag}{overflow}")


def format_metric(key: str, metric: Metric, base: Metric | None = None) -> str:
    """Render one metric. `base` is the non-boss counterpart, rendered as a delta.

    A boss metric carried by a different tower than its base is rendered in full.
    """
    if base is not None and base.carrier == metric.carrier:
        boss_factor = metric.base_multiplier / base.base_multiplier
        label = "boss multiplier" if boss_factor != 1.0 else "boss multiplier (none active)"
        value = (f"      => effective {metric.flat_label:<12} {_fmt(metric.value)}"
                 if metric.is_absolute
                 else f"      => expected multiplier  x{_fmt(metric.value)}")
        return "\n".join([
            f"  {metric.name}",
            f"      {label:<21} x{_fmt(boss_factor)}",
            value,
        ])

    lines = [f"  {metric.name}"]
    if metric.carrier:
        lines.append(f"      best tower            {load().heroes[metric.carrier].name}"
                     " (global + its personal bonuses)")
    if metric.base_multiplier != 1.0:
        lines.append(f"      base multiplier       x{_fmt(metric.base_multiplier)}")
    if metric.flat_label:
        lines.append(f"      {metric.flat_label:<21} {_fmt(metric.base_flat)} base "
                     f"+ {_fmt(metric.flat_bonus)} team = {_fmt(metric.flat_total)}")
    lines.append(f"      super/ultra chain     x{_fmt(metric.chain)}")
    for label, layer in metric.layers.items():
        lines.append(_layer_line(label, layer))
    if metric.is_absolute:
        lines.append(f"      => effective {metric.flat_label:<12} {_fmt(metric.value)}")
    else:
        lines.append(f"      => expected multiplier  x{_fmt(metric.value)}")
    return "\n".join(lines)


def format_report(report: TeamReport, show_sources: bool = False) -> str:
    data = load()
    counts = Counter(report.team.heroes)
    roster = ", ".join(
        f"{data.heroes[h].name}" + (f" x{n}" if n > 1 else "")
        for h, n in sorted(counts.items(), key=lambda kv: data.heroes[kv[0]].order)
    )

    off_default = [
        f"{data.heroes[h].name} rank {report.team.rank_of(h)}"
        for h in sorted(counts, key=lambda x: data.heroes[x].order)
        if report.team.rank_of(h) != MAX_RANK
    ] + [
        f"{data.heroes[h].name} level {report.team.level_of(h)}"
        for h in sorted(counts, key=lambda x: data.heroes[x].order)
        if report.team.level_of(h) != MAX_LEVEL
    ]

    synergy_hits = sum(1 for a in report.actives if a.bonus.source == "synergy")
    milestone_hits = sum(1 for a in report.actives if a.bonus.source == "milestone")

    out = [
        "=" * 78,
        f"TEAM ({len(report.team.heroes)}): {roster}",
        "=" * 78,
        (f"active global bonuses: {len(report.actives)}"
         f"  ({synergy_hits} synergies, {milestone_hits} milestones)"),
    ]
    if off_default:
        out.append("not at default: " + ", ".join(off_default))
    for family, mods in report.modifiers.items():
        label = "exp metrics" if family == "exp" else "other metrics"
        out.append(f"{label:<14} {mods.stacks:2d} stacks: "
                   f"synergies +{mods.synergy_total_pct:,.2f}%  "
                   f"milestones +{mods.milestone_total_pct:,.2f}%")
    out.append("")

    boss_parent = {"boss_exp": "exp", "boss_gold": "gold"}
    for key in METRIC_ORDER:
        parent = boss_parent.get(key)
        base = report.metrics[parent] if parent else None
        out.append(format_metric(key, report.metrics[key], base))
        out.append("")

    if show_sources:
        out.append("-" * 78)
        out.append("ACTIVE SYNERGIES")
        out.append("-" * 78)
        rows = [a for a in report.actives if a.bonus.source == "synergy"]
        rows.sort(key=lambda a: (data.heroes[a.hero].order, a.bonus.level or 0))
        for a in rows:
            need = "+".join(data.heroes[h].name for h in a.bonus.requires)
            copy = f"#{a.instance + 1}" if counts[a.hero] > 1 else "  "
            out.append(f"  {data.heroes[a.hero].name:<13}{copy} "
                       f"{a.bonus.tier:<5} {a.bonus.description:<28} <- {need}")

    return "\n".join(out)
