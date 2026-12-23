"""The ``chart`` tool: a line, bar or scatter chart as an SVG file, with the standard library only.

The file goes through ``write_file``, so path rules, permissions and rewind are
the same as for any other edit. All text is escaped and the file has no script.
"""
from __future__ import annotations

import math
import re
from itertools import chain
from xml.sax.saxutils import escape, quoteattr

from .tools import Tool, ToolError, ToolRegistry, _s, _schema

KINDS = ("line", "bar", "scatter")
# A fixed order that stays distinct for colour-blind readers; a scatter chart is safe for the first three only.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MAX_SCATTER_SERIES = 3
MAX_POINTS = 5000
MAX_BARS = 200
MAX_NUMBER = 1e15
INK, SOFT_INK, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
WIDTH, HEIGHT, LEFT, RIGHT, BOTTOM = 760, 440, 76, 80, 64
MAX_BAR_WIDTH, BAR_GAP, CORNER = 24, 2, 4


def _text(value: object, limit: int = 80) -> str:
    """Escaped, without characters that XML forbids."""
    clean = re.sub(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", str(value))
    return escape(clean if len(clean) <= limit else clean[:limit - 3] + "...")


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) <= MAX_NUMBER:     # NaN fails the comparison
        raise ToolError(f"every value must be a number between -1e15 and 1e15, got {str(value)[:40]}")
    return float(value)


def _ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round numbers that cover the range."""
    if low == high:
        low, high = min(low, 0.0), max(high, 0.0) or low + 1.0
    rough = (high - low) / count
    power = 10.0 ** math.floor(math.log10(rough))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= rough * 0.999)
    return [i * step for i in range(math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9) + 1)]


def _show(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.4g}" if abs(value) < 1000 else f"{value:,.1f}"


def _series(spec: dict, kind: str) -> tuple[list[tuple[str, list[tuple[float, float]]]], list[str] | None]:
    raw = spec.get("series")
    if not isinstance(raw, list) or not raw or not all(isinstance(s, dict) for s in raw):
        raise ToolError("series must be a list of {name, values} or {name, points}")
    most = MAX_SCATTER_SERIES if kind == "scatter" else len(COLORS)
    if len(raw) > most:
        raise ToolError(f"a {kind} chart can show {most} series; put the rest in another chart")
    labels = spec.get("labels")
    if labels is not None and not isinstance(labels, list):
        raise ToolError("labels must be a list")
    result = []
    for item in raw:
        values, points = item.get("values"), item.get("points")
        if isinstance(values, list) and values and labels and kind != "scatter":
            if len(values) != len(labels):
                raise ToolError(f"series {str(item.get('name'))[:40]!r} has {len(values)} values for {len(labels)} labels")
            pairs = [(float(i), _number(v)) for i, v in enumerate(values)]
        elif isinstance(points, list) and points and kind != "bar" and not labels:
            if not all(isinstance(p, list) and len(p) == 2 for p in points):
                raise ToolError("points must be a list of [x, y]")
            pairs = [(_number(x), _number(y)) for x, y in points]
        else:
            raise ToolError("a bar chart needs labels and values; a scatter chart needs points; a line chart takes either")
        result.append((_text(item.get("name", ""), 20), pairs))
    if sum(len(p) for _, p in result) > (MAX_BARS if kind == "bar" else MAX_POINTS):
        raise ToolError("too many points for one chart")
    return result, [_text(label, 24) for label in labels] if labels else None


def _bar(x: float, width: float, base: float, tip: float) -> str:
    """A column with a round data end and a square foot on the baseline."""
    r = min(CORNER, width / 2, abs(tip - base))
    down = r if tip < base else -r
    return (f"M{x:.2f},{base:.2f}V{tip + down:.2f}Q{x:.2f},{tip:.2f} {x + r:.2f},{tip:.2f}"
            f"H{x + width - r:.2f}Q{x + width:.2f},{tip:.2f} {x + width:.2f},{tip + down:.2f}V{base:.2f}Z")


def render_svg(spec: dict) -> str:
    """The chart as an SVG document, or ``ToolError`` that says what is wrong with the data."""
    kind = spec.get("type")
    if kind not in KINDS:
        raise ToolError(f"type must be one of {', '.join(KINDS)}")
    series, labels = _series(spec, kind)
    title = _text(spec.get("title", ""), 90)
    xs, ys = ([p[axis] for p in chain(*(points for _, points in series))] for axis in (0, 1))
    y_ticks = _ticks(min(*ys, 0.0) if kind == "bar" else min(ys), max(*ys, 0.0) if kind == "bar" else max(ys))
    x_ticks = [] if labels else _ticks(min(xs), max(xs))
    x_low, x_high = (-0.5, len(labels) - 0.5) if labels else (x_ticks[0], x_ticks[-1])
    legend = len(series) > 1
    top, foot, right = 84 if legend else 56, HEIGHT - BOTTOM, WIDTH - RIGHT

    def px(x: float) -> float:
        return LEFT + (x - x_low) / (x_high - x_low) * (right - LEFT)

    def py(y: float) -> float:
        return foot - (y - y_ticks[0]) / (y_ticks[-1] - y_ticks[0]) * (foot - top)

    def label(x: float, y: float, text: str, anchor: str = "middle", color: str = SOFT_INK, extra: str = "") -> str:
        return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}"{extra}>{text}</text>'

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" aria-label={quoteattr(title)} '
           'font-family="system-ui, Segoe UI, sans-serif" font-size="12">', f"<title>{title}</title>", f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
           label(LEFT, 30, title, "start", INK, ' font-size="16" font-weight="600"')]
    for tick in y_ticks:
        out += [f'<path d="M{LEFT},{py(tick):.1f}H{right}" stroke="{SOFT_INK if tick == 0 else GRID}"/>', label(LEFT - 8, py(tick) + 4, _show(tick), "end")]
    every = math.ceil(len(labels) * max(map(len, labels)) * 7 / (right - LEFT)) if labels else 1      # leave labels out before they overlap
    for x, text in ([(i, t) for i, t in enumerate(labels) if i % max(1, every) == 0] if labels else [(t, _show(t)) for t in x_ticks]):
        out.append(label(px(x), foot + 18, text))
    out += [label((LEFT + right) / 2, HEIGHT - 16, _text(spec.get("x_label", ""))),
            label(18, (top + foot) / 2, _text(spec.get("y_label", "")), extra=f' transform="rotate(-90 18 {(top + foot) / 2:.1f})"')]

    ends: list[float] = []
    show_values = kind == "bar" and not legend and max(len(_show(y)) for y in ys) * 7 <= px(1) - px(0)      # neighbours must not touch
    slot = min(MAX_BAR_WIDTH + BAR_GAP, 0.8 * (px(1) - px(0)) / len(series)) if kind == "bar" else 0.0
    for index, (name, points) in enumerate(series):
        color = COLORS[index]
        if legend:
            x = LEFT + index % 4 * 160
            y = 50 + index // 4 * 16
            out += [f'<rect x="{x}" y="{y}" width="10" height="10" rx="2" fill="{color}"/>', label(x + 16, y + 9, name, "start", INK)]
        if kind == "line":
            points = sorted(points)
            out.append(f'<path class="line" d="M{"L".join(f"{px(x):.2f},{py(y):.2f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><title>{name}</title></path>')
            x, y = points[-1]
            out.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
            if all(abs(py(y) - other) >= 14 for other in ends):
                out.append(label(px(x) + 10, py(y) + 4, _show(y), "start", INK))
                ends.append(py(y))
            continue
        for x, y in points:
            tip = f"<title>{name} {labels[int(x)] if labels else _show(x)}: {_show(y)}</title>"
            if kind == "scatter":
                out.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2">{tip}</circle>')
                continue
            left = px(x) + (index - len(series) / 2) * slot + min(BAR_GAP, slot / 4) / 2
            width = slot - min(BAR_GAP, slot / 4)
            out.append(f'<path class="bar" d="{_bar(left, width, py(0), py(y))}" fill="{color}">{tip}</path>')
            if show_values:
                out.append(label(left + width / 2, py(y) + (-5 if y >= 0 else 14), _show(y), color=INK))
    return "\n".join([*out, "</svg>", ""])


def chart_tool(registry: ToolRegistry) -> Tool:
    def run(args: dict) -> str:
        path = str(args.get("path", ""))
        if not path.lower().endswith(".svg"):
            raise ToolError("path must end in .svg")
        return registry._write_file({"path": path, "content": render_svg(args)})

    text = {"type": "string", "optional": True}
    return Tool(
        "chart", "Write a line, bar or scatter chart as an SVG file. Give labels with values, or points for numeric x.",
        _schema(path=_s("path ending in .svg"), type={"type": "string", "enum": list(KINDS)}, title=dict(text), x_label=dict(text), y_label=dict(text),
                labels={"type": "array", "items": {"type": "string"}, "optional": True},
                series={"type": "array", "items": {"type": "object"}, "description": '[{"name": "a", "values": [1, 2]}] or [{"name": "a", "points": [[0, 1], [1, 2]]}]'}),
        run, registry._write_risk, lambda a: str(a.get("path", "")))
