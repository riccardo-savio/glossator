"""Draw the README results chart: answer quality against input tokens on the answering model.

The numbers are the `plain` rows of docs/results.md: round 2 (`glossator eval report eu-law-2
eu-law-2-s1c` and `hotpot-2 hotpot-2-s1c`) and round 3, long context (`eu-law-2-lc`,
`hotpot-2-lc`). No dependencies: writes plain SVG with a light and a dark palette; the token
axis is logarithmic, since the whole corpus costs over ten times what the agent reads.

Usage: uv run python scripts/results_chart.py [OUT]   (default docs/assets/results.svg)
"""

import math
import sys
from pathlib import Path

# (label, input tokens per question on the answering model, quality, highlighted,
#  label placement: (dx, dy, text-anchor) from the dot's centre)
R = (11, 4, "start")
L = (-11, 4, "end")
PANELS = [
    (
        "EU law (50 reviewed questions) · correct",
        [
            ("hybrid RAG", 2024, 0.80, False, R),
            ("auto · chat router", 8386, 0.90, False, (8, 20, "start")),
            ("auto · wald-4b router", 6113, 0.96, True, (-8, 20, "start")),
            ("agent", 10181, 0.98, False, R),
            ("whole corpus in context", 140368, 1.00, False, (4, -12, "end")),
        ],
    ),
    (
        "HotpotQA (100 questions) · F1",
        [
            ("hybrid RAG", 1568, 0.74, False, R),
            ("auto · chat router", 5311, 0.80, False, (8, 20, "start")),
            ("auto · wald-4b router", 4816, 0.86, True, (0, -12, "middle")),
            ("agent", 7499, 0.83, False, L),
            ("whole corpus in context", 171107, 0.84, False, L),
        ],
    ),
]

W, H = 930, 410
PANEL_W, PANEL_H = 370, 230
LEFT, TOP, GAP = 60, 92, 90
X_MIN, X_MAX = 1_000, 300_000
Y_MIN, Y_MAX = 0.6, 1.05  # headroom above 1.0 for labels
X_TICKS = [(1_000, "1k"), (3_000, "3k"), (10_000, "10k"), (30_000, "30k"), (100_000, "100k"),
           (300_000, "300k")]  # fmt: skip

STYLE = """
  .bg { fill: #ffffff; }
  .title { fill: #191919; font: 600 17px system-ui, -apple-system, sans-serif; }
  .sub, .tick, .axis { fill: #666666; font: 12px system-ui, -apple-system, sans-serif; }
  .ptitle { fill: #191919; font: 600 13px system-ui, -apple-system, sans-serif; }
  .label { fill: #191919; font: 12px system-ui, -apple-system, sans-serif; }
  .label.hi { font-weight: 600; }
  .grid { stroke: #e6e6e6; stroke-width: 1; }
  .dot { fill: #8a8a8a; stroke: #ffffff; stroke-width: 2; }
  .dot.hi { fill: #257de0; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #0d1117; }
    .title, .ptitle, .label { fill: #efefef; }
    .sub, .tick, .axis { fill: #9c9c9c; }
    .grid { stroke: #2a2f36; }
    .dot { fill: #8a8a8a; stroke: #0d1117; }
    .dot.hi { fill: #338ced; }
  }
"""


def _x(x0: float, tokens: float) -> float:
    span = math.log10(X_MAX) - math.log10(X_MIN)
    return x0 + (math.log10(tokens) - math.log10(X_MIN)) / span * PANEL_W


def _y(quality: float) -> float:
    return TOP + PANEL_H - (quality - Y_MIN) / (Y_MAX - Y_MIN) * PANEL_H


def render() -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-labelledby="t d">',
        '<title id="t">Answer quality vs. input tokens on the answering model</title>',
        '<desc id="d">With the wald-4b router, auto is within 0.02 of always running the agent '
        "on EU law (0.96 vs 0.98 correct) and above it on HotpotQA (F1 0.86 vs 0.83), while "
        "the answering model reads 40% and 36% fewer input tokens. Putting the whole corpus "
        "in context reaches 1.00 and 0.84, at 14 to 23 times the agent's input tokens.</desc>",
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{W}" height="{H}"/>',
        '<text class="title" x="20" y="32">Answer quality vs. input tokens on the answering '
        "model</text>",
        '<text class="sub" x="20" y="54">Qwen 3.8 27B answers, plain index, mean per question, '
        "log scale. wald-4b runs on CPU, so its tokens are not counted.</text>",
    ]
    for i, (title, points) in enumerate(PANELS):
        x0 = LEFT + i * (PANEL_W + GAP)
        out.append(f'<text class="ptitle" x="{x0}" y="{TOP - 14}">{title}</text>')
        for q in (0.6, 0.7, 0.8, 0.9, 1.0):
            y = _y(q)
            out.append(f'<line class="grid" x1="{x0}" x2="{x0 + PANEL_W}" y1="{y}" y2="{y}"/>')
            out.append(
                f'<text class="tick" x="{x0 - 8}" y="{y + 4}" text-anchor="end">{q:.1f}</text>'
            )
        for t, name in X_TICKS:
            out.append(
                f'<text class="tick" x="{_x(x0, t):.1f}" y="{TOP + PANEL_H + 18}" '
                f'text-anchor="middle">{name}</text>'
            )
        out.append(
            f'<text class="axis" x="{x0 + PANEL_W / 2}" y="{TOP + PANEL_H + 38}" '
            'text-anchor="middle">input tokens per question, answering model</text>'
        )
        for label, tokens, quality, hi, (dx, dy, anchor) in points:
            cx, cy = _x(x0, tokens), _y(quality)
            cls = " hi" if hi else ""
            out.append(f'<circle class="dot{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="6"/>')
            out.append(
                f'<text class="label{cls}" x="{cx + dx:.1f}" y="{cy + dy:.1f}" '
                f'text-anchor="{anchor}">{label} {quality:.2f}</text>'
            )
    out.append(
        f'<text class="sub" x="20" y="{H - 30}">wald-4b threshold (0.4) chosen on these '
        "questions; one EU-law question is 0.02. Whole corpus: every answer right on EU law,</text>"
    )
    out.append(
        f'<text class="sub" x="20" y="{H - 12}">but a third of them make claims their own '
        "citations do not support (faithful 0.66). Details: docs/results.md</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/assets/results.svg")
    target.write_text(render(), encoding="utf-8")
    print(f"wrote {target}")
