"""The one plot palette: every chart and animation in scripts/ and mojito/sim/gait_plots.py takes its colours from here.

Series colours in order of use: BLUE, ORANGE, AQUA, PURPLE (also the leg colours FL, FR, RL, RR). Text in neutral ink,
one y-axis per chart (CLAUDE.md). Plain constants: importing this needs neither NumPy nor Matplotlib.
"""
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1fa6a0"
PURPLE = "#8a5cc2"
INK = "#333333"   # text, axis labels and reference lines in the physics plots
GREY = "#9a9a9a"  # secondary reference marks

# Line plots must read in black and white: each line gets its own marker and, where it helps, a dashed or dotted line
# (CLAUDE.md), and the legend shows both. In order of use, the same set as site/assets/charts.js (circle, triangle,
# square, diamond, downward triangle; solid, dashed, dotted, dash-dot). Matplotlib marker and linestyle codes.
MARKERS = ("o", "^", "s", "D", "v")
LINE_STYLES = ("-", "--", ":", "-.")


def line_look(index: int, points: int = 0, count: int = 1) -> dict:
    """Matplotlib keywords that set line `index` of a plot apart in black and white: its own marker and, past the five
    markers, a dashed, dotted or dash-dot line. A dense line (`points` above 24) carries about 8 markers, staggered between
    the `count` lines of the plot so that markers of lines on top of each other do not hide one another."""
    look = {"marker": MARKERS[index % len(MARKERS)], "linestyle": LINE_STYLES[(index // len(MARKERS)) % len(LINE_STYLES)]}
    if points > 24:
        every = -(-points // 8)
        look["markevery"] = (round(every * (index + 0.5) / count) % every, every)
    return look

# The panel style of the learning and body plots (scripts/learning/evaluate.py, scripts/body/make_body_demos.py, make_demo.py).
TITLE_INK = "#0b0b0b"
LABEL_INK = "#52514e"
MUTED = "#898781"
SURFACE = "#fcfcfb"
GRID = "#e6e5e0"


def panel_style(font_size: float, title_size: float, line_width: float) -> dict:
    """Matplotlib rcParams for the panel style: light surface, no top or right spine, a light grid, titles on the left."""
    return {
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": font_size,
        "axes.edgecolor": GRID, "axes.labelcolor": LABEL_INK, "text.color": TITLE_INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": LABEL_INK, "ytick.labelcolor": LABEL_INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": title_size, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "lines.linewidth": line_width,
    }
