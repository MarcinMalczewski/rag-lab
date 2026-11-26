"""All CLI colors and score ranges. Edit here only.

Colors are Rich styles: names ("green"), hex values ("#ff8800") or
combinations ("bold cyan").
"""

# Score ranges as (minimum value, style), highest first, ending at 0.0.
# A value gets the style of the first range whose minimum it reaches.
ScoreBands = tuple[tuple[float, str], ...]

DEFAULT_SCORE_BANDS: ScoreBands = (
    (0.80, "green"),
    (0.50, "yellow"),
    (0.00, "red"),
)

# Own ranges per metric: recall, hit_rate, mrr, ndcg. Others use the default.
# Example, green recall from 0.6:
#     "recall": ((0.60, "green"), (0.40, "yellow"), (0.00, "red")),
SCORE_BANDS: dict[str, ScoreBands] = {}

# Metrics shown muted, without ranges (low values are expected).
UNRATED_METRICS: tuple[str, ...] = ("precision",)

STYLES: dict[str, str] = {
    "title": "bold cyan",
    "border": "cyan",
    "success": "green",
    "warning": "yellow",
    "error": "red",
    "progress": "magenta",
    "muted": "dim",
}


def score_style(metric: str, value: float) -> str:
    """Return the style for a metric value.

    >>> score_style("precision", 0.1)
    'dim'
    >>> score_style("recall", 1.0)
    'green'
    """
    if metric in UNRATED_METRICS:
        return STYLES["muted"]
    bands = SCORE_BANDS.get(metric, DEFAULT_SCORE_BANDS)
    return next((style for minimum, style in bands if value >= minimum), bands[-1][1])
