"""Parse the probe's TSV (stdout): `<plot title>\t<signal>\t<v0>\t<v1>...`."""
import math
import re


def _f(tok):
    try:
        return float(tok)
    except ValueError:
        t = tok.strip().lower()
        if t in ("nan", "-nan"):
            return math.nan
        if t in ("inf", "+inf", "infinity"):
            return math.inf
        if t in ("-inf", "-infinity"):
            return -math.inf
        return math.nan


def parse_probe(path, max_bytes=600_000_000):
    """Return list of plots in emission order: dict(title, base, sub, data{signal:list}).
    A new plot starts whenever the axis signal `x` is seen for a title."""
    plots, cur = [], {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        total = 0
        for line in fh:
            total += len(line)
            if total > max_bytes:
                raise ValueError("probe output too large")
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            title, sig = parts[0], parts[1].strip().lower()
            vals = [_f(t) for t in parts[2:]]
            if sig == "x" or title not in cur:
                base, _, sub = title.partition(" · ")
                p = dict(title=title, base=base.strip(), sub=sub.strip(), data={})
                plots.append(p)
                cur[title] = p
            cur[title]["data"][sig] = vals
    return plots
