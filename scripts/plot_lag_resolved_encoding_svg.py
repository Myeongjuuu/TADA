#!/usr/bin/env python3
"""Render saved lag-resolved encoding curves as SVG."""

from __future__ import annotations

import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "lag_resolved_semantic_encoding" / "aggregate.json"
OUTPUT = ROOT / "results" / "figures" / "lag_resolved_semantic_encoding.svg"


def points(xs, ys, xmap, ymap):
    return " ".join(f"{xmap(x):.2f},{ymap(y):.2f}" for x, y in zip(xs, ys))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RESULTS.parent)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = json.loads((args.results_dir / 'aggregate.json').read_text(encoding="utf-8"))
    lags = report["lag_center_ms"]
    curves = report["subject_encoding_r"]
    mean = report["mean_encoding_r"]
    sem = report["sem_encoding_r"]

    width, height = 760, 610
    left, right, top, bottom = 84, 24, 130, 78
    pw, ph = width - left - right, height - top - bottom
    xmin, xmax = -950, 950
    ymin, ymax = 0.0, 0.28
    xmap = lambda x: left + (x - xmin) / (xmax - xmin) * pw
    ymap = lambda y: top + (ymax - y) / (ymax - ymin) * ph
    base = height - bottom

    out = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<style>
  text {{ font-family: Arial, Helvetica, sans-serif; fill: #202020; font-size: 17px; }}
  .axis {{ stroke: #222; stroke-width: 1.5; }}
  .grid {{ stroke: #e2e5e9; stroke-width: 1; }}
  .label {{ font-size: 19px; }}
</style>
<rect width="100%" height="100%" fill="white"/>''']

    # Response windows used by the decoders.
    windows = [("Long", -600, 900, "#8B5BA6"), ("Medium", -162.5, 462.5, "#248D9A"),
               ("Short", 25, 275, "#D57735")]
    for row, (label, lo, hi, color) in enumerate(windows):
        yy = 28 + row * 31
        out.append(f'<rect x="{xmap(lo):.2f}" y="{yy-5}" width="{xmap(hi)-xmap(lo):.2f}" height="10" fill="{color}"/>')
        out.append(f'<text x="{xmap(lo)-12:.2f}" y="{yy+6}" text-anchor="end" style="fill:{color}">{label}</text>')

    for v in [0.05, 0.10, 0.15, 0.20, 0.25]:
        out.append(f'<line x1="{left}" y1="{ymap(v):.2f}" x2="{width-right}" y2="{ymap(v):.2f}" class="grid"/>')
    for v in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]:
        out.append(f'<text x="{left-11}" y="{ymap(v)+6:.2f}" text-anchor="end">{v:.2f}</text>')
    out.append(f'<line x1="{xmap(0):.2f}" y1="{top}" x2="{xmap(0):.2f}" y2="{base}" stroke="#666" stroke-width="1.5" stroke-dasharray="6 5"/>')

    # Mean and SEM over participants, with every participant curve.
    upper = points(lags, [m + e for m, e in zip(mean, sem)], xmap, ymap)
    lower = points(lags[::-1], [m - e for m, e in zip(mean[::-1], sem[::-1])], xmap, ymap)
    out.append(f'<polygon points="{upper} {lower}" fill="#7896B0" opacity="0.28"/>')
    colors = ["#4477AA", "#EE7733", "#228833", "#CC6677", "#AA4499", "#66AABB", "#AA8833", "#7777BB"]
    for index, curve in enumerate(curves):
        out.append(f'<polyline points="{points(lags, curve, xmap, ymap)}" fill="none" stroke="{colors[index % len(colors)]}" stroke-width="1.8" stroke-linejoin="round" opacity="0.68"/>')
    out.append(f'<polyline points="{points(lags, mean, xmap, ymap)}" fill="none" stroke="#163B50" stroke-width="4.5" stroke-linejoin="round"/>')
    out.append(f'<text x="{left+18}" y="{base-18}" style="fill:#163B50">Mean ± SEM; n = {len(curves)}</text>')

    out.append(f'<line x1="{left}" y1="{base}" x2="{width-right}" y2="{base}" class="axis"/>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{base}" class="axis"/>')
    for v in [-900, -600, -300, 0, 300, 600, 900]:
        out.append(f'<line x1="{xmap(v):.2f}" y1="{base}" x2="{xmap(v):.2f}" y2="{base+7}" class="axis"/>')
        out.append(f'<text x="{xmap(v):.2f}" y="{base+27}" text-anchor="middle">{"−" if v < 0 else ""}{abs(v)}</text>')
    out.append(f'<text x="{left+pw/2:.2f}" y="{height-16}" text-anchor="middle" class="label">Lag from word onset (ms)</text>')
    out.append(f'<text x="22" y="{top+ph/2:.2f}" text-anchor="middle" class="label" transform="rotate(-90 22 {top+ph/2:.2f})">Encoding correlation (r)</text>')
    out.append('</svg>')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
