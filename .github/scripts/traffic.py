"""Archive GitHub traffic by UTC date and plot cumulative visitor-days."""

import argparse
import base64
import calendar
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from itertools import accumulate
from math import copysign, floor, log10
from pathlib import Path


def merge(path, payload, today):
    days = {}
    if path.exists():
        with path.open(encoding="utf-8") as source:
            for row in csv.DictReader(source):
                days[date.fromisoformat(row["date"])] = int(row["views"]), int(row["daily_uniques"])

    # GitHub can revise recent dates. Replace overlapping rows instead of adding them.
    if not payload["views"]:
        raise ValueError("No traffic data returned")
    for row in payload["views"]:
        day = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc).date()
        count, unique = row["count"], row["uniques"]
        if not 0 <= unique <= count:
            raise ValueError(f"Invalid traffic counts for {day}")
        if day < today:
            days[day] = count, unique
    if not days:
        raise ValueError("No complete UTC days available")
    return dict(sorted(days.items()))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def monotone(points):
    """Interpolate a run of daily samples with Steffen's monotone cubic."""
    if len(points) == 2:
        (x, y), (x1, y1) = points
        return f"M{x:.2f},{y:.2f} L{x1:.2f},{y1:.2f}"
    slopes = [(y1 - y0) / (x1 - x0)
              for (x0, y0), (x1, y1) in zip(points, points[1:])]
    # These are equally spaced daily samples. A plateau has zero slope.
    tangents = [0.0]
    for a, b in zip(slopes, slopes[1:]):
        tangent = copysign(min(2 * abs(a), 2 * abs(b), abs(a + b) / 2), a)
        tangents.append(tangent if a * b > 0 else 0.0)
    tangents.append(0.0)
    tangents[0] = (3 * slopes[0] - tangents[1]) / 2
    tangents[-1] = (3 * slopes[-1] - tangents[-2]) / 2
    path = [f"M{points[0][0]:.2f},{points[0][1]:.2f}"]
    for i, ((x, y), (end_x, end_y)) in enumerate(zip(points, points[1:])):
        dx = (end_x - x) / 3
        path.append(f"C{x+dx:.2f},{y+dx*tangents[i]:.2f} "
                    f"{end_x-dx:.2f},{end_y-dx*tangents[i+1]:.2f} {end_x:.2f},{end_y:.2f}")
    return " ".join(path)


def chart(days):
    """Accumulate daily unique visitors across the entire archive."""
    dates = sorted(days)
    first, last = dates[0], dates[-1]
    # A person visiting on two UTC days contributes two visitor-days.
    totals = list(accumulate(days[day][1] for day in dates))
    period = f"Since {calendar.month_abbr[first.month]} {first.day}, {first.year}"
    font = (Path(__file__).parent / "fonts/xkcd.woff").read_bytes()
    encoded_font = base64.b64encode(font).decode("ascii")
    width, height = 800, 800 * 2 / 3
    left, right, top, bottom = 70, width - 30, 60, height - 50
    baseline = bottom - 12  # Keep zero counts visible above the horizontal axis.
    color = "#dd4528"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.3f}" viewBox="0 0 {width} {height:.3f}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Unique visitors · {totals[-1]:,} visitor-days since {first}</title>',
        f'<desc id="desc">Daily unique visitors to UR-Free/ColBERT-PPI accumulated from {first} to {last}. '
        'Each visitor counts once per UTC day. Gaps indicate missing data.</desc>',
        '<metadata>Chart settings inspired by Star History (MIT). xkcd Script © ipython/xkcd-font contributors, https://github.com/ipython/xkcd-font · CC BY-NC 3.0 https://creativecommons.org/licenses/by-nc/3.0/</metadata>',
        '<defs>',
        f'<style>@font-face{{font-family:xkcd;src:url(data:application/font-woff;charset=utf-8;base64,{encoded_font}) format("woff")}}text{{font-family:xkcd,cursive;font-size:16px}}</style>',
        '<filter id="xkcdify" filterUnits="userSpaceOnUse" x="-5" y="-5" width="100%" height="100%">',
        '<feTurbulence type="fractalNoise" baseFrequency="0.05" result="noise"/>',
        '<feDisplacementMap in="SourceGraphic" in2="noise" scale="5" xChannelSelector="R" yChannelSelector="G"/>',
        '</filter></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, value, size=16, anchor="middle", style=""):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" style="font-size:{size}px;{style}">{value}</text>')

    def ink(path, stroke="black", weight=3):
        svg.append(f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="{weight}" filter="url(#xkcdify)"/>')

    ink("M332 18 a4.5 4.5 0 1 1 -9 0 a4.5 4.5 0 1 1 9 0 "
        "M319 32 C319 22 336 22 336 32 M335 14 C342 13 343 22 336 22 "
        "M337 25 Q344 25 344 32", "#009955", 2.2)
    text(417, 30, "Unique visitors", 20, style="font-weight:bold")
    text(400, height - 10, "Date (UTC)", 17)
    text(767, height - 10, period, 16, "end", "fill:#666")
    svg.append(f'<text text-anchor="middle" transform="translate(25 {height/2:.2f}) rotate(-90)" style="font-size:17px">Cumulative visitor-days</text>')

    # Reserve room for the legend if an early plateau reaches the top left.
    span = (last - first).days
    maximum = max(1, totals[-1])
    if span and any((day - first).days / span < 0.3 and total >= 0.90 * maximum
                    for day, total in zip(dates, totals)):
        maximum *= 1.13

    def ypos(total):
        return baseline - (baseline - top) * total / maximum

    def xpos(day):
        if not span:
            return (left + right) / 2
        return left + (right - left) * (day - first).days / span

    ink(f"M{left} {top} V{bottom:.2f} H{right}")
    step = max(1, tick_step(maximum / 5))
    for tick in range(0, int(maximum) + 1, step):
        text(left - 7, ypos(tick) + 5, f"{tick:,}" if tick < 1000 else f"{tick/1000:g}K", 16, "end")
    ticks = min(5, span + 1)
    for i in range(ticks):
        day = first + timedelta(days=round(i * span / max(1, ticks - 1)))
        month = calendar.month_abbr[day.month]
        label = f"{month} {day.day}" if span < 180 else f"{month} '{day.year % 100:02d}"
        text(xpos(day), bottom + 18, label)

    # Break the curve at missing dates instead of filling them with zeros.
    runs = [[]]
    previous = first
    for day, total in zip(dates, totals):
        if day - previous > timedelta(days=1):
            runs.append([])
        runs[-1].append((xpos(day), ypos(total)))
        previous = day
    for run in runs:
        if len(run) > 1:
            ink(monotone(run), color)
        if len(run) == 1 or run is runs[-1]:
            x, y = run[-1]
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>')
    svg.append('<g filter="url(#xkcdify)"><rect x="78" y="65" width="193" height="32" rx="5" fill="white" fill-opacity=".85" stroke="black" stroke-width="2"/>'
               f'<rect x="85" y="77" width="8" height="8" rx="2" fill="{color}"/></g>')
    text(99, 85, "UR-Free/ColBERT-PPI", 15, "start")
    return "\n".join(svg + ["</svg>", ""])


def tick_step(value):
    """Round a linear tick interval to the nearest 1, 2, 5 or 10."""
    power = 10 ** floor(log10(value))
    return int(power * min((1, 2, 5, 10), key=lambda v: abs(log10(power * v / value))))


def update(source, archive, today):
    days = merge(archive / "daily.csv", json.loads(source.read_text(encoding="utf-8")), today)
    months = defaultdict(list)
    for day, (count, _) in days.items():
        months[day.replace(day=1)].append(count)
    # Keep the page-view archive independent of the README metric.
    summary = [(month.strftime("%Y-%m"), sum(counts), len(counts),
                calendar.monthrange(month.year, month.month)[1]) for month, counts in months.items()]
    archive.mkdir(parents=True, exist_ok=True)
    write_csv(archive / "daily.csv", ["date", "views", "daily_uniques"],
              ((day, *counts) for day, counts in days.items()))
    write_csv(archive / "monthly.csv", ["month", "views", "days_recorded", "days_in_month"], summary)
    (archive / "views.svg").write_text(chart(days), encoding="utf-8")
    print(f"Archived {len(days)} days through {max(days)} UTC")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON from the GitHub traffic/views endpoint")
    parser.add_argument("archive", type=Path, help="Checkout of the traffic branch")
    args = parser.parse_args()
    update(args.source, args.archive, datetime.now(timezone.utc).date())
