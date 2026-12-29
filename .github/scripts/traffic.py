"""Merge GitHub's rolling page views by UTC date and draw the README chart."""

import argparse
import calendar
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from itertools import accumulate
from math import ceil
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


def chart(months):
    month = max(months)
    rows = months[month]
    first, last = rows[0][0], rows[-1][0]
    totals = list(accumulate(count for _, count in rows))
    step = max(1, ceil(totals[-1] / 4))
    height = 420 if len(months) > 1 else 224
    title = f"{calendar.month_name[month.month]} {month.year}"
    coverage = f"{first.day}–{last.day}" if first != last else str(first.day)
    period = f"{coverage} {calendar.month_abbr[month.month]} · UTC"
    if len(rows) != (last - first).days + 1:
        period = f"{len(rows)} days recorded · UTC"

    navy, slate, teal = "#102656", "#486382", "#048a82"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" width="1000" height="{height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title} · {totals[-1]:,} repository views</title>',
        f'<desc id="desc">Cumulative page views for {first} to {last} UTC. Only recorded days are included.</desc>',
        f'<rect width="1000" height="{height}" rx="16" fill="#f7fafc"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, value, size=16, color=slate, anchor="start", weight=400):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>')

    def line(x1, y1, x2, y2):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="#d5e2ee" stroke-width="1.25"/>')

    label(30, 51, title, 21, navy, weight=600)
    label(28, 119, f"{totals[-1]:,}", 48 if totals[-1] < 100000 else 35, teal, weight=700)
    label(30, 151, "Page views", 19, navy)
    label(30, 192, period)
    line(236, 26, 236, 198)
    label(320, 32, "Cumulative views", 18, navy, weight=600)
    left, right, bottom = 320, 958, 174
    for tick in range(5):
        y = bottom - 30 * tick
        line(left, y, right, y)
        label(left - 13, y + 5, f"{tick * step:,}", anchor="end")

    # Split the line at gaps. Missing dates are not zero-traffic days.
    span = (last - first).days
    points = []
    for (day, _), total in zip(rows, totals):
        x = left + (right - left) * (day - first).days / span if span else left
        y = bottom - 30 * total / step
        if points and (day - points[-1][0]).days > 1:
            points.append(None)
        points.append((day, x, y))
    previous = None
    for point in points:
        if point and previous:
            _, x, y = point
            _, px, py = previous
            svg.append(f'<path d="M{px:.1f} {py:.1f} L{x:.1f} {y:.1f}" stroke="{teal}" stroke-width="3.5" stroke-linecap="round"/>')
        if point:
            _, x, y = point
            r = 5 if point == points[-1] else 3
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{teal}"/>')
        previous = point
    ticks = min(5, span + 1)
    for i in range(ticks):
        offset = round(i * span / max(1, ticks - 1))
        day = first + timedelta(days=offset)
        x = left + (right - left) * offset / max(1, span)
        label(x, 203, f"{day.day} {calendar.month_abbr[day.month]}", anchor="middle")

    if len(months) > 1:
        line(30, 224, 970, 224)
        label(30, 260, "Monthly totals", 19, navy, weight=600)
        label(970, 260, "* Partial coverage", 16, slate, "end")
        recent = sorted(months)[-12:]
        counts = [sum(value for _, value in months[key]) for key in recent]
        pitch = 932 / len(recent)
        line(34, 370, 966, 370)
        for i, (key, count) in enumerate(zip(recent, counts)):
            x = 34 + (i + 0.5) * pitch
            h = 74 * count / max(1, max(counts))
            fill = teal if key == month else "#77a7d9"
            svg.append(f'<rect x="{x-18:.1f}" y="{370-h:.1f}" width="36" height="{h:.1f}" rx="4" fill="{fill}"/>')
            label(x, 360 - h, f"{count:,}", 16, navy, "middle")
            partial = len(months[key]) < calendar.monthrange(key.year, key.month)[1]
            name = f"{calendar.month_abbr[key.month]} {key.year % 100:02}" + ("*" if partial else "")
            label(x, 397, name, anchor="middle")
    return "\n".join(svg + ["</g>", "</svg>", ""])


def update(source, archive, today):
    days = merge(archive / "daily.csv", json.loads(source.read_text(encoding="utf-8")), today)
    months = defaultdict(list)
    for day, (count, _) in days.items():
        months[day.replace(day=1)].append((day, count))
    # A visitor can return on multiple days. Only page views are additive.
    summary = [(month.strftime("%Y-%m"), sum(v for _, v in rows), len(rows),
                calendar.monthrange(month.year, month.month)[1]) for month, rows in months.items()]
    archive.mkdir(parents=True, exist_ok=True)
    write_csv(archive / "daily.csv", ["date", "views", "daily_uniques"],
              ((day, *counts) for day, counts in days.items()))
    write_csv(archive / "monthly.csv", ["month", "views", "days_recorded", "days_in_month"], summary)
    (archive / "views.svg").write_text(chart(months), encoding="utf-8")
    print(f"Archived {len(days)} days through {max(days)} UTC")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON from the GitHub traffic/views endpoint")
    parser.add_argument("archive", type=Path, help="Checkout of the traffic branch")
    args = parser.parse_args()
    update(args.source, args.archive, datetime.now(timezone.utc).date())
