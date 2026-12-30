"""Draw one example of each decision type as an exact pixel heat map."""
import argparse
import csv
from pathlib import Path

from sklearn.datasets import load_digits


def draw(records):
    digits = load_digits().images
    examples = [
        ("Correct prediction", "accept", True, "#006953"),
        ("Error sent to review", "review", False, "#8F4B00"),
        ("Error accepted", "accept", False, "#B33338"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 322" width="900" height="322">',
        '<title>Examples from the test split, using the first matching row for each outcome</title>',
        '<rect width="900" height="322" fill="#f4f7fb"/>',
        '<g text-anchor="middle" font-family="DejaVu Sans, sans-serif" fill="#142f42">',
    ]
    for column, (heading, decision, correct, color) in enumerate(examples):
        x = 150 + column * 300
        svg.append(f'<text x="{x}" y="35" fill="{color}" font-size="18" font-weight="bold">{heading}</text>')
        row = next((r for r in records if r["decision"] == decision
                    and (r["actual"] == r["predicted"]) == correct), None)
        if row is None:
            svg.append(f'<text x="{x}" y="150">No matching case</text>')
            continue
        index = int(row["dataset_index"])
        for i, pixels in enumerate(digits[index]):
            for j, value in enumerate(pixels):
                ratio = value / 16
                rgb = tuple(round(a + ratio * (b - a)) for a, b in zip((16, 40, 60), (107, 242, 193)))
                fill = "#%02x%02x%02x" % rgb
                svg.append(f'<rect x="{x - 80 + 20*j}" y="{57 + 20*i}" width="20" height="20" fill="{fill}"/>')
        caption = f'Actual {int(row["actual"])}   /   Predicted {int(row["predicted"])}'
        score = float(row["confidence"])
        svg.append(f'<text x="{x}" y="250" font-size="18" font-weight="bold">{caption}</text>')
        svg.append(f'<text x="{x}" y="279" font-size="15" fill="#405568">Score {score:.1%} · Sample {index}</text>')
    svg.append('</g></svg>')
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    path = parser.parse_args().directory
    with (path / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        chart = draw(list(csv.DictReader(stream)))
    (path / "examples.svg").write_text(chart, encoding="utf-8")
