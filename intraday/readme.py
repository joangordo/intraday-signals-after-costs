"""Rebuild the README results sections from the last full runs, without recomputing.

python -m intraday.readme
"""
from .config import ROOT
from .report import README_END, README_START, inject_readme

SECTIONS = [("reports", README_START, README_END),
            ("reports/flex", "<!-- FLEX:START -->", "<!-- FLEX:END -->"),
            ("reports/cross", "<!-- CROSS:START -->", "<!-- CROSS:END -->")]


def main():
    for folder, start, end in SECTIONS:
        path = ROOT / folder / "results.md"
        if not path.exists():
            print(f"{folder}: no results.md yet, section left as it is")
            continue
        text = path.read_text(encoding="utf-8").replace("](figures/", f"]({folder}/figures/")
        print(f"{folder}: {'section updated' if inject_readme(text, start, end) else 'markers not found in README.md'}")


if __name__ == "__main__":
    main()
