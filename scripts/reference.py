"""Check reference/1 sources and render Unix manual pages with Pandoc."""
import argparse
import re
import subprocess
import tomllib
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "docs/reference"
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def read_page(path, profile):
    source = path.read_text(encoding="utf-8")
    header, end, body = source[4:].partition("\n+++\n")
    if not source.startswith("+++\n") or not end or not SLUG.fullmatch(path.stem):
        raise ValueError("expected a lowercase slug and a +++ header")
    meta = tomllib.loads(header)
    section = profile["categories"][meta["category"]]
    if type(section) is not int or not 1 <= section <= 9:
        raise ValueError("manual section must be 1 through 9")
    for key in ("summary", "status"):
        value = meta.get(key, "" if key == "summary" else "unspecified")
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError(f"expected one line for {key}")
    links = meta.get("see_also", [])
    if not isinstance(links, list) or not all(isinstance(x, str) for x in links):
        raise ValueError("see_also must list topic names")
    if path.stem in links or len(set(links)) != len(links):
        raise ValueError("self reference or duplicate link")

    headings = []
    rendered = []
    fenced = False
    content = False
    for line in body.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            if headings and not content:
                raise ValueError(f"empty {headings[-1]}")
            headings.append(line[3:].strip())
            content = False
            line = "# " + headings[-1].upper()
        elif not fenced and line.startswith("# "):
            raise ValueError("use ## for sections")
        elif line.strip():
            if not headings:
                raise ValueError("content before first section")
            content = True
        rendered.append(line)
    if fenced or not content:
        raise ValueError("unclosed fence or missing final content")
    if headings != [h for h in profile["sections"] if h in headings]:
        raise ValueError(f"unknown, repeated or disordered section in {headings}")
    missing = set(profile["required"]) - set(headings)
    if missing:
        raise ValueError(f"missing {sorted(missing)}")
    return section, meta, "\n".join(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, help="write manN directories")
    parser.add_argument("--new", nargs=2, metavar=("CATEGORY", "NAME"))
    args = parser.parse_args()
    profile = tomllib.loads((args.root / "profile.toml").read_text(encoding="utf-8"))
    prefix = profile["prefix"]
    if profile["profile"] != "reference/1" or not SLUG.fullmatch(prefix):
        parser.error("unsupported profile or invalid prefix")
    if args.new:
        category, name = args.new
        if not SLUG.fullmatch(name) or not SLUG.fullmatch(category) or category not in profile["categories"]:
            parser.error("choose a configured category and a lowercase topic slug")
        path = args.root / f"{name}.md"
        with path.open("x", encoding="utf-8") as page:
            page.write(f'+++\ncategory = "{category}"\nsummary = ""\nsee_also = []\n+++\n')
            for heading in profile["required"]:
                page.write(f"\n## {heading}\n")
        print(path)
        return

    pages = {}
    for path in sorted(args.root.glob("*.md")):
        try:
            pages[path.stem] = read_page(path, profile)
        except (KeyError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
    if not pages:
        parser.error("no reference pages")
    for name, (_, meta, _) in pages.items():
        missing = set(meta.get("see_also", [])) - pages.keys()
        if missing:
            parser.error(f"{name}: unknown topics {sorted(missing)}")
    print(f"Checked {len(pages)} pages")
    if not args.out:
        return

    for name, (section, meta, body) in pages.items():
        topic = f"{prefix}-{name}"
        source = f"% {topic.upper()}({section})\n\n# NAME\n\n{topic} - {meta['summary']}\n\n"
        if "status" in meta:
            source += f"**{meta['status'].capitalize()}**\n\n"
        source += body
        if links := meta.get("see_also"):
            source += "\n\n# SEE ALSO\n\n" + ", ".join(
                f"**{prefix}-{link}**({pages[link][0]})" for link in links
            )
        dest = args.out / f"man{section}" / f"{topic}.{section}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["pandoc", "-f", "markdown-raw_tex-raw_html", "-t", "man", "-s",
             "--metadata", f"manual={profile['project']}", "-o", str(dest)],
            input=source + "\n", encoding="utf-8", check=True, timeout=30,
        )
        print(dest)


if __name__ == "__main__":
    main()
