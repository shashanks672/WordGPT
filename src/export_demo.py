"""Build a self-contained, offline HTML demo with only the Python standard library."""

import argparse
from pathlib import Path


def build():
    root = Path(__file__).resolve().parents[1] / "web"
    html = (root / "index.html").read_text(encoding="utf-8")
    css = (root / "style.css").read_text(encoding="utf-8")
    html = html.replace('<html lang="en">', '<html lang="en" data-offline>')
    html = html.replace('<link rel="stylesheet" href="style.css" />', f"<style>{css}</style>")
    scripts = []
    for filename in ("weights.js", "engine.js", "app.js"):
        html = html.replace(f'<script defer src="{filename}"></script>', "")
        code = (root / filename).read_text(encoding="utf-8")
        scripts.append("<script>\n" + code.replace("</script", r"<\/script") + "\n</script>")
    if "<script defer src=" in html or '<link rel="stylesheet"' in html or "<style>" not in html:
        raise ValueError("Expected inline styles and scripts. Check the markup in web/index.html.")
    return html.replace("</body>", "\n".join(scripts) + "\n</body>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, default=Path("WordGPT-Playground.html"))
    args = parser.parse_args()
    args.output.write_text(build(), encoding="utf-8")
    print(args.output)
