"""Bundle the report for Overleaf (or any LaTeX install) as a single zip.

Writes reports/report_bundle.zip with main.tex and references.bib at the top level, plus
sections/, tables/, the figures the sections include and neurips_2026.sty, in the layout
main.tex expects, so the zip compiles as a new Overleaf project on its own.

    python scripts/bundle_report.py
"""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"


def figures_used(tex_files):
    names = set()
    for path in tex_files:
        for match in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", path.read_text()):
            names.add(match)
    return sorted(names)


def main():
    out = REPORT / "report_bundle.zip"
    tex = [REPORT / "main.tex"] + sorted((REPORT / "sections").glob("*.tex"))
    tables = sorted((REPORT / "tables").glob("*.tex"))
    missing = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(REPORT / "main.tex", "main.tex")
        bundle.write(REPORT / "references.bib", "references.bib")
        bundle.write(REPORT / "neurips_2026.sty", "neurips_2026.sty")
        for path in tex[1:]:
            bundle.write(path, f"sections/{path.name}")
        for path in tables:
            bundle.write(path, f"tables/{path.name}")
        for name in figures_used(tex):
            source = ROOT / name
            if source.exists():
                bundle.write(source, name)
            else:
                missing.append(name)
    print(f"Wrote {out.relative_to(ROOT)}")
    if missing:
        print("Missing figures: " + ", ".join(missing), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
