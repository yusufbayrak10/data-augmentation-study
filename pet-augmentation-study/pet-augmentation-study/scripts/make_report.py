"""Render report/report.md -> report/report.html -> report/report.pdf via Edge."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
EDGE_CANDIDATES = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


def build_html() -> Path:
    md_path = REPORT / "report.md"
    if not md_path.exists():
        raise SystemExit(f"missing {md_path}")
    text = md_path.read_text(encoding="utf-8")
    leftover = re.findall(r"\{\{[^}]+\}\}", text)
    if leftover:
        raise SystemExit(f"unresolved placeholders: {sorted(set(leftover))}")
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "toc", "sane_lists"]
    )
    refs = re.findall(r'<img[^>]+src="([^"]+)"', body)
    missing = [r for r in refs if not (REPORT / r).exists()]
    if missing:
        raise SystemExit(f"report references missing images: {sorted(set(missing))}")
    css = (REPORT / "style.css").read_text(encoding="utf-8")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Finding the Right Amount of Data Augmentation</title>
<style>{css}</style></head>
<body>{body}</body></html>"""
    out = REPORT / "report.html"
    out.write_text(html, encoding="utf-8")
    return out


def build_pdf(html_path: Path) -> Path:
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        raise SystemExit("Microsoft Edge not found; open report.html and print to PDF")
    pdf_path = (REPORT / "report.pdf").resolve()
    subprocess.run(
        [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--disable-extensions",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        timeout=180,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        raise SystemExit(f"PDF looks wrong: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    return pdf_path


def main() -> None:
    try:
        import fill_report

        fill_report.main()
    except ModuleNotFoundError:
        pass
    html = build_html()
    print(f"wrote {html} ({html.stat().st_size / 1024:.0f} kB)")
    pdf = build_pdf(html)
    print(f"wrote {pdf} ({pdf.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    sys.exit(main())
