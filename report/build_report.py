"""Build report/BTP_Report_23CS01041.pdf with exact unnumbered Title, Roman i-v Front Matter, and Arabic 1..N Body."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pypdf import PdfReader, PdfWriter

REPORT_DIR = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
HTML_PATH = REPORT_DIR / "report.html"
TMP_DIR = REPORT_DIR / "_tmp"
TMP_DIR.mkdir(exist_ok=True)


def render_html_to_pdf(html_file: Path, pdf_file: Path) -> None:
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_file}",
        html_file.as_uri(),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    src = HTML_PATH.read_text(encoding="utf-8")
    head_match = re.search(r"(<head>.*?</head>)", src, flags=re.S)
    assert head_match
    head_html = head_match.group(1)

    title_sec = re.search(r'(<section class="title-page">.*?</section>)', src, flags=re.S)
    front_secs = re.findall(r'(<section class="front-section">.*?</section>)', src, flags=re.S)
    body_secs = re.findall(r'(<section class="chapter.*?">.*?</section>)', src, flags=re.S)
    assert title_sec and front_secs and body_secs

    # Fix relative asset paths for _tmp/
    def wrap_doc(sections: list[str], extra_page_css: str) -> str:
        joined = "\n".join(sections)
        joined = joined.replace('src="../', 'src="../../').replace('src="assets/', 'src="../assets/')
        style_patched = head_html.replace(
            "</style>",
            f"\n{extra_page_css}\n</style>",
        )
        return f"<!DOCTYPE html><html lang='en'>{style_patched}<body>{joined}</body></html>"

    # 1. Title (no page number)
    title_html = TMP_DIR / "01_title.html"
    title_pdf = TMP_DIR / "01_title.pdf"
    title_html.write_text(
        wrap_doc([title_sec.group(1)], "@page { @bottom-center { content: none; } }"),
        encoding="utf-8",
    )
    render_html_to_pdf(title_html, title_pdf)

    # 2. Body first so we can verify exact page numbers!
    body_html = TMP_DIR / "03_body.html"
    body_pdf = TMP_DIR / "03_body.pdf"
    body_html.write_text(
        wrap_doc(
            body_secs,
            "@page { @bottom-center { content: counter(page); font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; } }",
        ),
        encoding="utf-8",
    )
    render_html_to_pdf(body_html, body_pdf)

    # Print exact page mapping from body_pdf
    reader_body = PdfReader(str(body_pdf))
    print(f"Body pages: {len(reader_body.pages)}")
    targets = [
        "1.1  Motivation",
        "1.2  Routing Game",
        "1.3  Semester 1 Phases",
        "Table 1.1",
        "Chapter 2",
        "2.1  Dual Graph",
        "2.2  Edge Latency",
        "Table 2.1",
        "Chapter 3",
        "3.1  MAPF Baselines",
        "3.2  Best-Response",
        "3.3  Complexity",
        "Chapter 4",
        "4.1  Classical",
        "Figure 4.1",
        "4.2  Warehouse Potential",
        "Figure 4.2",
        "Figure 4.3",
        "4.3  Time-Expanded",
        "Figure 4.4",
        "Table 4.1",
        "Chapter 5",
        "Bibliography",
    ]
    for p_idx, page in enumerate(reader_body.pages, start=1):
        txt = " ".join((page.extract_text() or "").split())
        hits = [t for t in targets if t in txt]
        print(f"  Body Page {p_idx}: {hits}")

    # 3. Front matter (Roman i..v)
    front_html = TMP_DIR / "02_front.html"
    front_pdf = TMP_DIR / "02_front.pdf"
    front_html.write_text(
        wrap_doc(
            front_secs,
            "@page { @bottom-center { content: counter(page, lower-roman); font-family: 'Times New Roman', Times, serif; font-size: 10.5pt; } }",
        ),
        encoding="utf-8",
    )
    render_html_to_pdf(front_html, front_pdf)

    # 4. Merge
    writer = PdfWriter()
    for part in (title_pdf, front_pdf, body_pdf):
        r = PdfReader(str(part))
        for page in r.pages:
            writer.add_page(page)
    out_pdf = REPORT_DIR / "BTP_Report_23CS01041.pdf"
    with out_pdf.open("wb") as f:
        writer.write(f)
    print(f"Merged total pages: {len(writer.pages)} -> {out_pdf}")


if __name__ == "__main__":
    main()
