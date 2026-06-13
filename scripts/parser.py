from pathlib import Path
from liteparse import LiteParse

parser = LiteParse()

source_dir = Path("./data/sources")

for pdf_file in source_dir.rglob("*.pdf"):
    try:
        result = parser.parse(str(pdf_file))

        md_file = pdf_file.with_suffix(".md")
        md_file.write_text(result.text, encoding="utf-8")

        print(f"✓ Converted: {pdf_file} -> {md_file}")

    except Exception as e:
        print(f"✗ Failed: {pdf_file} ({e})")