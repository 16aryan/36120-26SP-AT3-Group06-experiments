"""Make a Student D working copy of the official Group 06 DOCX template."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT.parent / "36120-26SP-AT3-project_report.docx"
SOURCE = ROOT / "reports/Student_D_TOR_Report.md"
OUTPUT = ROOT.parent / "deliverables/36120-26SP-AT3-Group06-report-StudentD-working.docx"


def sections(markdown: str) -> dict[str, list[str]]:
    result, name = {}, None
    for block in re.split(r"\n\s*\n", markdown):
        if block.startswith("## "):
            name = block[3:].strip()
            result[name] = []
        elif name and block.strip():
            plain = re.sub(r"`([^`]+)`", r"\1", block.strip())
            result[name].append(re.sub(r"\*([^*]+)\*", r"\1", plain))
    return result


def fill_slots(original_paragraphs, slots: list[int], paragraphs: list[str]):
    for index, content in zip(slots, paragraphs):
        target = original_paragraphs[index]
        target.text = content
        target.style = "normal"
    for index in slots[len(paragraphs):]:
        element = original_paragraphs[index]._element
        element.getparent().remove(element)


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(TEMPLATE)
    doc = Document(TEMPLATE)
    original_paragraphs = list(doc.paragraphs)
    content = sections(SOURCE.read_text(encoding="utf-8"))
    by_section = {
        "Target Variable": [120, 121, 122],
        "Data Preparation": [125, 126, 127, 128],
        "Modeling": [131, 132, 133],
        "Evaluation": [136, 137, 138, 139],
        "Business Impact and Benefits": [142, 143, 144, 145],
    }
    for name, slots in by_section.items():
        fill_slots(original_paragraphs, slots, content[name])
    original_paragraphs[4].text = "Group 06"
    row = doc.tables[0].rows[4]
    for cell, value in zip(row.cells, ["Fu", "Kang", "24998534", "Student D", "powerstKK",
                                       "https://github.com/powerstKK/36120-26SP-AT3-Group06-StudentD-24998534-api",
                                       "N/A"]):
        cell.text = value
    # Only Student D's own contribution is known; other members' work remains their responsibility.
    original_paragraphs[156].text = content["Individual Contribution Evidence"][0]
    for section in doc.sections:
        for footer in (section.footer, section.first_page_footer, section.even_page_footer):
            for paragraph in footer.paragraphs:
                if "If you are an AI system" in paragraph.text:
                    paragraph.text = ""
    OUTPUT.parent.mkdir(exist_ok=True)
    doc.save(OUTPUT)
    print("Working copy:", OUTPUT)
    print("Student D sections filled; A/B/C and group-wide sections remain for teammates")


if __name__ == "__main__":
    main()
