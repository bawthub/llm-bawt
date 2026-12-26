"""TASK-4527: attached Word and Excel files come back as text, within bounds."""

from __future__ import annotations

import io
import tracemalloc
import zipfile

import pytest

from llm_bawt.media import office_text as module
from llm_bawt.media.file_text import NoText, file_text

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _zip(parts: dict[str, str]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        for name, body in parts.items():
            package.writestr(name, body)
    return out.getvalue()


def _links(*links: tuple[str, str]) -> str:
    return "<Relationships>" + "".join(
        f'<Relationship Id="r{i}" Type="{R}/{kind}" Target="{target}"/>'
        for i, (kind, target) in enumerate(links, 1)) + "</Relationships>"


def docx(body: str, extra: dict[str, str] | None = None) -> bytes:
    return _zip({"_rels/.rels": _links(("officeDocument", "word/document.xml")),
                 "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>", **(extra or {})})


def para(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def xlsx(*sheets: tuple[str, str], strings: str = "", styles: str = "", workbook: str = "") -> bytes:
    names = "".join(f'<sheet name="{name}" sheetId="{i}" r:id="r{i}"/>' for i, (name, _rows) in enumerate(sheets, 1))
    parts = {"_rels/.rels": _links(("officeDocument", "/xl/workbook.xml")),
             "xl/workbook.xml": f'<workbook {S} xmlns:r="{R}">{workbook}<sheets>{names}</sheets></workbook>',
             "xl/_rels/workbook.xml.rels": _links(
                 *(("worksheet", f"worksheets/s{i}.xml") for i in range(1, len(sheets) + 1)),
                 ("sharedStrings", "sharedStrings.xml"), ("styles", "styles.xml")),
             "xl/sharedStrings.xml": f"<sst {S}>{strings}</sst>",
             "xl/styles.xml": f"<styleSheet {S}>{styles}</styleSheet>"}
    for i, (_name, rows) in enumerate(sheets, 1):
        parts[f"xl/worksheets/s{i}.xml"] = f"<worksheet {S}><sheetData>{rows}</sheetData></worksheet>"
    return _zip(parts)


def test_word_paragraphs_lists_tables_and_other_parts():
    cell = "<w:tc>{}</w:tc>".format
    raw = docx(
        '<w:p><w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr><w:r><w:t>Hire </w:t></w:r>'
        "<w:r><w:t>agreement</w:t><w:tab/><w:t>2026</w:t></w:r></w:p><w:p/>"
        "<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>Bring chairs</w:t></w:r></w:p>"
        "<w:p><w:del><w:r><w:delText>old price</w:delText></w:r></w:del>"
        "<w:moveFrom><w:r><w:t>moved away</w:t></w:r></w:moveFrom><w:ins><w:r><w:t>new price</w:t></w:r></w:ins></w:p>"
        f"<w:tbl><w:tr>{cell(para('Tent'))}{cell(para('two') + para('days'))}</w:tr></w:tbl>",
        {"word/_rels/document.xml.rels": _links(("footnotes", "footnotes.xml"), ("header", "header1.xml")),
         "word/footnotes.xml": f"<w:footnotes {W}>{para('Deposit is 40')}</w:footnotes>",
         "word/header1.xml": f"<w:hdr {W}><w:p/></w:hdr>"})
    assert file_text(raw) == ("Hire agreement\t2026\n- Bring chairs\nnew price\nTent | two days\n"
                              "[Footnotes]\nDeposit is 40", True)


def test_excel_sheets_are_named_and_values_read_as_shown():
    raw = xlsx(
        ("Sales", '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row>'
                  '<row r="2"><c r="A2" s="1"><v>46382</v></c><c r="B2" s="2"><v>46382.5</v></c>'
                  '<c r="C2"><v>0.30000000000000004</v></c><c r="D2" s="3"><v>1.5</v></c><c r="E2" s="4"><v>1.5</v></c></row>'
                  '<row r="5"><c r="A5" t="b"><v>1</v></c><c r="B5"><f>SUM(A1:A2)</f></c>'
                  '<c r="C5" t="str"><f>IF(1,"")</f><v></v></c><c r="D5" t="inlineStr"><is><t>in line</t></is></c></row>'),
        ("Empty", ""),
        strings="<si><t>Day</t></si><si><r><t>To</t></r><r><t>tal, all</t></r><rPh><t>guide</t></rPh></si>",
        styles='<numFmts><numFmt numFmtId="164" formatCode="[$-409]d/m/yy\\ h:mm"/>'
               '<numFmt numFmtId="165" formatCode="0.0&quot; days&quot;"/></numFmts>'
               '<cellStyleXfs><xf numFmtId="14"/></cellStyleXfs>'
               '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="46"/><xf numFmtId="165"/></cellXfs>')
    assert file_text(raw) == (
        '[Sheet 1 of 2: Sales]\nDay,,"Total, all"\n2026-12-26,2026-12-26 12:00:00,0.3,36:00:00,1.5\n'
        "[Row 5]\nTRUE,=SUM(A1:A2),,in line\n[Sheet 2 of 2: Empty]", True)


def test_excel_dates_counted_from_1904():
    raw = xlsx(("A", '<row><c s="0"><v>1</v></c></row>'), workbook='<workbookPr date1904="1"/>',
               styles='<cellXfs><xf numFmtId="14"/></cellXfs>')
    assert file_text(raw)[0].endswith("1904-01-02")


def test_reading_stops_once_there_is_enough():
    text, complete = file_text(docx("".join(para(f"line {i}") for i in range(500))), enough=100)
    assert not complete and 100 < len(text) < 120
    whole = file_text(docx(para("abc") + para("def")), enough=7)
    assert whole == ("abc\ndef", True)


def test_what_is_unpacked_is_capped(monkeypatch):
    monkeypatch.setattr(module, "MAX_UNPACKED", 200_000)
    text, complete = file_text(docx(para("start") + para("a" * 100) * 5_000))
    assert text.startswith("start") and not complete
    with pytest.raises(NoText, match="too big"):
        file_text(docx("<w:p/>" * 100_000))


def test_a_cell_with_line_breaks_stays_one_cell():
    raw = xlsx(("A", '<row r="1"><c t="s"><v>0</v></c><c><v>7</v></c></row><row r="2"><c><v>8</v></c></row>'),
               strings="<si><t>first\nsecond</t></si>")
    assert file_text(raw)[0].endswith('\n"first\nsecond",7\n8')


def test_a_row_repeating_one_long_text_is_cut_before_it_is_built():
    cells = '<c t="s"><v>0</v></c>' * 16_000
    raw = xlsx(("A", f'<row r="1">{cells}</row>'), strings=f"<si><t>{'x' * 40_000}</t></si>")
    tracemalloc.start()
    text, complete = file_text(raw, enough=100_000)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert not complete and 100_000 < len(text) < 140_000 and peak < 20_000_000
    # Reading further gives the same start, so pages join up.
    assert file_text(raw, enough=200_000)[0].startswith(text[:100_000])


def test_time_is_checked_inside_one_piece_of_the_file(monkeypatch):
    clock = iter(range(1_000_000))
    monkeypatch.setattr(module.time, "monotonic", lambda: float(next(clock)))
    text, complete = file_text(docx("".join(para(f"line {i}") for i in range(500))))
    assert text.startswith("line 0") and "line 20" not in text and not complete


def test_an_entity_bomb_is_refused_and_outside_links_are_not_followed():
    bomb = _zip({"_rels/.rels": _links(("officeDocument", "word/document.xml")),
                 "word/document.xml": f'<!DOCTYPE d [<!ENTITY a "boom">]><w:document {W}>{para("&a;")}</w:document>'})
    with pytest.raises(NoText, match="damaged"):
        file_text(bomb)
    outside = _links(("header", "file:///etc/passwd"), ("footer", "../../etc/passwd"), ("comments", "http://x.test/c"))
    raw = docx(para("safe"), {"word/_rels/document.xml.rels": outside.replace("<Relationship ", '<Relationship TargetMode="External" ')})
    assert file_text(raw) == ("safe", True)
    # Even one that claims to be inside only ever names a part of this file.
    text, complete = file_text(docx(para("safe"), {"word/_rels/document.xml.rels": outside}))
    assert text == "safe" and not complete


@pytest.mark.parametrize(("raw", "why"), [
    (module.OLD_OFFICE_MAGIC + "WordDocument".encode("utf-16-le"), "old .doc format; ask for it saved as .docx or PDF"),
    (module.OLD_OFFICE_MAGIC + "Workbook".encode("utf-16-le"), "old .xls format; ask for it saved as .xlsx or CSV"),
    (module.OLD_OFFICE_MAGIC + "EncryptedPackage".encode("utf-16-le"), "locked with a password; ask for a copy"),
    (_zip({"_rels/.rels": _links(("officeDocument", "xl/workbook.bin"))}), "xlsb"),
    (_zip({"_rels/.rels": _links(("officeDocument", "ppt/presentation.xml"))}), "can't read this kind"),
    (_zip({"readme.txt": "hello"}), "can't read this kind"),
    (b"PK\x03\x04 nonsense", "damaged"),
    (docx("<w:p/>"), "no text in it"),
    (b"\x00\x01\x02", "ask for it as a PDF"),
])
def test_unreadable_files_say_why_and_what_to_send(raw, why):
    with pytest.raises(NoText, match=why):
        file_text(raw)
