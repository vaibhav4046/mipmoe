"""The agent reads PDF and Word files. Each test writes real files and calls the tools as the agent does."""
import io
import zipfile

import pytest

from apex_harness.agent.permissions import PermissionEngine
from apex_harness.agent.tools import ToolError, ToolRegistry
from benchmarks.docgen import make_docx, make_pdf

pytest.importorskip("pypdf")


@pytest.fixture
def tools(tmp_path):
    return ToolRegistry(tmp_path, PermissionEngine("acceptEdits"))


def put(tools, name, data):
    (tools.workspace / name).write_bytes(data)
    return name


def test_a_pdf_is_read_with_its_page_numbers(tools):
    put(tools, "lease.pdf", make_pdf([["Lease (office)", "1. Term: 24 months."], ["2. Notice period: 90 days.", "3. Rent."]]))
    text = tools.call("read_file", {"path": "lease.pdf"})
    assert "1\t[page 1]\n2\tLease (office)" in text and "[page 2]\n5\t2. Notice period: 90 days." in text
    assert tools.call("read_file", {"path": "lease.pdf", "offset": 4}).startswith("(this part starts on page 2)\n5\t")
    assert tools.call("grep", {"pattern": "Notice"}) == "lease.pdf:5:[page 2] 2. Notice period: 90 days."
    assert tools.call("grep", {"pattern": "page"}) == "no matches"          # a page mark is not text of the file


def test_scanned_and_unreadable_files_are_named_and_never_pass_for_no_match(tools):
    put(tools, "scan.pdf", make_pdf([[], []]))
    put(tools, "mixed.pdf", make_pdf([["Signed."], []]))
    put(tools, "old.doc", b"\xd0\xcf")
    put(tools, "bad.docx", b"not a zip")
    assert "does not read scanned pages" in tools.call("read_file", {"path": "scan.pdf"})
    found = tools.call("grep", {"pattern": "penalty"})
    assert found.startswith("no matches\n(not searched: ")
    for part in ("scan.pdf: 2 scanned or empty page(s)", "mixed.pdf: 1 scanned", "old.doc cannot be read", "bad.docx cannot be read"):
        assert part in found, part


def test_text_of_a_pdf_cannot_pass_for_a_page_mark(tools):
    put(tools, "trick.pdf", make_pdf([["[page 9]", "secret clause"]]))
    assert tools.call("grep", {"pattern": "secret"}) == "trick.pdf:3:[page 1] secret clause"


def test_a_word_file_gives_paragraphs_and_table_rows(tools):
    put(tools, "cv.docx", make_docx(["Asha Rao", "Skills: Python & SQL <5 years>", [["Year", "Role"], ["2024", ""]]]))
    text = tools.call("read_file", {"path": "cv.docx"})
    assert "no page numbers" in text.splitlines()[0]
    assert [line.split("\t", 1)[1] for line in text.splitlines()[1:]] == ["Asha Rao", "Skills: Python & SQL <5 years>", "Year | Role", "2024 | "]
    assert tools.call("grep", {"pattern": "Python", "path": "cv.docx"}) == "cv.docx:3:Skills: Python & SQL <5 years>"


@pytest.mark.parametrize(("name", "data", "why"), [
    ("x.pdf", b"not a pdf", "damaged"), ("x.docx", b"not a zip", "damaged"), ("x.doc", b"x", "save it as .docx"),
    ("x.xlsx", b"x", "damaged"), ("x.pptx", b"x", "damaged"), ("x.xls", b"x", "save it as .xlsx"), ("x.ppt", b"x", "save it as .pptx"),
])
def test_a_file_that_cannot_be_read_says_what_to_do(tools, name, data, why):
    with pytest.raises(ToolError, match=why):
        tools.call("read_file", {"path": put(tools, name, data)})


def test_a_pdf_with_a_password_and_a_word_file_with_entities_are_refused(tools):
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([["secret"]]))))
    writer.encrypt("pw", algorithm="RC4-128")
    writer.write(tools.workspace / "locked.pdf")
    with pytest.raises(ToolError, match="password"):
        tools.call("read_file", {"path": "locked.pdf"})
    with zipfile.ZipFile(tools.workspace / "lol.docx", "w") as bundle:
        bundle.writestr("word/document.xml", '<!DOCTYPE a [<!ENTITY b "c">]><a>&b;</a>')
    with pytest.raises(ToolError, match="not a normal Word file"):
        tools.call("read_file", {"path": "lol.docx"})


@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.XLSX"])
def test_a_document_is_never_written_over_with_text(tools, name):
    put(tools, name, b"original")
    for call in (("write_file", {"path": name, "content": "new"}), ("edit_file", {"path": name, "old": "original", "new": "x"})):
        with pytest.raises(ToolError, match="cannot write"):
            tools.call(*call)
    assert (tools.workspace / name).read_bytes() == b"original"


def test_pypdf_is_a_declared_dependency():
    from apex_harness.cli import ROOT

    assert '"pypdf' in (ROOT / "pyproject.toml").read_text("utf-8").split("[project.optional-dependencies]")[0]


_RELS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def office(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, data in parts.items():
            bundle.writestr(name, data)
    return out.getvalue()


def rels(**targets):
    body = "".join(f'<Relationship Id="{ident}" Target="{target}"/>' for ident, target in targets.items())
    return f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


def workbook(sheet_rows, shared="<si><t>Name</t></si><si><r><t>Asha </t></r><r><t>Rao</t></r></si>"):
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    return office({
        "xl/workbook.xml": f'<workbook {main} {_RELS}><sheets><sheet name="Staff" r:id="a"/><sheet name="Pay 2026" r:id="b"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": rels(a="worksheets/sheet1.xml", b="/xl/worksheets/sheet2.xml"),
        "xl/sharedStrings.xml": f"<sst {main}>{shared}</sst>",
        "xl/worksheets/sheet1.xml": f'<worksheet {main}><sheetData>{sheet_rows}</sheetData></worksheet>',
        "xl/worksheets/sheet2.xml": f'<worksheet {main}><sheetData><row><c r="A1" t="inlineStr"><is><t>Total</t></is></c>'
                                    '<c r="B1"><f>SUM(1)</f><v>4200</v></c><c r="C1" t="b"><v>1</v></c><c r="D1"/></row></sheetData></worksheet>',
    })


def test_an_excel_file_gives_sheet_names_and_values(tools):
    put(tools, "pay.xlsx", workbook('<row><c r="A1" t="s"><v>0</v></c></row><row><c r="A2" t="s"><v>1</v></c></row>'))
    text = tools.call("read_file", {"path": "pay.xlsx"})
    assert [line.split("\t", 1)[1] for line in text.splitlines()[1:]] == ["[sheet Staff]", "A1=Name", "A2=Asha Rao", "[sheet Pay 2026]", "A1=Total | B1=4200 | C1=TRUE"]
    assert tools.call("grep", {"pattern": "4200"}) == "pay.xlsx:6:[sheet Pay 2026] A1=Total | B1=4200 | C1=TRUE"
    assert tools.call("read_file", {"path": "pay.xlsx", "offset": 3}).startswith("(this part starts on sheet Staff)\n4\t")


def test_a_powerpoint_file_gives_the_slides_in_the_order_of_the_show(tools):
    main = ('xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"')

    def slide(body, name=""):
        return f'<p:sld {main}><p:cSld{name}><p:spTree>{body}</p:spTree></p:cSld></p:sld>'

    def para(text):
        return f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"

    table = f"<a:tbl><a:tr><a:tc>{para('Year')}</a:tc><a:tc>{para('2026')}</a:tc></a:tr></a:tbl>"
    put(tools, "deck.pptx", office({
        "ppt/presentation.xml": f'<p:presentation {main} {_RELS}><p:sldIdLst><p:sldId r:id="b"/><p:sldId r:id="a"/></p:sldIdLst></p:presentation>',
        "ppt/_rels/presentation.xml.rels": rels(a="slides/slide1.xml", b="slides/slide2.xml"),
        "ppt/slides/slide1.xml": slide(table),
        "ppt/slides/slide2.xml": slide(para("Plan") + para("[slide 9]"), ' name="Title"'),
    }))
    lines = [line.split("\t", 1)[1] for line in tools.call("read_file", {"path": "deck.pptx"}).splitlines()]
    assert lines[1:] == ["[slide 1: Title]", "Plan", " [slide 9]", "[slide 2]", "Year | 2026"]
    assert tools.call("grep", {"pattern": "2026"}) == "deck.pptx:6:[slide 2] Year | 2026"


def test_an_office_file_that_unpacks_to_too_much_is_refused(tools, monkeypatch):
    from apex_harness.vault import text as readers

    monkeypatch.setattr(readers, "MAX_DOCUMENT_BYTES", 20_000)
    put(tools, "bomb.xlsx", workbook(" " * 100_000))        # small in the zip, large when unpacked
    with pytest.raises(ToolError, match="too large"):
        tools.call("read_file", {"path": "bomb.xlsx"})
    put(tools, "many.xlsx", workbook('<row><c r="A1" t="s"><v>0</v></c></row>' * 100, shared=f"<si><t>{'x' * 500}</t></si>"))
    with pytest.raises(ToolError, match="too large"):
        tools.call("read_file", {"path": "many.xlsx"})
