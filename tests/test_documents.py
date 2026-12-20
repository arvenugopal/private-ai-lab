import pytest

from privatelab.documents import chunk_document, read_sections, split_text


def test_markdown_keeps_headings_for_citations():
    md = b"# Policy\nIntro line.\n\n## Retention\nKeep logs 90 days.\n\n## Access\nMFA required."
    secs = read_sections("p.md", md)
    assert [s.location for s in secs] == ["Policy", "Retention", "Access"]
    assert "90 days" in secs[1].text


def test_split_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about subnet {i}." for i in range(60))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share some words (overlap)
    assert any(
        set(a.split()[-4:]) & set(b.split()[:12]) for a, b in zip(chunks, chunks[1:], strict=False)
    )


def test_split_hard_cuts_a_huge_token():
    chunks = split_text("x" * 1000, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks) and len(chunks) >= 4


def test_split_rejects_bad_params():
    with pytest.raises(ValueError):
        split_text("abc", size=100, overlap=100)


def test_unsupported_type():
    with pytest.raises(ValueError, match="unsupported"):
        read_sections("photo.heic", b"...")


def test_doc_id_changes_with_content():
    a, ca = chunk_document("a.md", b"# A\nhello world", 300, 50)
    b, _ = chunk_document("a.md", b"# A\nhello world!", 300, 50)
    assert a != b and ca[0].id.startswith(a)


def test_pdf_pages(tmp_path):
    pdf = _tiny_pdf("Quarterly GPU budget is 42 units.")
    secs = read_sections("r.pdf", pdf)
    assert secs[0].location == "page 1" and "42 units" in secs[0].text


def _tiny_pdf(text: str) -> bytes:
    """Hand-built one-page PDF with real text, so pypdf extraction is exercised."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out
