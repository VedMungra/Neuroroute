"""PDF input: text read from a real PDF, the relevant passages picked, and the answer made from
them on the small model first, with the same checks and ladder as any route."""

import base64

import pytest

from neuroroute.engine import BadRequest
from neuroroute.tools.pdf import PdfError, extract_pages, select_passages
from tests.conftest import make_engine


def make_pdf(pages: list[str]) -> bytes:
    """A minimal real PDF, one line of Helvetica text per page."""
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        None,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        content = len(objs)
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content} 0 R >>"
        )
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


REPORT = make_pdf(
    [
        "Quarterly report of the Example Shipping Company for 2026.",
        "Revenue in the third quarter was 4.2 million dollars, up 12 percent.",
        "The company opened a new warehouse in Pune in October.",
    ]
)


async def test_text_is_read_page_by_page():
    pages = await extract_pages(REPORT)
    assert len(pages) == 3 and "4.2 million" in pages[1]


async def test_not_a_pdf_or_no_text_is_refused():
    with pytest.raises(PdfError, match="not a PDF"):
        await extract_pages(b"\x89PNG\r\n\x1a\n not a pdf")
    with pytest.raises(PdfError, match="no text"):
        await extract_pages(make_pdf([""]))


def test_the_passage_that_bears_on_the_question_is_picked():
    pages = [f"Filler paragraph number {i} about nothing in particular." for i in range(12)]
    pages[7] = "The warehouse in Pune opened in October 2026."
    got = select_passages("When did the Pune warehouse open?", pages, k=1)
    assert got == [(8, pages[7])]


async def test_engine_answers_from_the_pdf_on_the_small_model_first(cfg, gateway, providers):
    eng = make_engine(cfg, gateway)
    res = await eng.answer("What was the revenue in the third quarter?", "auto", pdf=REPORT)
    assert res.route == "small_pdf" and res.plan[0] == "small_pdf"
    tool = next(s for s in res.steps if s["name"] == "pdf")
    assert tool["detail"]["pages"] == 3
    assert any(s["type"] == "pdf" and s["title"].startswith("Page 2") for s in res.sources)
    prompt = providers["groq"].calls[0]["messages"][0]["content"]
    assert "4.2 million" in prompt  # the model saw the page it needed


async def test_one_attachment_at_a_time_and_auto_mode_only(cfg, gateway):
    eng = make_engine(cfg, gateway)
    with pytest.raises(BadRequest, match="one attachment"):
        await eng.answer("q", "auto", pdf=REPORT, image=b"img", image_type="image/png")
    with pytest.raises(BadRequest, match="auto mode"):
        await eng.answer("q", "small", pdf=REPORT)


def test_upload_through_the_api(api):
    r = api.post(
        "/v1/answer",
        data={"query": "What was the revenue in the third quarter?"},
        files={"pdf": ("report.pdf", REPORT, "application/pdf")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["route"] == "small_pdf"
    fake = api.post("/v1/answer", files={"pdf": ("x.pdf", b"not a pdf", "application/pdf")})
    assert fake.status_code == 415


def test_openai_file_part(api):
    url = "data:application/pdf;base64," + base64.b64encode(REPORT).decode()
    body = {
        "model": "neuroroute",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Where did the company open a warehouse?"},
                    {"type": "file", "file": {"filename": "r.pdf", "file_data": url}},
                ],
            }
        ],
    }
    r = api.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["neuroroute"]["route"] == "small_pdf"
