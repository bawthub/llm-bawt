"""PDF to Markdown + figures with Docling (TASK-2796).

Runs inside the optional ``docconv`` image (Dockerfile.docconv-cpu); the app
never imports it. One small stdlib HTTP service on the internal network:

- ``GET /health``: 200 once the models are loaded, 503 while warming up.
- ``POST /convert?max_pages=N``: body is the PDF. Returns JSON with the
  Markdown (each figure marked by ``FIGURE_MARK`` in reading order), the
  figures as base64 PNGs with page number and caption, and page counts.
  Only the first ``max_pages`` pages are converted.

One conversion runs at a time; Docling already uses every CPU it is given.
A document that runs past ``DOCCONV_TIMEOUT_SECONDS`` returns what was
converted so far with ``timed_out`` set. ``errors`` says why anything is
missing, a page that failed included; it is empty for a complete result.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

FIGURE_MARK = "<!-- docconv:figure -->"
PORT = int(os.environ.get("DOCCONV_PORT", "8690"))
MAX_BYTES = int(os.environ.get("DOCCONV_MAX_BYTES", str(100 * 1024 * 1024)))
MAX_PAGES = int(os.environ.get("DOCCONV_MAX_PAGES", "300"))
TIMEOUT_SECONDS = float(os.environ.get("DOCCONV_TIMEOUT_SECONDS", "600"))
MAX_FIGURES = 200

log = logging.getLogger("docconv")
_lock = threading.Lock()
_converter = None


def _build_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(artifacts_path=os.environ.get("DOCCONV_ARTIFACTS") or None)
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.generate_picture_images = True
    opts.images_scale = 2.0
    opts.document_timeout = TIMEOUT_SECONDS
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    converter.initialize_pipeline(InputFormat.PDF)
    return converter


def _page_count(pdf: bytes) -> int:
    import pypdfium2

    doc = pypdfium2.PdfDocument(pdf)
    try:
        return len(doc)
    finally:
        doc.close()


def convert(pdf: bytes, max_pages: int) -> dict:
    from docling.datamodel.base_models import ConversionStatus, DocumentStream
    from docling_core.types.doc import PictureItem

    total = _page_count(pdf)
    last = max(1, min(total, max_pages))
    started = time.monotonic()
    result = _converter.convert(
        DocumentStream(name="document.pdf", stream=io.BytesIO(pdf)),
        page_range=(1, last),
        raises_on_error=False,
    )
    elapsed = time.monotonic() - started
    partial = result.status == ConversionStatus.PARTIAL_SUCCESS
    errors = [str(e.error_message)[:300] for e in (result.errors or [])][:20] if partial else []
    if partial and not errors:
        errors = ["part of the document was not converted"]
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        detail = "; ".join(str(e.error_message) for e in (result.errors or []))[:500]
        raise ValueError(f"conversion failed ({result.status.value}){': ' + detail if detail else ''}")
    doc = result.document
    figures = []
    for item, _level in doc.iterate_items():
        if not isinstance(item, PictureItem):
            continue
        entry = {
            "page": item.prov[0].page_no if item.prov else None,
            "caption": (item.caption_text(doc) or "").strip() or None,
            "png_base64": None,
        }
        image = item.get_image(doc)
        if image is not None and len(figures) < MAX_FIGURES:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            entry["png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        figures.append(entry)
    return {
        "markdown": doc.export_to_markdown(image_placeholder=FIGURE_MARK),
        "figure_mark": FIGURE_MARK,
        "figures": figures,
        "pages_total": total,
        "pages_converted": last,
        "timed_out": partial and elapsed >= TIMEOUT_SECONDS,
        "errors": errors,
        "seconds": round(time.monotonic() - started, 1),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "docconv/1"

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # route access logs through logging
        log.info("%s %s", self.address_string(), fmt % args)

    def do_GET(self):
        if urlsplit(self.path).path != "/health":
            return self._json(404, {"error": "not found"})
        if _converter is None:
            return self._json(503, {"ok": False, "ready": False})
        return self._json(200, {"ok": True, "ready": True, "max_pages": MAX_PAGES, "max_bytes": MAX_BYTES})

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/convert":
            return self._json(404, {"error": "not found"})
        if _converter is None:
            return self._json(503, {"error": "converter is still loading its models"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            max_pages = int((parse_qs(url.query).get("max_pages") or [MAX_PAGES])[0])
        except ValueError:
            return self._json(400, {"error": "bad Content-Length or max_pages"})
        if length <= 0 or length > MAX_BYTES:
            return self._json(413, {"error": f"PDF must be 1 to {MAX_BYTES} bytes"})
        pdf = self.rfile.read(length)
        if not pdf.startswith(b"%PDF"):
            return self._json(415, {"error": "body is not a PDF"})
        if not _lock.acquire(timeout=TIMEOUT_SECONDS):
            return self._json(503, {"error": "converter is busy; try again shortly"})
        try:
            body = convert(pdf, max(1, min(max_pages, MAX_PAGES)))
        except Exception as exc:  # report a bad PDF to the caller, keep serving
            log.exception("conversion failed")
            return self._json(422, {"error": str(exc)[:500]})
        finally:
            _lock.release()
        log.info("converted %d/%d pages, %d figures in %ss", body["pages_converted"],
                 body["pages_total"], len(body["figures"]), body["seconds"])
        return self._json(200, body)


def main() -> None:
    global _converter
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("listening on %d; loading models", PORT)
    _converter = _build_converter()
    log.info("ready")
    threading.Event().wait()


if __name__ == "__main__":
    main()
