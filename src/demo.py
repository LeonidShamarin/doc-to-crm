"""
Публічне демо: той самий шар перевірок, але без стану на сервері.

Навіщо окремий застосунок. `src/app.py` тримає чергу й леджер у SQLite, тобто
одна черга на всіх. Для сервісу компанії це правильно, а на публічній сторінці
перший відвідувач розібрав би чергу за решту, і чужі файли були б видні всім.
Тут стан кожного відвідувача живе в його браузері, а сервер лише:

* віддає збережений прогін 40 синтетичних документів (`output/eval-run.json`),
  без жодного виклику моделі;
* заново перевіряє документ після правок людини тим самим `validate.py`;
* читає моделлю завантажений файл. Це єдине, що коштує токенів, тому воно лише
  за кнопкою, з лімітами. Файл ніде не зберігається.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import OrderedDict, deque
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import config_from_env
from src.llm import DailyQuotaExceeded, VisionClient, build_vision_client
from src.pipeline import SUPPORTED_TYPES
from src.schema import InvoiceExtraction, ProcessedDocument
from src.validate import route, validate_extraction

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RUN_FILE = ROOT / "output" / "eval-run.json"
SAMPLES_DIR = ROOT / "data" / "synthetic"
PAGE = ROOT / "web" / "demo" / "index.html"

# Vercel не приймає тіло запиту понад 4,5 МБ, тож межа трохи нижча.
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_LINE_ITEMS = 200
EXTRACT_TIMEOUT_S = 45.0

# Перші байти файлу. Розширення пише людина, тож тип звіряється за вмістом.
MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "application/pdf"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
)


def sniff_mime(data: bytes) -> Optional[str]:
    for magic, mime in MAGIC:
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


class UploadLimiter:
    """
    Ліміт завантажень: на адресу за годину і загальний за добу.

    Лічильник у пам'яті процесу. На serverless копій процесу буває кілька, тож
    це захист від випадкового зловживання, а не точна квота: остаточну стелю
    тримає денна квота самого ключа.
    """

    MAX_ADDRESSES = 2000

    def __init__(self, per_hour: int, per_day: int, clock=time.monotonic):
        self.per_hour = per_hour
        self.per_day = per_day
        self._clock = clock
        self._by_address: OrderedDict[str, deque[float]] = OrderedDict()
        self._all: deque[float] = deque()

    def check(self, address: str) -> Optional[str]:
        """None, якщо можна; інакше код причини. Дозволена спроба зараховується."""
        now = self._clock()
        while self._all and now - self._all[0] > 86_400:
            self._all.popleft()
        if len(self._all) >= self.per_day:
            return "demo_day_limit"
        mine = self._by_address.setdefault(address, deque())
        self._by_address.move_to_end(address)
        while mine and now - mine[0] > 3_600:
            mine.popleft()
        if len(mine) >= self.per_hour:
            return "demo_hour_limit"
        mine.append(now)
        self._all.append(now)
        while len(self._by_address) > self.MAX_ADDRESSES:
            self._by_address.popitem(last=False)
        return None


class CheckRequest(BaseModel):
    extraction: InvoiceExtraction
    # Дата, коли документ прийшов: зразок від 26.08, прочитаний 12.08, мав дату
    # в майбутньому, і повторна перевірка в грудні не має цього «пробачити».
    received_on: Optional[date] = None


def load_samples(path: Path = RUN_FILE) -> list[dict]:
    """Збережений прогін, від найпроблемніших документів до чистих."""
    samples = []
    for raw in json.loads(path.read_text(encoding="utf-8")):
        doc = ProcessedDocument.model_validate(raw)
        name = doc.source_path.replace("\\", "/").rsplit("/", 1)[-1]
        samples.append(
            {
                "id": name.rsplit(".", 1)[0],
                "file": name,
                "mime": doc.mime_type,
                "received_on": doc.received_at[:10],
                "status": doc.status,
                "api_latency_s": round(doc.api_latency_s, 2),
                "extraction": doc.extraction.model_dump() if doc.extraction else None,
                "issues": [i.model_dump() for i in doc.issues],
            }
        )
    samples.sort(key=lambda s: (s["status"] == "auto_ok", -len(s["issues"]), s["id"]))
    return samples


def _client_address(request: Request) -> str:
    # На Vercel справжня адреса в x-real-ip: заголовок ставить сама платформа.
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "?")


def _fail(status: int, code: str) -> HTTPException:
    """Помилка з кодом: текст двома мовами показує сторінка."""
    return HTTPException(status_code=status, detail=code)


def create_demo_app(
    client: Optional[VisionClient] = None,
    limiter: Optional[UploadLimiter] = None,
    timeout_s: float = EXTRACT_TIMEOUT_S,
) -> FastAPI:
    app = FastAPI(title="doc-to-crm demo", docs_url=None, redoc_url=None, openapi_url=None)
    cfg = config_from_env()
    client = client if client is not None else build_vision_client(cfg.model, cfg.rpm, cfg.temperature)
    limiter = limiter or UploadLimiter(
        per_hour=int(os.environ.get("DEMO_UPLOADS_PER_HOUR", "5")),
        per_day=int(os.environ.get("DEMO_UPLOADS_PER_DAY", "60")),
    )
    samples = load_samples()
    files = {s["file"]: s["mime"] for s in samples}

    def checked(extraction: InvoiceExtraction, today: Optional[date] = None) -> dict:
        issues = validate_extraction(extraction, cfg, today=today)
        status, _ = route(extraction, issues, cfg)
        return {
            "status": status,
            "extraction": extraction.model_dump(),
            "issues": [i.model_dump() for i in issues],
        }

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "extraction_enabled": client is not None, "samples": len(samples)}

    @app.get("/api/samples")
    def get_samples() -> dict:
        return {
            "model": cfg.model,
            "threshold": cfg.min_field_confidence,
            "extraction_enabled": client is not None,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "items": samples,
        }

    @app.get("/samples/{name}")
    def sample_file(name: str) -> FileResponse:
        # Ім'я береться лише зі списку зразків, тож шлях поза текою неможливий.
        if name not in files:
            raise _fail(404, "not_found")
        return FileResponse(
            SAMPLES_DIR / name,
            media_type=files[name],
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post("/api/check")
    def check(body: CheckRequest) -> dict:
        if len(body.extraction.line_items) > MAX_LINE_ITEMS:
            raise _fail(413, "too_many_lines")
        return checked(body.extraction, body.received_on)

    @app.post("/api/extract")
    async def extract(request: Request, file: UploadFile = File(...)) -> dict:
        if client is None:
            raise _fail(503, "extraction_off")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise _fail(400, "empty_file")
        if len(data) > MAX_UPLOAD_BYTES:
            raise _fail(413, "file_too_big")
        mime = sniff_mime(data)
        if mime not in SUPPORTED_TYPES.values():
            raise _fail(415, "unsupported_type")
        # Лише після перевірок файлу: невдалий вибір не з'їдає спробу.
        reason = limiter.check(_client_address(request))
        if reason:
            raise _fail(429, reason)
        try:
            result = await asyncio.wait_for(client.extract(data, mime), timeout=timeout_s)
        except (MemoryError, RecursionError):
            raise
        except DailyQuotaExceeded as exc:
            raise _fail(429, "model_quota") from exc
        except asyncio.TimeoutError as exc:
            raise _fail(504, "model_timeout") from exc
        except Exception as exc:  # noqa: BLE001 - причина в журнал, людині лише код
            logger.error("demo extract failed: %s: %s", type(exc).__name__, str(exc)[:300])
            raise _fail(502, "model_failed") from exc
        return {
            **checked(result.extraction),
            "api_latency_s": round(result.api_latency_s, 2),
        }

    return app
