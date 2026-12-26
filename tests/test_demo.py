"""Публічне демо: без стану, без ключа, з лімітами на завантаження."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from src.demo import RUN_FILE, UploadLimiter, create_demo_app, load_samples, sniff_mime
from src.llm import DailyQuotaExceeded, ExtractionError
from tests.conftest import FakeVisionClient, make_extraction

PDF = b"%PDF-1.4 fake"


def make_client(fake=None, per_hour=100, per_day=100, **kw):
    fake = fake or FakeVisionClient()
    app = create_demo_app(client=fake, limiter=UploadLimiter(per_hour, per_day), **kw)
    return TestClient(app), fake


def upload(http, data=PDF, name="a.pdf", ip="1.1.1.1"):
    return http.post("/api/extract", files={"file": (name, data)}, headers={"x-real-ip": ip})


def test_samples_match_the_saved_run():
    raw = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    samples = load_samples()
    assert len(samples) == len(raw) == 40
    assert sum(s["status"] == "needs_review" for s in samples) == 8
    assert samples[0]["issues"], "спершу документи з розбіжностями"
    assert samples[-1]["status"] == "auto_ok"


def test_every_sample_file_is_served_and_nothing_else():
    http, fake = make_client()
    for s in http.get("/api/samples").json()["items"]:
        res = http.get(f"/samples/{s['file']}")
        assert res.status_code == 200 and res.headers["content-type"] == s["mime"]
        assert sniff_mime(res.content) == s["mime"]
    for bad in ("nope.pdf", "..%2F..%2F.env", "%2e%2e/golden.jsonl", "../.env"):
        assert http.get(f"/samples/{bad}").status_code == 404
    assert fake.calls == [], "зразки не викликають модель"


def test_recheck_of_untouched_samples_gives_the_saved_issues():
    """Повторна перевірка в день прогону має дати рівно те, що збережено."""
    http, _ = make_client()
    for s in http.get("/api/samples").json()["items"]:
        res = http.post("/api/check", json={"extraction": s["extraction"], "received_on": s["received_on"]})
        assert res.status_code == 200, s["id"]
        assert [i["code"] for i in res.json()["issues"]] == [i["code"] for i in s["issues"]], s["id"]
        assert res.json()["status"] == s["status"], s["id"]


def test_corrected_document_passes():
    http, _ = make_client()
    s = next(x for x in http.get("/api/samples").json()["items"] if x["id"] == "doc-014")
    fixed = {**s["extraction"], "total": 3229.86}
    res = http.post("/api/check", json={"extraction": fixed, "received_on": s["received_on"]}).json()
    assert res["status"] == "auto_ok" and res["issues"] == []


def test_upload_is_read_and_checked():
    broken = make_extraction(total=9999.0)
    http, fake = make_client(FakeVisionClient(default=broken))
    res = upload(http)
    assert res.status_code == 200
    assert res.json()["status"] == "needs_review"
    assert [i["code"] for i in res.json()["issues"]] == ["total_mismatch"]
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "data,status,code",
    [
        (b"", 400, "empty_file"),
        (b"MZ not a document", 415, "unsupported_type"),
        (PDF + b"0" * (4 * 1024 * 1024), 413, "file_too_big"),
    ],
)
def test_bad_files_do_not_reach_the_model_or_the_limit(data, status, code):
    http, fake = make_client(per_hour=1)
    res = upload(http, data)
    assert (res.status_code, res.json()["detail"]) == (status, code)
    assert fake.calls == []
    assert upload(http).status_code == 200, "невдалий файл не витрачає спробу"


def test_limits_per_address_and_per_day():
    http, fake = make_client(per_hour=2, per_day=3)
    assert [upload(http).status_code for _ in range(3)] == [200, 200, 429]
    assert upload(http, ip="2.2.2.2").status_code == 200
    assert upload(http, ip="3.3.3.3").json()["detail"] == "demo_day_limit"
    assert len(fake.calls) == 3


def test_limit_window_moves_and_address_table_is_bounded():
    now = [0.0]
    limiter = UploadLimiter(1, 10_000, clock=lambda: now[0])
    assert limiter.check("a") is None
    assert limiter.check("a") == "demo_hour_limit"
    now[0] = 3601
    assert limiter.check("a") is None
    for i in range(limiter.MAX_ADDRESSES + 50):
        limiter.check(f"ip{i}")
    assert len(limiter._by_address) == limiter.MAX_ADDRESSES


@pytest.mark.parametrize(
    "error,status,code",
    [
        (DailyQuotaExceeded("secret detail"), 429, "model_quota"),
        (ExtractionError("secret detail"), 502, "model_failed"),
    ],
)
def test_model_errors_are_codes_without_details(error, status, code):
    http, _ = make_client(FakeVisionClient(responses=[error]))
    res = upload(http)
    assert (res.status_code, res.json()) == (status, {"detail": code})


def test_slow_model_ends_with_timeout():
    class Slow:
        async def extract(self, data, mime_type, hint=""):
            await asyncio.sleep(5)

    http, _ = make_client(Slow(), timeout_s=0.05)
    assert upload(http).json()["detail"] == "model_timeout"


def test_works_without_a_key(monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        monkeypatch.delenv(name, raising=False)
    http = TestClient(create_demo_app())
    assert http.get("/health").json()["extraction_enabled"] is False
    assert upload(http).json()["detail"] == "extraction_off"
    assert http.get("/").status_code == 200
