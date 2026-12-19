"""The service end to end over its WebSocket, with a scripted decoder in place of the model."""

import itertools
import json
import logging
import time
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.scripted import SCRIPT, ScriptedDecoder, audio
from whisper_streaming_no_vad.main import create_app
from whisper_streaming_no_vad.settings import Settings

START = {"type": "start", "language": "en"}


def client(settings: Settings | None = None, decoder: ScriptedDecoder | None = None) -> TestClient:
    settings = settings or Settings(preload=False)
    return TestClient(create_app(settings, decoder or ScriptedDecoder()))


def speak(ws: Any, ms: int, chunk_ms: int = 100) -> None:
    """Send audio the way a live client does: small chunks, a moment apart."""
    for _ in range(ms // chunk_ms):
        ws.send_bytes(audio(chunk_ms))
        time.sleep(0.002)


def until_final(ws: Any, segment: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    while True:
        message = json.loads(ws.receive_text())
        messages.append(message)
        if message["type"] == "final" and message["segment"] == segment:
            return messages


def test_healthz_and_capacity_before_any_stream() -> None:
    settings = Settings(model="large-v3", device="cuda", compute_type="float16", max_streams=6)
    with client(settings) as http:
        assert http.get("/healthz").json() == {"status": "ok"}
        assert http.get("/capacity").json() == {
            "model": "large-v3",
            "device": "cuda",
            "computeType": "float16",
            "modelLoaded": True,
            "maxStreams": 6,
            "activeStreams": 0,
            "availableStreams": 6,
            "decodesWaiting": 0,
            "medianDecodeMs": None,
        }


def test_start_is_answered_with_ready_naming_the_model_that_is_loaded() -> None:
    with client() as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json(START)
        assert ws.receive_json() == {
            "type": "ready",
            "protocolVersion": 1,
            "model": "scripted",
            "device": "cpu",
            "computeType": "none",
            "sampleRateHz": 16000,
        }
        assert http.get("/capacity").json()["activeStreams"] == 1


def test_partials_grow_and_are_never_taken_back_and_the_final_replaces_them() -> None:
    with client() as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json(START)
        ws.receive_json()
        speak(ws, 1600)
        time.sleep(0.05)
        ws.send_json({"type": "segment.end"})
        messages = until_final(ws, 1)

    partials = [m for m in messages if m["type"] == "partial"]
    assert partials, "text arrived while the audio was still coming"
    shown = [p["text"] for p in partials]
    for earlier, later in itertools.pairwise(shown):
        assert later.startswith(earlier), "confirmed text only grows"
    final = messages[-1]
    assert final["text"] == " ".join(SCRIPT[:6]), "1.6 s at four words a second"
    assert final["text"].startswith(shown[-1])
    # The scripted decoder gets the newest word wrong in every partial, as Whisper often
    # does. LocalAgreement keeps that guess out of the confirmed text.
    assert all("?" not in text for text in shown)
    assert any("?" in p["tentative"] for p in partials)


def test_a_final_carries_word_timings_and_confidence() -> None:
    with client() as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False})
        ws.receive_json()
        speak(ws, 500)
        ws.send_json({"type": "segment.end"})
        final = ws.receive_json()
    assert final["type"] == "final" and final["segment"] == 1
    assert final["words"] == [
        {"word": "zebrafish", "startMs": 0, "endMs": 250, "probability": 0.9},
        {"word": "quokka", "startMs": 250, "endMs": 500, "probability": 0.9},
    ]
    assert (final["confidence"], final["audioMs"]) == (0.9, 500)
    assert final["decodeMs"] >= 0


def test_each_segment_is_decoded_alone_and_numbered_in_order() -> None:
    decoder = ScriptedDecoder()
    with client(decoder=decoder) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False, "prompt": "Glossary: okapi."})
        ws.receive_json()
        speak(ws, 1000)
        ws.send_json({"type": "segment.end"})
        speak(ws, 500)
        ws.send_json({"type": "segment.end"})
        first, second = ws.receive_json(), ws.receive_json()

    assert (first["segment"], second["segment"]) == (1, 2)
    assert [len(r.pcm16) // 32 for r in decoder.finals()] == [1000, 500], "no audio carried over"
    assert second["text"] == " ".join(SCRIPT[:2])
    assert {r.prompt for r in decoder.requests} == {"Glossary: okapi."}
    assert {r.language for r in decoder.requests} == {"en"}


def test_a_segment_too_short_to_hold_a_word_gets_an_empty_final_without_a_decode() -> None:
    decoder = ScriptedDecoder()
    with client(decoder=decoder) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json(START)
        ws.receive_json()
        ws.send_json({"type": "segment.end"})  # no audio at all
        ws.send_bytes(audio(100))
        ws.send_json({"type": "segment.end"})
        first, second = ws.receive_json(), ws.receive_json()
    assert [(m["segment"], m["text"], m["audioMs"]) for m in (first, second)] == [
        (1, "", 0),
        (2, "", 100),
    ]
    assert "confidence" not in first
    assert decoder.requests == []


def test_partials_can_be_switched_off() -> None:
    decoder = ScriptedDecoder()
    with client(decoder=decoder) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False})
        ws.receive_json()
        speak(ws, 1500)
        ws.send_json({"type": "segment.end"})
        assert [m["type"] for m in until_final(ws, 1)] == ["final"]
    assert all(r.final for r in decoder.requests)


def test_close_waits_for_the_finals_in_progress() -> None:
    decoder = ScriptedDecoder(delay_s=0.1)
    with client(decoder=decoder) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False})
        ws.receive_json()
        speak(ws, 500)
        ws.send_json({"type": "segment.end"})
        ws.send_json({"type": "close"})
        assert ws.receive_json()["type"] == "final"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 1000


def test_a_failed_final_is_reported_and_the_stream_survives() -> None:
    decoder = ScriptedDecoder(fail_finals=True)
    with client(decoder=decoder) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False})
        ws.receive_json()
        speak(ws, 500)
        ws.send_json({"type": "segment.end"})
        error = ws.receive_json()
        assert (error["type"], error["code"], error["retryable"]) == (
            "error",
            "decode_failed",
            True,
        )
        decoder.fail_finals = False
        speak(ws, 500)
        ws.send_json({"type": "segment.end"})
        assert ws.receive_json()["segment"] == 2


# --- admission, access and misuse ---------------------------------------------------------


def _refused(http: TestClient, headers: dict[str, str] | None = None) -> tuple[dict[str, Any], int]:
    with http.websocket_connect("/v1/stream", headers=headers or {}) as ws:
        error = ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    return error, closed.value.code


def test_a_stream_beyond_the_limit_is_refused_and_the_slot_frees_when_one_closes() -> None:
    with client(Settings(preload=False, max_streams=1)) as http:
        with http.websocket_connect("/v1/stream") as first:
            first.send_json(START)
            first.receive_json()
            assert http.get("/capacity").json()["availableStreams"] == 0
            error, code = _refused(http)
            assert (error["code"], error["retryable"], code) == ("at_capacity", True, 4429)
        for _ in range(50):
            if http.get("/capacity").json()["availableStreams"] == 1:
                break
            time.sleep(0.01)
        with http.websocket_connect("/v1/stream") as again:
            again.send_json(START)
            assert again.receive_json()["type"] == "ready"


def test_with_an_api_key_set_only_the_right_bearer_token_gets_in() -> None:
    with client(Settings(preload=False, api_key="s3cret")) as http:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"}):
            error, code = _refused(http, headers)
            assert (error["code"], code) == ("unauthorized", 4401)
        with http.websocket_connect("/v1/stream", headers={"Authorization": "Bearer s3cret"}) as ws:
            ws.send_json(START)
            assert ws.receive_json()["type"] == "ready"


def test_streams_are_refused_as_retryable_while_the_model_is_not_loaded() -> None:
    with TestClient(create_app(Settings(preload=False))) as http:
        assert http.get("/capacity").json()["modelLoaded"] is False
        error, code = _refused(http)
    assert (error["code"], error["retryable"], code) == ("model_not_loaded", True, 4429)


@pytest.mark.parametrize(
    "first",
    ['{"type": "segment.end"}', '{"type": "start", "surprise": 1}', "not json"],
)
def test_anything_but_a_valid_start_first_is_a_protocol_error(first: str) -> None:
    with client() as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_text(first)
        assert ws.receive_json()["code"] == "invalid_message"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4400


def test_a_segment_the_client_never_ends_is_refused_at_the_limit() -> None:
    settings = Settings(preload=False, max_segment_s=1)
    with client(settings) as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "partials": False})
        ws.receive_json()
        ws.send_bytes(audio(1100))
        assert ws.receive_json()["code"] == "segment_too_long"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4400


def test_what_was_said_never_reaches_the_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with client() as http, http.websocket_connect("/v1/stream") as ws:
        ws.send_json({**START, "prompt": "Glossary: capybara."})
        ws.receive_json()
        speak(ws, 1500)
        ws.send_json({"type": "segment.end"})
        final = until_final(ws, 1)[-1]
    assert "zebrafish" in final["text"]
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "stream opened" in logged
    for word in (*SCRIPT, "capybara"):
        assert word not in logged
