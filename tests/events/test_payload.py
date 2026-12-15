from dataworker.events.payload import REDACTED, default_redact, prepare_payload


def test_redacts_secret_keys_and_values():
    out = default_redact(
        {
            "api_key": "abc",
            "nested": {"Password": "x", "ok": 1, "input_tokens": 5},
            "text": "key sk-abcdefghijklmnopqrstuvwx here",
            "url": "postgresql://u:hunter2@host/db",
            "list": [{"authorization": "Bearer abcdefghijklmnopqrstuvwxyz"}],
        }
    )
    assert out["api_key"] == REDACTED
    assert out["nested"] == {"Password": REDACTED, "ok": 1, "input_tokens": 5}
    assert "sk-" not in out["text"]
    assert "hunter2" not in out["url"]
    assert out["list"][0]["authorization"] == REDACTED


def test_payload_is_json_safe_and_capped():
    data, truncated = prepare_payload({"when": object, "n": 1})
    assert not truncated and data["n"] == 1 and isinstance(data["when"], str)

    big, truncated = prepare_payload({"rows": "x" * 5000}, max_bytes=1000)
    assert truncated
    assert big["_truncated"] is True and big["original_bytes"] > 5000
    assert len(big["preview"]) <= 500


def test_custom_redactor_applies():
    data, _ = prepare_payload({"a": 1}, redactor=lambda v: {"seen": v})
    assert data == {"seen": {"a": 1}}
