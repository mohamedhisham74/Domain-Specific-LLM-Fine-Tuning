"""API tests using a fake inference engine (no GPU / model download needed)."""

from fastapi.testclient import TestClient

from app.main import app, get_engine


class FakeEngine:
    is_ready = True
    device = "cpu"

    def chat(self, messages, max_new_tokens=None, temperature=None, top_p=None):
        last_user = next(m for m in reversed(messages) if m["role"] == "user")
        reply = f"echo: {last_user['content']}"
        return reply, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


client = TestClient(app)
app.dependency_overrides[get_engine] = lambda: FakeEngine()


def test_health_reports_loading_before_startup():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "loading"}
    assert "model" in body


def test_generate_returns_completion():
    response = client.post("/api/v1/generate", json={"prompt": "What causes migraines?"})
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "echo: What causes migraines?"
    assert body["usage"]["total_tokens"] == 15


def test_generate_rejects_empty_prompt():
    response = client.post("/api/v1/generate", json={"prompt": ""})
    assert response.status_code == 422


def test_generate_rejects_invalid_params():
    response = client.post(
        "/api/v1/generate", json={"prompt": "hi", "max_new_tokens": 999999}
    )
    assert response.status_code == 422


def test_chat_uses_last_user_message():
    response = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi, how can I help?"},
                {"role": "user", "content": "I have a headache."},
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["response"] == "echo: I have a headache."
