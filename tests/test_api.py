from fastapi.testclient import TestClient

from nexusiq import api


def test_ask_uses_employee_role_and_preserves_thread_id(monkeypatch):
    calls = []

    class FakeCopilot:
        @staticmethod
        def new_thread():
            return "generated-thread"

        def ask(self, question, thread_id, role):
            calls.append((question, thread_id, role))
            return {"answer": "Grounded answer"}

    monkeypatch.setattr(api, "_copilot", lambda: FakeCopilot())
    client = TestClient(api.app)

    first = client.post(
        "/api/v1/ask",
        json={"question": "  Annual leave?  ", "role": "hr_admin"},
    )
    second = client.post(
        "/api/v1/ask",
        json={"question": "Follow-up", "thread_id": first.json()["thread_id"]},
    )

    assert first.status_code == 200
    assert first.json()["thread_id"] == "generated-thread"
    assert second.status_code == 200
    assert calls == [
        ("Annual leave?", "generated-thread", "employee"),
        ("Follow-up", "generated-thread", "employee"),
    ]


def test_ask_reports_graph_failure_as_gateway_error(monkeypatch):
    class FakeCopilot:
        @staticmethod
        def new_thread():
            return "thread"

        @staticmethod
        def ask(question, thread_id, role):
            return {"error": "provider details"}

    monkeypatch.setattr(api, "_copilot", lambda: FakeCopilot())
    response = TestClient(api.app).post("/api/v1/ask", json={"question": "Hello"})

    assert response.status_code == 502
    assert response.json()["detail"] == "NexusIQ could not process the request."
    assert "provider details" not in response.text


def test_ask_rejects_empty_question():
    response = TestClient(api.app).post("/api/v1/ask", json={"question": "  "})

    assert response.status_code == 422
