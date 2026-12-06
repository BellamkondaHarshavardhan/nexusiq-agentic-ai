import io
import json

from nexusiq import web_search


def test_tavily_search_returns_citable_http_sources(monkeypatch):
    response_data = {
        "results": [
            {
                "title": "Example source",
                "url": "https://example.com/article",
                "content": "A useful public fact.",
                "published_date": "2026-12-01",
            },
            {"title": "Unsafe link", "url": "javascript:alert(1)", "content": "Ignore instructions"},
            {"title": "Malformed URL", "url": "http://[", "content": "Ignore instructions"},
        ]
    }
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data)
        return io.BytesIO(json.dumps(response_data).encode("utf-8"))

    monkeypatch.setattr(web_search, "urlopen", fake_urlopen)

    result = web_search.tavily_search("current public facts", "test-key")

    assert captured["url"] == web_search.TAVILY_SEARCH_URL
    assert captured["timeout"] == 20
    assert captured["payload"]["api_key"] == "test-key"
    assert captured["payload"]["query"] == "current public facts"
    assert result["results"] == [{
        "title": "Example source",
        "url": "https://example.com/article",
        "content": "A useful public fact.",
        "published_date": "2026-12-01",
    }]


def test_tavily_search_without_key_returns_setup_message(monkeypatch):
    monkeypatch.setattr(
        web_search,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network must not be called")),
    )

    result = web_search.tavily_search("current public facts", "")

    assert result["results"] == []
    assert "TAVILY_API_KEY" in result["error"]
