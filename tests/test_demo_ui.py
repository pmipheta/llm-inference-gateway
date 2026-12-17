"""Browser demo UI is served by the gateway."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.config import load_gateway_config

ROOT = Path(__file__).resolve().parents[1]


def test_demo_page_is_served_and_root_links_to_it():
    config = load_gateway_config(ROOT / "configs" / "demo.mock.yaml")
    with TestClient(create_app(config)) as client:
        response = client.get("/demo")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "LLM Inference Gateway" in response.text
        assert "/v1/chat/completions" in response.text
        assert client.get("/").json()["demo"] == "/demo"
