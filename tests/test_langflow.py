"""Контракт экспортированного графа и адаптера MCP без запущенных сервисов."""

import json
from pathlib import Path
import re

import pytest

import public_api_tools


def test_flow_routes_and_loop_wiring():
    path = Path(__file__).resolve().parents[1] / "homework_langflow" / "agentlab.json"
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    nodes = {n["id"]: n["data"] for n in data["nodes"]}
    links = set()
    for edge in data["edges"]:
        src, dst = edge["source"], edge["target"]
        source = edge["data"]["sourceHandle"]
        target = edge["data"]["targetHandle"]
        assert src == source["id"] and dst == target["id"]
        assert source["name"] in {o["name"] for o in nodes[src]["node"]["outputs"]}
        if "fieldName" in target:
            assert target["fieldName"] in nodes[dst]["node"]["template"]
        links.add((src, source["name"], dst, target.get("fieldName", target.get("name"))))
    assert {
        ("ConditionalRouter-Route", "true_result", "CustomComponent-Codes", "input_value"),
        ("ConditionalRouter-Route", "false_result", "Knowledge-Facts", "search_query"),
        ("Memory-Turns", "messages_text", "Prompt Template-Turns", "turns"),
        ("LoopComponent-Rates", "item", "ParserComponent-OneFX", "input_data"),
        ("ParserComponent-OneFX", "parsed_text", "MCPTools-Agent", "currency"),
        ("MCPTools-Agent", "response", "ParserComponent-Value", "input_data"),
        ("ParserComponent-Value", "parsed_text", "LoopComponent-Rates", "item"),
        ("LoopComponent-Rates", "done", "ParserComponent-Total", "input_data"),
    } <= links
    pattern = nodes["ConditionalRouter-Route"]["node"]["template"]["match_text"]["value"]
    assert re.match(pattern, "/rate RUB USD")
    assert not re.match(pattern, "/rate RUB USD EUR CNY JPY CHF")
    assert not re.match(pattern, "Кто автор агента?")


def test_mcp_delegates_to_existing_tool(monkeypatch, capsys):
    pytest.importorskip("mcp.server.fastmcp")
    from homework_langflow.server import get_currency

    calls = []

    def fake_rate(code):
        calls.append(code)
        if code == "USD":
            raise public_api_tools.PublicAPIError("Нет связи")
        return "1 RUB"

    monkeypatch.setattr(public_api_tools, "get_currency", fake_rate)
    assert get_currency("usd") == "USD — Нет связи"
    assert get_currency("RUB") == "1 RUB"
    with pytest.raises(ValueError):
        get_currency("USD EUR")
    assert calls == ["USD", "RUB"]
    assert "[MCP] get_currency(RUB)" in capsys.readouterr().out
