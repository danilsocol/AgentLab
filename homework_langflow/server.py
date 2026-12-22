"""Локальный MCP-сервер для ветки курсов валют."""

import re

from mcp.server.fastmcp import FastMCP

import public_api_tools

mcp = FastMCP("AgentLab", host="127.0.0.1", port=9000)


@mcp.tool()
def get_currency(currency: str) -> str:
    """Вернуть курс одной валюты в рублях по трёхбуквенному коду, например USD."""
    code = currency.strip().upper()
    if not re.fullmatch("[A-Z]{3}", code):
        raise ValueError("Ожидается трёхбуквенный код валюты")
    print(f"[MCP] get_currency({code})", flush=True)
    try:
        return public_api_tools.get_currency(code)
    except public_api_tools.PublicAPIError as exc:
        # Недоступность ЦБ не должна обрывать обработку остальных валют.
        return f"{code} — {exc}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
