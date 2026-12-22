"""Проверка настоящего StateGraph с локальным индексом без GGUF и сети."""

import pytest
from langchain_core.runnables import RunnableLambda

import assistant
from assistant_with_memory import FileFactMemory, GraphAssistant
from homework_2.rag import CourseRetriever
from test_assistant import ScriptedModel

pytest.importorskip("langgraph.graph")


def test_routes_and_retrieval_are_per_turn(tmp_path, monkeypatch):
    (tmp_path / "course.txt").write_text(
        "Лабораторная работа Лотос посвящена построению поискового индекса. Код для сдачи — А-718.",
        encoding="utf-8",
    )
    events = []
    model = ScriptedModel("А-718", 'get_currency("RUB")', "1 RUB", "Не знаю")
    chat = GraphAssistant(model, RunnableLambda(lambda _: pytest.fail("unexpected extraction")),
                          FileFactMemory(tmp_path / "memory.json"),
                          retriever=CourseRetriever(tmp_path), on_event=events.append)
    calls = []
    monkeypatch.setitem(assistant.TOOLS, "get_currency", lambda code: calls.append(code) or "1 RUB")
    assert chat.chain.invoke("Спасибо") == "Пожалуйста!"
    assert len(chat.history) == 1
    assert chat.chain.invoke("Какой код для сдачи Лотос?") == "А-718"
    assert "course.txt" in model.messages[0][0]["content"]
    assert "А-718" in model.messages[0][0]["content"]
    assert chat.chain.invoke("Курс RUB для Лотос?") == "1 RUB"
    assert calls == ["RUB"]
    assert chat.chain.invoke("Квазары?") == "Не знаю"
    assert all("course.txt" not in messages[0]["content"] for messages in model.messages[1:])
    assert [e["route"] for e in events if "route" in e] == ["social", "dialogue", "tools", "dialogue"]
    assert sum(e["event"] == "retrieved" for e in events) == 1


def test_graph_memory_summary_and_clear(tmp_path):
    path = tmp_path / "memory.json"
    model = ScriptedModel("Принято", "Б", "В", "Г", "Резюме")
    chat = GraphAssistant(model, RunnableLambda(lambda _: '{"name":"Анна"}'),
                          FileFactMemory(path), retriever=CourseRetriever(tmp_path))
    for text in ["Меня зовут Анна.", "Б", "В", "Г"]:
        chat.chain.invoke(text)
    assert "Анна" in model.messages[1][0]["content"]
    assert len(chat.history) == 7 and chat.summary == "Резюме"
    chat.clear_dialogue()
    assert not chat.summary and len(chat.history) == 1
    assert FileFactMemory(path).load().name == "Анна"
