"""Подготовить локальную базу и импортировать flow либо вызвать его по ID."""

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import time
from uuid import UUID, uuid4

import requests

HERE = Path(__file__).resolve().parent
KNOWLEDGE = "agentlab"
EMBEDDING = "embeddinggemma:300m"


def prepare_knowledge(client, api):
    collection = f"{api}/knowledge_bases"
    endpoint = f"{collection}/{KNOWLEDGE}"
    response = client.get(endpoint, timeout=30)
    if response.status_code == 404:
        response = client.post(collection + "/", json={
            "name": KNOWLEDGE,
            "embedding_provider": "Ollama",
            "embedding_model": EMBEDDING,
        }, timeout=30)
    response.raise_for_status()
    kb = response.json()
    if kb["embedding_provider"] != "Ollama" or kb["embedding_model"] != EMBEDDING:
        raise SystemExit("В базе agentlab другая модель эмбеддингов. Проверьте её настройки.")
    if kb["chunks"]:
        print("Использую существующую базу agentlab, фрагментов", kb["chunks"])
        return
    if kb["status"] == "empty":
        source = HERE.parent / "homework_2" / "answers.json"
        entries = json.loads(source.read_text(encoding="utf-8"))["entries"]
        files = [
            ("files", (f"fact{i}.txt", f"{entry['question']} {entry['answer']}", "text/plain"))
            for i, entry in enumerate(entries)
        ]
        response = client.post(endpoint + "/ingest", files=files, timeout=120)
        response.raise_for_status()
    print("Ожидаю индексацию в Knowledge…", flush=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        time.sleep(2)
        response = client.get(endpoint, timeout=30)
        response.raise_for_status()
        kb = response.json()
        if kb["status"] == "ready" and kb["chunks"]:
            print("Проиндексировано фрагментов", kb["chunks"])
            return
        if kb.get("failure_reason") or kb["status"] == "failed":
            raise SystemExit(kb.get("failure_reason") or "Ошибка индексации Knowledge")
    raise SystemExit("Индексация не завершилась за 180 секунд. Проверьте Knowledge и Ollama.")


def upload(client, api):
    path = HERE / "agentlab.json"
    response = client.post(f"{api}/flows/upload/", timeout=60,
                           files={"file": (path.name, path.read_bytes(), "application/json")})
    response.raise_for_status()
    return response.json()[0]["id"]


def ask(client, api, flow_id, session_id, question):
    response = client.post(f"{api}/run/{flow_id}?stream=false", timeout=240, json={
        "input_value": question, "input_type": "chat", "output_type": "chat",
        "session_id": session_id,
    })
    response.raise_for_status()
    for group in response.json()["outputs"]:
        for output in group["outputs"]:
            text = output["results"].get("message", {}).get("text")
            if text:
                return text
    raise SystemExit("Нет ответа Chat Output. Проверьте трассировку Langflow.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17861)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--setup", action="store_true", help="Подготовить Knowledge и импортировать новый flow")
    action.add_argument("--flow", type=UUID, help="Запустить существующий flow по ID")
    parser.add_argument("--session", default=str(uuid4()))
    parser.add_argument("--message", help="Один вопрос вместо демонстрации")
    args = parser.parse_args()
    api = f"http://127.0.0.1:{args.port}/api/v1"
    with requests.Session() as client:
        client.trust_env = False
        client.headers["x-api-key"] = os.getenv("LANGFLOW_API_KEY") or getpass("API-ключ Langflow: ")
        if args.setup:
            prepare_knowledge(client, api)
            print("Flow ID", upload(client, api))
            return
        questions = [args.message] if args.message else [
            "Кто автор агента?", "Меня зовут Вера.", "Как меня зовут?", "/rate RUB USD",
        ]
        for question in questions:
            print(">", question, flush=True)
            print(ask(client, api, args.flow, args.session, question), flush=True)


if __name__ == "__main__":
    main()
