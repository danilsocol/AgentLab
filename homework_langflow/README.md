# Занятия 10–11. Справка и курсы валют

[agentlab.json](agentlab.json) проверен импортом и запуском в Langflow 1.14.1.
Учебный `test1.json` помечен версией 1.6.0. Сохранены формат графа и
описания портов, для узлов взяты шаблоны 1.14.1. Используйте эту версию.
Команды выполняются из корня AgentLab в PowerShell. Нужны Python 3.12,
uv и запущенный Ollama с локальным адресом `http://127.0.0.1:11434`.

## Установка и запуск

Окружение Langflow отделено от окружения ассистента. Команда создания нужна
только при первой установке. Если окружение уже есть, пропустите её.

```powershell
uv venv logs/flow-env --python 3.12
uv pip install --python logs/flow-env -r homework_langflow/requirements.txt
ollama pull qwen2.5:3b
ollama pull embeddinggemma:300m
```

В первом терминале запустите FastMCP. Как в примере Streamable HTTP с занятия,
адрес сервера — `http://127.0.0.1:9000/mcp`.

```powershell
.\logs\flow-env\Scripts\python.exe -X utf8 -m homework_langflow.server
```

Во втором терминале запустите Langflow. Эти параметры предназначены только
для локальной учебной установки с автоматическим входом. Разрешение на
обращение к 127.0.0.1 нужно узлу MCP Tools. Оно распространяется на все
локальные порты для этого процесса. Импортируйте только доверенные потоки.

```powershell
$env:LANGFLOW_CONFIG_DIR = "$PWD\logs\demo-langflow"
$env:LANGFLOW_SAVE_DB_IN_CONFIG_DIR = "true"
$env:LANGFLOW_AUTO_LOGIN = "true"
$env:LANGFLOW_STORE_ENVIRONMENT_VARIABLES = "false"
$env:LANGFLOW_SSRF_ALLOWED_HOSTS = "127.0.0.1"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force $env:LANGFLOW_CONFIG_DIR | Out-Null
.\logs\flow-env\Scripts\langflow.exe run --host 127.0.0.1 --port 17861 --no-open-browser
```

## Импорт и настройка

Откройте [локальный Langflow](http://127.0.0.1:17861). В Settings → API Keys
создайте ключ Langflow. В третьем терминале выполните команды ниже.
Скрипт скрывает ввод ключа и также понимает переменную `LANGFLOW_API_KEY`.
Ключи из учебных материалов не нужны.

```powershell
.\logs\flow-env\Scripts\python.exe -X utf8 -m homework_langflow.demo --port 17861 --setup
```

Скрипт создаёт Knowledge `agentlab` с моделью Ollama `embeddinggemma:300m`,
загружает по одному документу на запись из [answers.json](../homework_2/answers.json),
ждёт индексации и импортирует JSON через `/api/v1/flows/upload/`.
Непустую базу использует повторно. Каждый `--setup` создаёт новую копию
потока, поэтому для следующих запусков сохраните напечатанный Flow ID.
База и история не входят в JSON. Они хранятся на стороне Langflow.

Можно также импортировать файл вручную через Upload Flow в проекте.
В таком случае предварительно создайте в Knowledge базу `agentlab`
с указанной моделью эмбеддингов и загрузите два текстовых файла с
вопросами и ответами из `answers.json`. Дождитесь статуса Ready.
В узле Knowledge выберите эту базу и режим Retrieve. В обоих узлах
Language Model указана Ollama `qwen2.5:3b`. При замене модели поменяйте её
в обоих узлах. MCP Tools содержит конфигурацию AgentLab. Если интерфейс
просит зарегистрировать сервер, добавьте AgentLab с транспортом Streamable HTTP
и адресом выше, выберите `get_currency` и проверьте соединение от Parser
внутри Loop к полю `currency`.

## Демонстрация

Откройте импортированный поток в Playground или вызовите его через
`/api/v1/run/{id}?stream=false` тем же способом, что в учебном примере,
с типами входа и выхода `chat`. Введите ID своего потока.

```powershell
$flow = Read-Host "Flow ID"
.\logs\flow-env\Scripts\python.exe -X utf8 -m homework_langflow.demo --port 17861 --flow $flow
.\logs\flow-env\Scripts\python.exe -X utf8 -m homework_langflow.demo --port 17861 --flow $flow --message "/rate RUB RUB"
```

Первый запуск отправляет четыре сообщения с общим `session_id`.
Для нескольких отдельных вызовов с общей историей добавьте `--session demo`.

| Сообщение | Что проверить |
| --- | --- |
| Кто автор агента? | If-Else → False. В Knowledge виден найденный фрагмент, в ответе — Данил. |
| Меня зовут Вера. | Chat Input сохраняет реплику. Первая LLM выделяет факты из пользовательских сообщений. |
| Как меня зовут? | Message History (Memory) возвращает до восьми реплик пользователя из той же сессии. В профиле и ответе должно быть имя Вера. |
| /rate RUB USD | If-Else → True. Loop обрабатывает две строки. В Done и Chat Output видны два результата. |

Узел «Контекст ответа» отделяет личные вопросы от справки об авторе
по русским словам в запросе. Смотрите промежуточные данные в узлах.
Небольшая модель может ошибаться в формулировках и извлечении фактов.

В терминале FastMCP должны появиться две записи
`[MCP] get_currency(RUB)` и `[MCP] get_currency(USD)`.
Их печатает обработчик вызова, простое подключение и запрос списка инструментов
их не создают. Сервер вызывает [функцию ДЗ 1](../public_api_tools.py).
Команда принимает от одного до пяти трёхбуквенных кодов через пробел или
запятую. Для USD нужен доступ к ЦБ РФ. Если он недоступен, ошибка выводится
в строке этой валюты. Вторая команда с двумя RUB демонстрирует две итерации
без внешнего API. Остановить оба сервиса можно через Ctrl+C в их терминалах.
