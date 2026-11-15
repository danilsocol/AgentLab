"""Локальный поиск по учебным материалам для RAG, только на стандартной библиотеке."""

from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from zipfile import ZipFile
from xml.etree import ElementTree


TOKEN = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
CHUNK_WORDS = 100
CHUNK_OVERLAP = 20
MIN_SCORE = 0.08


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if tag in {"p", "li", "h1", "h2", "h3", "br", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"}:
            self.hidden = max(0, self.hidden - 1)
        if tag in {"p", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".html":
        parser = _TextExtractor()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        return "".join(parser.parts)
    if path.suffix.lower() == ".pptx":
        with ZipFile(path) as archive:
            slides = sorted(
                (name for name in archive.namelist()
                 if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
                key=lambda name: int(re.search(r"slide(\d+)", name).group(1)),
            )
            return "\n".join(
                " ".join(node.text or "" for node in ElementTree.fromstring(archive.read(name))
                         .iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t"))
                for name in slides
            )
    return path.read_text(encoding="utf-8", errors="replace")


def _chunks(text: str):
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + CHUNK_WORDS]).strip()
        if len(chunk) >= 80:
            yield chunk


class CourseRetriever:
    """TF-IDF по учебным материалам и косинусная близость для локального RAG."""

    def __init__(self, source_dir: str | Path, answers_path: str | Path | None = None):
        self.source_dir = Path(source_dir)
        self.documents = []
        if answers_path is not None:
            self._add_answers(Path(answers_path))
        allowed = {".html", ".py", ".txt", ".md", ".pptx"}
        for path in sorted(self.source_dir.rglob("*")):
            if (path.is_file() and path.suffix.lower() in allowed
                    and not any(part.startswith(".") for part in path.parts)
                    and not any(part in {"chroma_db", "__pycache__"} for part in path.parts)):
                try:
                    text = _read_text(path)
                except (OSError, ValueError, KeyError):
                    continue
                self.documents.extend(
                    (chunk, str(path.relative_to(self.source_dir)))
                    for chunk in _chunks(text)
                )
        self.idf = self._build_idf()

    def _add_answers(self, path: Path):
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Не удалось прочитать базу ответов {path}") from exc
        entries = data.get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"В {path} ожидается список entries")
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f"Ответ №{index} в {path} должен быть объектом")
            question = entry.get("question")
            answer = entry.get("answer")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"У ответа №{index} в {path} нет вопроса")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"У ответа №{index} в {path} нет ответа")
            source = entry.get("source", f"готовые ответы ({path.name})")
            text = f"Вопрос: {question.strip()}\nОтвет: {answer.strip()}"
            self.documents.append((text, str(source)))

    def _terms(self, text):
        return Counter(token.casefold() for token in TOKEN.findall(text) if len(token) > 1)

    def _build_idf(self):
        document_frequency = Counter()
        for text, _ in self.documents:
            document_frequency.update(self._terms(text).keys())
        count = max(1, len(self.documents))
        return {term: 1 + (count / (1 + frequency)) ** 0.5
                for term, frequency in document_frequency.items()}

    def _vector(self, text):
        terms = self._terms(text)
        vector = {term: (1 + value ** 0.5) * self.idf.get(term, 0)
                  for term, value in terms.items() if term in self.idf}
        norm = sum(value * value for value in vector.values()) ** 0.5
        return {term: value / norm for term, value in vector.items()} if norm else {}

    def search(self, question: str, limit: int = 3):
        query = self._vector(question)
        if not query:
            return []
        matches = []
        for text, source in self.documents:
            vector = self._vector(text)
            score = sum(value * vector.get(term, 0) for term, value in query.items())
            if score >= MIN_SCORE:
                matches.append((score, text, source))
        matches.sort(key=lambda match: match[0], reverse=True)
        return [(text, source, round(score, 3)) for score, text, source in matches[:limit]]

    def format_context(self, matches):
        return "\n\n".join(f"[Источник: {source}]\n{text}" for text, source, _ in matches)
