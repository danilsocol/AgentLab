"""ЛР 6. Один проход StateGraph соответствует одной реплике пользователя."""

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from assistant_with_memory import AssistantWithRAG, Turn


class TurnState(TypedDict, total=False):
    text: str
    turn: Turn
    context: str
    answer: str
    history: list[dict[str, str]]


def build_graph(chat: AssistantWithRAG):
    def prepare(state):
        return {"turn": chat._prepare_turn(state["text"])}

    def route(state):
        turn = state["turn"]
        if turn.social_reply is not None:
            return "social"
        return "tools" if turn.tools else "retrieve"

    def social(state):
        return {"answer": chat._reply_social(state["turn"])}

    def retrieve(state):
        chat.on_event({"event": "route", "route": "dialogue"})
        return {"context": chat._retrieve(state["turn"].text)}

    def tools(state):
        turn = state["turn"]
        chat.on_event({"event": "route", "route": "tools", "tools": sorted(turn.tools)})
        # Общий цикл выбора, проверки и вызова API из assistant.answer_turn.
        answer, history = chat._generate(turn.text, turn.tools)
        return {"answer": answer, "history": history}

    def dialogue(state):
        turn = state["turn"]
        answer, history = chat._generate(turn.text, turn.tools, state["context"])
        return {"answer": answer, "history": history}

    def update_history(state):
        chat._commit(state["history"])
        return {}

    graph = StateGraph(TurnState)
    graph.add_node("prepare", prepare)
    graph.add_node("social", social)
    graph.add_node("tools", tools)
    graph.add_node("retrieve", retrieve)
    graph.add_node("dialogue", dialogue)
    graph.add_node("update_history", update_history)
    graph.add_edge(START, "prepare")
    graph.add_conditional_edges("prepare", route, ["social", "tools", "retrieve"])
    graph.add_edge("social", END)
    graph.add_edge("retrieve", "dialogue")
    graph.add_edge("dialogue", "update_history")
    graph.add_edge("tools", "update_history")
    graph.add_edge("update_history", END)
    return graph.compile()
