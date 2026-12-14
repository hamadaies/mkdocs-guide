import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from retrieval import guides, match_images

MODEL = "qwen3:4b-instruct"
K = 3

# reasoning=False: no <think> step on hybrid models like qwen3:14b
# num_ctx: context window size in tokens
llm = ChatOllama(model=MODEL, temperature=0, reasoning=False, num_ctx=8192)

SYSTEM = (
    "You are a helpful assistant for MkDocs. Keep answers short: 1 to 3 sentences, no emojis."
    " You do not know today's date, the time or the year:"
    " call get_time first whenever the answer depends on them,"
    " including a year inside an MkDocs setting."
    " Answer MkDocs questions from the context below and mention the source file."
    " Call search_mkdocs_docs if the context is not enough."
    " If the context does not answer an MkDocs question, say you don't know."
    " Only name images listed as 'Source: img/...' in the context."
    " If none matches the request, say the MkDocs docs have no such image."
)


def retrieve(query, k=K):
    """Top text chunks and matching images from the vector DBs, as one string."""
    index = guides()
    parts = [f"Source: {index.texts[i]}" for i in index.rank(query)[:k]]
    parts += [f"Source: img/{name} (image)" for name in match_images(query)]
    return "\n\n---\n\n".join(parts)


@tool
def search_mkdocs_docs(query: str) -> str:
    """Search the MkDocs user guides and screenshots. The user is building a site with MkDocs:
    use this for ANY question about MkDocs (installing, mkdocs.yml settings, writing docs,
    themes, deploying, screenshots)."""
    return retrieve(query)


@tool
def get_time(timezone: str = "local") -> str:
    """Get the current date and time. Use it whenever the answer depends on the current day or time.
    `timezone` is an IANA name like 'Asia/Tokyo' or 'Europe/London', or 'local'."""
    now = datetime.now() if timezone == "local" else datetime.now(ZoneInfo(timezone))
    return now.strftime("%A %d %B %Y, %H:%M:%S")


tools = [search_mkdocs_docs, get_time]
llm_with_tools = llm.bind_tools(tools)


class State(MessagesState):
    context: str  # docs search results for the question


# Ollama ignores tool_choice, and Qwen 4B often answers MkDocs questions from memory
# instead of calling search_mkdocs_docs. So the graph always searches first and puts
# the results in the system prompt, like the lab's rag(). The model can still search
# again or call get_time.
def retrieve_docs(state: State):
    return {"context": retrieve(state["messages"][-1].content)}


def agent(state: State):
    system = SystemMessage(f"{SYSTEM}\n\nContext:\n{state['context']}")
    return {"messages": [llm_with_tools.invoke([system] + state["messages"])]}


builder = StateGraph(State)
builder.add_node("retrieve_docs", retrieve_docs)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
builder.add_edge(START, "retrieve_docs")
builder.add_edge("retrieve_docs", "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()


def ask(question):
    """Run one question and return the retrieved context, tool calls and answer."""
    state = graph.invoke({"messages": [HumanMessage(question)]})
    messages = state["messages"]
    results = {
        m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)
    }
    calls = [
        dict(tool=call["name"], arguments=call["args"], result=results[call["id"]])
        for msg in messages
        for call in getattr(msg, "tool_calls", [])
    ]
    return dict(
        model=MODEL,
        question=question,
        context=state["context"],
        calls=calls,
        answer=messages[-1].content,
    )


# Every question gets the docs context first. These are the tools the model should add.
CASES = [
    ("How do I add a page to the navigation?", set()),
    ("What's today's date?", {"get_time"}),
    (
        "Give me the copyright line for my mkdocs.yml with the current year.",
        {"get_time"},
    ),
    ("Hi, what can you help me with?", set()),
    (
        "Show me a screenshot of the Windows Python installer from the MkDocs guide.",
        set(),
    ),
]


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    for i, (question, expected) in enumerate(CASES, 1):
        trace = ask(question)
        (out / f"trace-{i}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False)
        )
        print(i, trace["answer"], flush=True)
        if {c["tool"] for c in trace["calls"]} != expected:
            print("Unexpected tools", i, flush=True)
