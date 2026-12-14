from graphviz import Digraph

from agent import graph

g = graph.get_graph()
d = Digraph(graph_attr={"rankdir": "LR", "pad": ".3", "bgcolor": "#f7f6ef"})
d.attr(
    "node",
    shape="box",
    style="rounded,filled",
    fontname="Helvetica",
    fillcolor="#ffffff",
    color="#155443",
    margin=".22,.15",
)
labels = {
    "__start__": "Question",
    "__end__": "Answer",
    "retrieve_docs": "retrieve_docs\nsearch the guide",
    "agent": "Qwen 3",
    "tools": "search_mkdocs_docs\nget_time",
}
for node in g.nodes:
    d.node(node, labels[node])
for edge in g.edges:
    label = (
        "tool calls"
        if edge.target == "tools"
        else "results"
        if edge.source == "tools"
        else ""
    )
    d.edge(
        edge.source,
        edge.target,
        label=label,
        color="#155443",
        fontname="Helvetica",
        fontsize="11",
    )
d.render("results/graph", format="png", cleanup=True)
