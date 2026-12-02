import logfire
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from app.config import settings
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    if state["current_query"] == "OFF_TOPIC":
        return "responder"   # skip retrieval; responder returns a fixed refusal
    return "retriever"

workflow.set_entry_point("planner")


# Conditional Edge: Planner -> Router -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder"
    }
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# 4. Compile the Graph
def create_checkpointer():
    """Postgres memory when POSTGRES_URI is set; otherwise in-memory (lost on restart)."""
    if not settings.POSTGRES_URI:
        logfire.warning("⚠️ POSTGRES_URI not set: conversation memory is in RAM and lost on restart.")
        return MemorySaver()
    try:
        # kwargs the LangGraph README requires for Postgres connections
        kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
        pool = ConnectionPool(conninfo=settings.POSTGRES_URI, max_size=10, kwargs=kwargs,
                              timeout=15, check=ConnectionPool.check_connection)
        saver = PostgresSaver(pool)
        try:
            saver.setup()      # creates the tables the first time
        except Exception as e:
            # Two processes starting at once can both try to record the same migration.
            # If the tables are already there, that is fine; anything else is a real error.
            if "checkpoint_migrations_pkey" not in str(e):
                raise
        logfire.info("🗄️ Conversation memory: Postgres (Neon).")
        return saver
    except Exception as e:
        logfire.warning(f"⚠️ Postgres unavailable ({e}); falling back to in-memory memory.")
        return MemorySaver()


checkpointer = create_checkpointer()
rag_agent = workflow.compile(checkpointer=checkpointer)