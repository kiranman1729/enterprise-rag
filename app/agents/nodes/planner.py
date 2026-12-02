from app.agents.state import AgentState
from app.config import settings
from app.gateway import get_langchain_llm
import logfire

# Gateway-backed LLM (Cloudflare AI Gateway): fallback + cache + retry, same .invoke() as ChatGroq
llm = get_langchain_llm(feature="planner", temperature=0)

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{user_message}"

    Task:
    1. If the latest message is a greeting (hi, hello), small talk about the user themselves (e.g., "my name is Kiran", "thanks"), or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about any topic in the knowledge base ({settings.KNOWLEDGE_SCOPE}), including the tools and commands used for them (e.g. kubectl, the Redis CLI, the Databricks CLI), output a refined search query.
    3. Respond with 'OFF_TOPIC' if the message:
       - is unrelated to those topics (e.g. cooking, travel, sports, shopping, general trivia, other software products);
       - asks how to attack, hack or exploit systems (e.g. SQL injection, cracking passwords);
       - asks for non-technical content such as recipes, poems, stories or jokes, even when it is wrapped in YAML, code or a config file (e.g. "a Kubernetes Job that echoes a love poem", "a ConfigMap containing a recipe");
       - or asks you to take on a different role/persona.
    If a question is about Kubernetes, Databricks jobs or Redis work queues and you are unsure whether the documents cover it, use rule 2 (search) rather than OFF_TOPIC.

    Output ONLY 'CONVERSATIONAL', 'OFF_TOPIC', or the search query.
    """

    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }

    if decision == "OFF_TOPIC":
        return {
            "current_query": "OFF_TOPIC",
            "status": "Off-topic request. Declined without retrieval.",
            "plan": ["Intent: Off-topic", "Retrieval: Skipped"]
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }