from typing import TypedDict, List, Dict, Any, Optional

import dspy
from langgraph.graph import StateGraph, START, END

from agent.tools.sqlite_tool import SQLiteTool
from agent.rag.retrieval import TfidfRetriever
from agent.dspy_signatures import (
    RouterModule,
    PlannerModule,
    NL2SQLModule,
    SynthesisModule,
)

# -------------------------------------------------------------------
# Configure DSPy to use local Ollama model
# -------------------------------------------------------------------
# Ensure the model name matches what you see in 'ollama list'
# The 'ollama/' prefix tells DSPy which provider to use.
lm = dspy.LM(
    "ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
    api_base="http://localhost:11434",
)
dspy.configure(lm=lm)

# -------------------------------------------------------------------
# Shared tools (DB + RAG + DSPy modules)
# -------------------------------------------------------------------
db = SQLiteTool("data/northwind.sqlite")
retriever = TfidfRetriever(docs_dir="docs")

router_module = RouterModule()
planner_module = PlannerModule()
nl2sql_module = NL2SQLModule()
synthesis_module = SynthesisModule()

# Tables we care about for citations
KNOWN_TABLES = [
    "Orders",
    "Order Details",
    "Products",
    "Customers",
    "Categories",
    "Suppliers",
]


# -------------------------------------------------------------------
# State schema for LangGraph
# -------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    # Input
    id: str
    question: str
    format_hint: str

    # Routing & planning
    route: str
    retrieved_docs: List[Dict[str, Any]]
    plan: Dict[str, Any]

    # SQL-related
    schema: Dict[str, Any]
    sql: str
    sql_result: Dict[str, Any]
    attempts: int
    error: Optional[str]
    tables_used: List[str]

    # Output
    final_answer: Any
    citations: List[str]
    confidence: float
    explanation: str


# -------------------------------------------------------------------
# Helper: detect which tables are used in the SQL (for citations)
# -------------------------------------------------------------------
def infer_tables_from_sql(sql: str) -> List[str]:
    sql_lower = sql.lower()
    used: List[str] = []
    for t in KNOWN_TABLES:
        if t.lower() in sql_lower:
            used.append(t)
    return used


# -------------------------------------------------------------------
# Nodes with Debug Prints
# -------------------------------------------------------------------
def router_node(state: AgentState) -> AgentState:
    """Decide: rag / sql / hybrid."""
    print(f"\n[🔄 Router] Analyzing question: {state['question']}")
    question = state["question"]
    route = router_module(question)
    print(f"[👉 Route Selected] {route}")
    return {**state, "route": route}


def retriever_node(state: AgentState) -> AgentState:
    """Retrieve top-k doc chunks if route is rag or hybrid."""
    print("\n[🔍 Retriever] Searching documents...")
    route = state.get("route")
    if route in ("rag", "hybrid"):
        docs = retriever.retrieve(state["question"], k=5)
    else:
        docs = []
    
    print(f"[📄 Docs Found] {len(docs)} chunks")
    return {**state, "retrieved_docs": docs}


def planner_node(state: AgentState) -> AgentState:
    """Use DSPy planner to extract constraints (dates, categories, KPI...)."""
    print("\n[🧠 Planner] Creating execution plan...")
    question = state["question"]
    retrieved_docs = state.get("retrieved_docs", [])
    plan = planner_module(question, retrieved_docs)
    if plan is None:
        plan = {}
    
    print(f"[📝 Plan] {plan}")
    return {**state, "plan": plan}


def schema_node(state: AgentState) -> AgentState:
    """If SQL or hybrid, introspect DB schema."""
    print("\n[🗄️ Schema] Loading database schema...")
    route = state.get("route")
    if route in ("sql", "hybrid"):
        schema = db.get_schema_summary()
    else:
        schema = {}
    return {**state, "schema": schema}


def nl2sql_node(state: AgentState) -> AgentState:
    """Generate SQL from NL question + plan + schema."""
    print("\n[💻 NL2SQL] Generating SQL query...")
    route = state.get("route")
    if route not in ("sql", "hybrid"):
        return {**state, "sql": ""}

    question = state["question"]
    plan = state.get("plan", {})
    schema = state.get("schema", {})

    # Generate raw SQL from LLM
    raw_sql = nl2sql_module(question, plan, db_schema=schema) or ""
    
    # --- CLEANING LOGIC START ---
    # 1. Remove markdown code blocks if present
    clean_sql = raw_sql.replace("```sql", "").replace("```", "")
    
    # 2. Split by semicolon and take only the first part (the actual query)
    if ";" in clean_sql:
        clean_sql = clean_sql.split(";")[0]
        
    # 3. Strip whitespace
    clean_sql = clean_sql.strip()
    # --- CLEANING LOGIC END ---

    print(f"[⌨️ SQL Generated] {clean_sql}")
    return {**state, "sql": clean_sql}


def executor_node(state: AgentState) -> AgentState:
    """Execute SQL on SQLite DB and capture result."""
    print("\n[⚙️ Executor] Running SQL on database...")
    sql = state.get("sql", "").strip()
    attempts = state.get("attempts", 0) + 1

    if not sql:
        new_state: AgentState = {
            **state,
            "attempts": attempts,
            "sql_result": {
                "success": False,
                "error": "Empty SQL",
                "columns": [],
                "rows": [],
            },
            "error": "Empty SQL",
        }
        print("[❌ Error] Empty SQL generated.")
        return new_state

    res = db.execute_select(sql)
    print(f"[📊 SQL Result] Success: {res.get('success')}, Rows: {len(res.get('rows', []))}")

    new_state: AgentState = {
        **state,
        "attempts": attempts,
        "sql_result": res,
    }

    if res.get("success"):
        new_state["error"] = None
        new_state["tables_used"] = infer_tables_from_sql(sql)
    else:
        print(f"[❌ SQL Error] {res.get('error')}")
        new_state["error"] = res.get("error", "Unknown SQL error")

    return new_state


def synthesizer_node(state: AgentState) -> AgentState:
    """
    Use DSPy synthesis module to produce final answer.
    """
    print("\n[✍️ Synthesizer] Formulating final answer...")
    question = state["question"]
    plan = state.get("plan", {})
    sql = state.get("sql", "")
    sql_result = state.get("sql_result", {})
    rows = sql_result.get("rows", [])
    retrieved_docs = state.get("retrieved_docs", [])
    format_hint = state["format_hint"]

    answer, synth_citations = synthesis_module(
        question=question,
        plan=plan,
        sql=sql,
        rows=rows,
        retrieved_docs=retrieved_docs,
        format_hint=format_hint,
    )
    
    print("[✅ Done] Answer generated.")

    citations_set = set(synth_citations or [])
    for t in state.get("tables_used", []):
        citations_set.add(t)
    for doc in retrieved_docs:
        cid = doc.get("chunk_id")
        if cid:
            citations_set.add(cid)

    route = state.get("route")
    sql_success = sql_result.get("success", False)
    num_rows = len(rows)

    if route in ("sql", "hybrid") and sql_success and num_rows > 0:
        conf = 0.9 if state.get("attempts", 1) == 1 else 0.8
    elif route in ("sql", "hybrid") and not sql_success:
        conf = 0.4
    else:
        conf = 0.7

    if route == "hybrid":
        explanation = "Answered using a hybrid of document RAG and SQL over the Northwind database."
    elif route == "sql":
        explanation = "Answered using SQL over the Northwind database."
    else:
        explanation = "Answered using RAG over the local documentation."

    return {
        **state,
        "final_answer": answer,
        "citations": sorted(citations_set),
        "confidence": conf,
        "explanation": explanation,
    }


# -------------------------------------------------------------------
# Conditional edge helpers (for repair loop & routing)
# -------------------------------------------------------------------
def route_after_router(state: AgentState) -> str:
    route = state.get("route")
    if route in ("rag", "hybrid"):
        return "with_retriever"
    return "no_retriever"


def route_after_planner(state: AgentState) -> str:
    route = state.get("route")
    if route in ("sql", "hybrid"):
        return "needs_sql"
    return "rag_only"


def after_executor(state: AgentState) -> str:
    route = state.get("route")
    if route not in ("sql", "hybrid"):
        return "to_synth"

    attempts = state.get("attempts", 0)
    sql_result = state.get("sql_result", {})
    success = sql_result.get("success", False)

    if success or attempts >= 2:
        return "to_synth"

    print("[🔄 Retry] SQL failed, retrying generation...")
    return "retry_sql"


# -------------------------------------------------------------------
# Build & expose the graph
# -------------------------------------------------------------------
def build_hybrid_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("schema", schema_node)
    workflow.add_node("nl2sql", nl2sql_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "router")

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "with_retriever": "retriever",
            "no_retriever": "planner",
        },
    )

    workflow.add_edge("retriever", "planner")

    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "needs_sql": "schema",
            "rag_only": "synthesizer",
        },
    )

    workflow.add_edge("schema", "nl2sql")
    workflow.add_edge("nl2sql", "executor")

    workflow.add_conditional_edges(
        "executor",
        after_executor,
        {
            "retry_sql": "nl2sql",
            "to_synth": "synthesizer",
        },
    )

    workflow.add_edge("synthesizer", END)

    return workflow.compile()


hybrid_app = build_hybrid_graph()


def run_hybrid_question(question: str, format_hint: str, qid: str = "ad-hoc") -> AgentState:
    initial_state: AgentState = {
        "id": qid,
        "question": question,
        "format_hint": format_hint,
        "attempts": 0,
    }
    final_state: AgentState = hybrid_app.invoke(initial_state)
    return final_state