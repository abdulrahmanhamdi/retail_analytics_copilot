# Retail Analytics Copilot 🛒🤖

A local, private AI agent built with **LangGraph** and **DSPy** that
answers retail analytics questions using a hybrid approach (RAG + SQL).
It runs entirely on local consumer hardware using **Ollama (Phi-3.5)**.

## 📂 Project Structure

The project follows a modular architecture separating the agent logic,
tools, and data:

``` text
retail_analytics_copilot/
├── agent/
│   ├── dspy_signatures.py    # DSPy signatures & modules (Router, Planner, NL2SQL)
│   ├── graph_hybrid.py       # Main LangGraph logic (Nodes, Edges, Repair Loop)
│   ├── rag/
│   │   └── retrieval.py      # TF-IDF Retriever for local Markdown docs
│   └── tools/
│       └── sqlite_tool.py    # SQLite interface with schema introspection
├── data/
│   └── northwind.sqlite      # The Northwind database (with compatibility views)
├── docs/                     # RAG Knowledge Base
│   ├── catalog.md
│   ├── kpi_definitions.md
│   ├── marketing_calendar.md
│   └── product_policy.md
├── outputs_hybrid.jsonl      # Final batch evaluation results
├── run_agent_hybrid.py       # CLI entrypoint for batch processing
└── requirements.txt          # Python dependencies
```

## 🏗️ Graph Architecture

The agent is implemented as a stateful `LangGraph` workflow designed for
resilience:

1.  **Router Node:** Classifies the user query into `rag`, `sql`, or
    `hybrid` using a DSPy predictor.
2.  **Planner & Retriever:**
    -   Fetches relevant chunks from `docs/` using TF-IDF.\
    -   Extracts constraints (dates, categories) to guide the SQL
        generation.
3.  **NL2SQL Node:** Generates SQLite-compatible queries based on the
    schema and plan.
    -   *Self-Correction:* Includes a cleaning step to strip markdown
        and extra text from the LLM output.
4.  **Executor Node:** Runs the query against `northwind.sqlite`.
    -   *Repair Loop:* If SQL fails (e.g., column not found), the graph
        loops back to `NL2SQL` (up to 2 times) with error feedback to
        fix the query.
5.  **Synthesizer Node:** Combines SQL results (structured data) and
    Retrieved Docs (unstructured text) to generate a final answer with
    strict type adherence and citations.

## 🚀 DSPy Optimization & Model Tuning

The system is optimized to run on a **local Phi-3.5 model (3.8B
parameters)** with limited VRAM (4GB).

### Key Optimizations:

-   **Router & NL2SQL:** Switched from `dspy.ChainOfThought` to
    `dspy.Predict`.
    -   *Reason:* The CoT signature caused "hallucination loops" and
        JSON parsing errors on the small model during long batch runs.\
    -   *Result:* **100% Completion Rate** (successfully recovering from
        failures in initial tests).
-   **Prompt Engineering:** Simplified input signatures to use strings
    instead of complex Pydantic objects, reducing token overhead and
    parsing failures.

## ⚖️ Assumptions & Configuration

-   **Database Views:** Created SQL views (e.g., `OrderDetails` mapping
    to `"Order Details"`) to handle space-separated table names which
    confuse small LLMs.
-   **Cost Approximation:** As per requirements, `CostOfGoods` is
    approximated as **70% of UnitPrice** where cost data is unavailable.
-   **Environment:** Tested on **WSL 2 (Ubuntu)** with NVIDIA GTX 1050
    Ti.

## 🛠️ How to Run

1.  **Install Dependencies:** `bash     pip install -r requirements.txt`
2.  **Ensure Ollama is running:**
    `bash     ollama serve     # Make sure phi3.5:3.8b-mini-instruct-q4_K_M is pulled`
3.  **Run the Evaluation Batch:**
    `bash     python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl`
