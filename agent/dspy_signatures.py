from typing import List, Dict, Any, Optional
import dspy

# --------------------------------------------------------------
# 1) Router Signature
# --------------------------------------------------------------
class RouterSignature(dspy.Signature):
    """
    Classifies user question into:
    - 'rag' (for textual policies, general knowledge)
    - 'sql' (for database queries about orders, products, customers)
    - 'hybrid' (needs both text and data)
    """
    question: str = dspy.InputField()
    route: str = dspy.OutputField(desc="One of: rag, sql, hybrid")


# --------------------------------------------------------------
# 2) Planner Signature
# --------------------------------------------------------------
class PlannerSignature(dspy.Signature):
    """
    Extracts constraints from question + retrieved docs.
    """
    question: str = dspy.InputField()
    retrieved_docs: str = dspy.InputField(desc="Content of retrieved documents") # Changed to str for safety
    plan: str = dspy.OutputField(desc="Step by step execution plan") # Changed to str


# --------------------------------------------------------------
# 3) NL → SQL Generator (SIMPLIFIED)
# --------------------------------------------------------------
class NL2SQLSignature(dspy.Signature):
    """
    Converts natural language question + schema -> SQL query.
    Output ONLY the SQL string.
    """
    question: str = dspy.InputField()
    plan: str = dspy.InputField()
    # غيرنا النوع إلى str لتجنب أخطاء Pydantic وتسهيل الأمر على الموديل
    db_schema: str = dspy.InputField(desc="The database schema (tables and columns)")   
    sql: str = dspy.OutputField(desc="Valid SQLite query only")


# --------------------------------------------------------------
# 4) Synthesizer
# --------------------------------------------------------------
class SynthesisSignature(dspy.Signature):
    """
    Takes planner output + SQL rows + retrieved docs
    → structured answer matching format_hint.
    """
    question: str = dspy.InputField()
    plan: str = dspy.InputField()
    sql: str = dspy.InputField()
    rows: str = dspy.InputField(desc="String representation of SQL results") # Changed to str
    retrieved_docs: str = dspy.InputField() # Changed to str
    format_hint: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Final answer to the user")
    citations: str = dspy.OutputField(desc="Comma separated list of sources")


# --------------------------------------------------------------
# 5) Modules
# --------------------------------------------------------------

class RouterModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.model = dspy.ChainOfThought(RouterSignature)

    def forward(self, question: str) -> str:
        pred = self.model(question=question)
        return pred.route


class PlannerModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.model = dspy.ChainOfThought(PlannerSignature)

    def forward(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Convert list of docs to simple string to avoid parsing errors
        docs_str = "\n".join([d.get('text', '') for d in retrieved_docs])
        pred = self.model(question=question, retrieved_docs=docs_str)
        # Return as a simple dict wrapper since graph expects a dict
        return {"steps": pred.plan}

class RouterModule(dspy.Module):
    """
    DSPy-powered classifier model based on RouterSignature.
    """

    def __init__(self):
        super().__init__()
        self.model = dspy.Predict(RouterSignature)

    def forward(self, question: str) -> str:
        pred = self.model(question=question)
        return pred.route.strip().split()[0].lower()

class NL2SQLModule(dspy.Module):
    def __init__(self):
        super().__init__()
        # ⚠️ CRITICAL CHANGE: Use Predict instead of ChainOfThought
        # This prevents the model from generating long "reasoning" that breaks JSON
        self.model = dspy.Predict(NL2SQLSignature)

    def forward(self, question: str, plan: Dict[str, Any], db_schema: Dict[str, Any]) -> str:
        # Convert inputs to strings manually to ensure stability
        plan_str = str(plan)
        schema_str = str(db_schema)
        
        pred = self.model(question=question, plan=plan_str, db_schema=schema_str)
        return pred.sql


class SynthesisModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.model = dspy.ChainOfThought(SynthesisSignature)

    def forward(
        self,
        question: str,
        plan: Dict[str, Any],
        sql: str,
        rows: List[Dict[str, Any]],
        retrieved_docs: List[Dict[str, Any]],
        format_hint: str
    ):
        # Flatten inputs to strings
        plan_str = str(plan)
        rows_str = str(rows)
        docs_str = "\n".join([d.get('text', '') for d in retrieved_docs])

        pred = self.model(
            question=question,
            plan=plan_str,
            sql=sql,
            rows=rows_str,
            retrieved_docs=docs_str,
            format_hint=format_hint
        )
        
        # Parse citations manually if it's a string
        citations = pred.citations.split(',') if hasattr(pred, 'citations') else []
        citations = [c.strip() for c in citations]
        
        return pred.answer, citations
