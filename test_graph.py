from agent.graph_hybrid import run_hybrid_question

question = "According to the product policy, what is the return window (days) for unopened Beverages? Return an integer."
format_hint = "int"

state = run_hybrid_question(question, format_hint, qid="rag_policy_beverages_return_days")

print("---- FINAL ANSWER ----")
print(state.get("final_answer"))

print("\n---- CITATIONS ----")
print(state.get("citations"))

print("\n---- CONFIDENCE ----")
print(state.get("confidence"))

print("\n---- EXPLANATION ----")
print(state.get("explanation"))
