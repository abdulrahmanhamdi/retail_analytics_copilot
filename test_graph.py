from agent.graph_hybrid import run_hybrid_question



question = "What are the top 3 most expensive products? Return a list of names and prices."

format_hint = "list"



state = run_hybrid_question(question, format_hint, qid="test_sql_top_products")



print("---- FINAL ANSWER ----")

print(state.get("final_answer"))



print("\n---- CITATIONS ----")

print(state.get("citations"))



print("\n---- CONFIDENCE ----")

print(state.get("confidence"))



print("\n---- EXPLANATION ----")

print(state.get("explanation"))