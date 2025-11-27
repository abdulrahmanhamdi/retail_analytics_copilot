import json
import click
from tqdm import tqdm
from agent.graph_hybrid import run_hybrid_question

@click.command()
@click.option("--batch", required=True, help="Path to input JSONL file")
@click.option("--out", required=True, help="Path to output JSONL file")
def main(batch, out):
    """
    Run the hybrid agent on a batch of questions.
    """
    print(f"Reading questions from {batch}...")

    questions = []
    with open(batch, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    print(f"Found {len(questions)} questions. Processing...")

    results = []
    # Process each question
    for q_item in tqdm(questions):
        try:
            qid = q_item["id"]
            question = q_item["question"]
            format_hint = q_item.get("format_hint", "")

            # Run the agent
            state = run_hybrid_question(question, format_hint, qid=qid)

            # Prepare output object contract
            output_obj = {
                "id": qid,
                "final_answer": state.get("final_answer"),
                "sql": state.get("sql", ""),
                "confidence": state.get("confidence", 0.0),
                "explanation": state.get("explanation", ""),
                "citations": state.get("citations", [])
            }
            results.append(output_obj)

        except Exception as e:
            print(f"Error processing {q_item.get('id')}: {e}")
            # Fallback for error
            results.append({
                "id": q_item.get("id"),
                "error": str(e)
            })

    # Write results
    print(f"Writing results to {out}...")
    with open(out, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res) + "\n")

    print("Done!")

if __name__ == "__main__":
    main()

