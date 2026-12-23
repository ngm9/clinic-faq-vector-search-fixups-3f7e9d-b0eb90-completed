"""Run the team's question set against the current handbook and report how the helper does.

Answerable questions list the policies that answer them; the rest list none,
because the handbook does not cover them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from clinic_search import CURRENT_HANDBOOK, VectorStore, answer_query, index_documents, load_documents

QUESTIONS = os.path.join(HERE, "eval", "questions.json")


def evaluate(questions, k=3, handbook=CURRENT_HANDBOOK):
    store = VectorStore()
    try:
        index_documents(store, load_documents(handbook))
        rows = []
        for item in questions:
            result = answer_query(item["question"], top_k=k, store=store)
            found = sorted({r["doc_id"] for r in result["results"]})
            expected = set(item["expected"])
            if expected:
                ok = len(expected & set(found)) / len(expected)
            else:
                ok = 0.0 if result["found"] else 1.0
            rows.append({"question": item["question"], "expected": sorted(expected),
                         "found": found, "ok": ok})
    finally:
        store.close()
    answerable = [r for r in rows if r["expected"]]
    unanswerable = [r for r in rows if not r["expected"]]
    recall = sum(r["ok"] for r in answerable) / len(answerable) if answerable else 0.0
    declined = sum(r["ok"] for r in unanswerable)
    return recall, int(declined), len(unanswerable), rows


if __name__ == "__main__":
    with open(QUESTIONS, encoding="utf-8") as fh:
        questions = json.load(fh)["questions"]
    recall, declined, total_oos, rows = evaluate(questions)
    for r in rows:
        mark = "ok  " if r["ok"] == 1 else "MISS"
        want = ", ".join(r["expected"]) or "no policy"
        got = ", ".join(r["found"]) or "no policy"
        print(f"{mark}  {r['question']}\n      expected: {want} | returned: {got}")
    print(f"\nrecall@3 on answerable questions: {recall:.2f}")
    print(f"questions outside the handbook declined: {declined} of {total_oos}")
