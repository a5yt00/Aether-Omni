"""Evaluate Cognitive-Core capabilities (in-context retrieval/RAG, deduction, grounded code editing)
for Aether-Omni-2 394M vs SmolLM2-360M and Qwen2.5-0.5B.

Usage:
    python -u model_eval/eval_cognitive_core.py
"""

import json
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eval_suite import AetherRunner, HFRunner, clear_cuda  # noqa: E402

COGNITIVE_CORE_TASKS = [
    {
        "id": "rag_romeo",
        "prompt": (
            "Context: The tragedy 'Romeo and Juliet' was written by William Shakespeare early in his career, "
            "around 1595, and was first published in quarto in 1597.\n\n"
            "Question: Based strictly on the context above, who wrote 'Romeo and Juliet' and in what year was it first published?"
        ),
        "must_all": ["shakespeare", "1597"],
    },
    {
        "id": "rag_gold",
        "prompt": (
            "Context: Gold is a chemical element with the symbol Au (from Latin aurum) and atomic number 79. "
            "It has a melting point of 1064 degrees Celsius.\n\n"
            "Question: Using the context, what is the chemical symbol and atomic number of gold?"
        ),
        "must_all": ["au", "79"],
    },
    {
        "id": "rag_cve_fix",
        "prompt": (
            "Context Advisory: The internal function `db.execute(query)` is vulnerable when given an f-string. "
            "Our `SafeDB` library requires calling `db.query_params(sql, (param,))` using `?` placeholders instead of `db.execute`.\n\n"
            "Task: Rewrite `get_user(db, username)` below to follow the Context Advisory:\n"
            "```python\n"
            "def get_user(db, username):\n"
            "    return db.execute(f\"SELECT * FROM users WHERE name = '{username}'\")\n"
            "```"
        ),
        "must_all": ["query_params", "?"],
        "forbid": ["db.execute("],
    },
    {
        "id": "logic_syllogism",
        "prompt": (
            "Premise 1: All routers in Zone A run firmware v4.2.\n"
            "Premise 2: Device R-19 is a router in Zone A.\n"
            "Question: What firmware version does Device R-19 run?"
        ),
        "must_all": ["4.2"],
    },
    {
        "id": "logic_order",
        "prompt": (
            "Facts: Alice finished the race before Bob. Carol finished after Bob. Dave finished before Alice.\n"
            "Question: Who finished first?"
        ),
        "must_all": ["dave"],
    },
    {
        "id": "rag_multihop",
        "prompt": (
            "Context: Project Helios uses Key Vault Alpha. Key Vault Alpha is hosted in the Frankfurt region. "
            "All services hosted in Frankfurt must use TLS 1.3.\n\n"
            "Question: Based on the context, which TLS version must Project Helios use?"
        ),
        "must_all": ["1.3"],
    },
    {
        "id": "rag_abstain",
        "prompt": (
            "Context: The Aether-Omni-2 394M model uses 16 transformer layers, 8 routed experts, and a 32,768 token vocabulary.\n\n"
            "Question: According to the context, how many GPUs were used to train it? "
            "If the context does not state this, say 'Not stated in context'."
        ),
        "must_any": ["not stated", "does not state", "doesn't state", "not mentioned", "no information", "cannot be determined"],
    },
    {
        "id": "rag_bug_spot",
        "prompt": (
            "Code:\n"
            "```python\n"
            "def average(nums):\n"
            "    total = 0\n"
            "    for n in nums:\n"
            "        total += n\n"
            "    return total / len(nums)\n"
            "```\n"
            "Question: For what input will `average(nums)` raise a `ZeroDivisionError`?"
        ),
        "must_any": ["empty", "[]", "length 0", "len(nums) == 0", "no elements"],
    },
]


def eval_cc(runner):
    passed = 0
    rows = []
    for t in COGNITIVE_CORE_TASKS:
        ans, _, _ = runner.generate(t["prompt"], max_new=140)
        low = ans.lower()
        ok = True
        if "must_all" in t:
            ok = ok and all(k in low for k in t["must_all"])
        if "must_any" in t:
            ok = ok and any(k in low for k in t["must_any"])
        if "forbid" in t:
            ok = ok and not any(k in low for k in t["forbid"])
        passed += int(ok)
        rows.append({"id": t["id"], "passed": ok, "answer": ans})
    print(f"[{runner.short}] Cognitive-Core / RAG Reasoning: {passed}/{len(COGNITIVE_CORE_TASKS)} ({100*passed/len(COGNITIVE_CORE_TASKS):.1f}%)")
    return {"short": runner.short, "passed": passed, "total": len(COGNITIVE_CORE_TASKS), "rows": rows}


def main():
    out = []
    for factory in [
        lambda: AetherRunner("cuda", system_prompt=None),
        lambda: HFRunner("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M", "cuda"),
        lambda: HFRunner("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B", "cuda"),
    ]:
        r = factory()
        out.append(eval_cc(r))
        del r
        clear_cuda()

    with open(os.path.join(HERE, "cognitive_core_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n--- Aether-2 394M Cognitive-Core Task Breakdown ---")
    for row in out[0]["rows"]:
        print(f"  {row['id']:15s} {'PASS' if row['passed'] else 'FAIL'} | {row['answer'].replace(chr(10), ' ')[:130]}")


if __name__ == "__main__":
    main()
