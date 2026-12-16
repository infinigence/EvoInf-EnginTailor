"""Agent-workload fixture: the multi-turn expense-summary task.

The context-sweep preparation step parses this file, takes the module-level
`CASES` literal, and uses `CASES["expenses"]["inputs"]` as the tool result in
the long-context agent messages. The records are synthetic; nothing here is
copied from a real ledger.

Proposed path in the public repository:
    targets/qwen35-4b-dlite-m4-bf16-v1/corpus/practical_cases.py
"""

CASES = {
    "expenses": {
        "revision": "expenses-v1", "output": "expenses.json",
        "inputs": {
            "transactions.csv": (
                "id,date,description,category,currency,amount,status\n"
                "t01,2026-10-19,Metro pass,transport,CNY,120.00,posted\n"
                "t02,2026-10-19,Team lunch,meals,CNY,86.35,posted\n"
                "t03,2026-10-20,Cloud storage,software,CNY,29.90,posted\n"
                "t04,2026-10-20,Taxi refund,transport,CNY,-18.50,posted\n"
                "t05,2026-10-21,Coffee,meals,CNY,12.80,pending\n"
                "t06,2026-10-21,Train booking,transport,USD,44.00,posted\n"
                "t07,2026-10-21,Notebook,office,CNY,16.00,posted\n"
                "t08,2026-10-22,Dinner,meals,CNY,43.65,posted\n"
                "t09,2026-10-22,Editor subscription,software,CNY,55.10,posted\n"
            ),
            "expense-rules.txt": (
                "Summarize posted CNY transactions in transport, meals, and software only.\n"
                "Include negative refunds. Exclude pending rows, other currencies, and other categories.\n"
                "Convert amounts to integer cents exactly. Do not round. Preserve source order for included IDs.\n"
                "Write exactly currency, included_rows, category_totals_cents, and total_cents.\n"
                "currency is CNY. included_rows is a list of transaction IDs.\n"
                "category_totals_cents maps transport, meals, and software to integer totals.\n"
                "total_cents is the integer sum across those categories.\n"
            ),
        },
        "expected": {"currency": "CNY", "included_rows": ["t01", "t02", "t03", "t04", "t08", "t09"],
                     "category_totals_cents": {"transport": 10150, "meals": 13000, "software": 8500},
                     "total_cents": 31650},
    },
}
