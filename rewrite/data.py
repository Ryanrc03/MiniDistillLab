from task import LABELS


RULES = """Rewrite the customer's message in clear, natural, concise English.
Keep the customer's point of view. Fix spelling, grammar, punctuation and awkward
phrasing. Remove only redundant words. If already clear and correct, keep it.
Preserve every fact, request, question, negation, uncertainty and time reference.
Keep amounts and currencies exactly as written and attached to the same actions.
Leave ambiguous details ambiguous. Never infer missing facts or explain the issue.
Return only the rewritten message. No answer, advice, quotes, labels or commentary.

Customer message:
"""


def teacher_prompt(query: str) -> str:
    return RULES + query


def make_row(i: int, query: str, label: int, rewrite: str) -> dict:
    if not 0 <= label < len(LABELS):
        raise ValueError(f"Invalid cached label at {i}")
    return dict(sample_id=i, query=query, intent=list(LABELS)[label], rewrite=rewrite)


def validate_rows(rows: list[dict], queries: list[str]) -> None:
    for i, (row, query) in enumerate(zip(rows, queries, strict=True)):
        if row.get("sample_id") != i or row.get("query") != query:
            raise ValueError(f"Unexpected sample at {i}")
        if row.get("intent") not in LABELS or not isinstance(row.get("rewrite"), str) or not row["rewrite"].strip():
            raise ValueError(f"Invalid target at {i}")
