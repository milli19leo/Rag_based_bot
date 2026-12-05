"""Extractive answer helper; this module does not call an LLM."""
def generate(context_chunks):
    if not context_chunks:
        return "Not found in dataset"
    first = context_chunks[0]
    if isinstance(first, dict):
        return first.get("answer", "Not found in dataset")
    return str(first).strip() or "Not found in dataset"
