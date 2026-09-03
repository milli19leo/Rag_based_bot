def generate(context_chunks):
    """
    Rule-based answer:
    Return the most relevant retrieved chunk directly.
    """
    if not context_chunks:
        return "Not found in dataset"


    return context_chunks[0].strip()
