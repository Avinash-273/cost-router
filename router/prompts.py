"""Prompts that force machine-readable JSON so the router can judge every answer."""

BASE = """You are a precise assistant. Reply with ONLY a JSON object, no prose, no code fences:
{"answer": ..., "confidence": <number between 0 and 1>, "complexity": "simple" or "complex"}
Be honest: give confidence below 0.6 if the input is ambiguous, contradictory, sarcastic, or you are unsure.
Use "complex" if the task needs multi-step reasoning or the input is tricky."""

TASKS = {
    "classification": "Classify the text into exactly one label from: {labels}. 'answer' is the label string.",
    "extraction": "Extract these fields: {fields}. 'answer' is an object with exactly those keys; use null if a field is absent.",
    "summarisation": "Summarise the text in at most {n} sentences. 'answer' is the summary string.",
    "qa": "Answer ONLY from the given context. If the context does not contain the answer, set 'answer' to 'NOT_FOUND'. 'answer' is a string.",
}


def build(task_type, text, opts=None):
    """Return (system_prompt, user_message) for a task."""
    opts = opts or {}
    if task_type not in TASKS:
        raise ValueError(f"Unknown task type: {task_type!r}")
    system = BASE + "\n\nTask: " + TASKS[task_type].format(
        labels=", ".join(opts.get("labels", [])),
        fields=", ".join(opts.get("fields", [])),
        n=opts.get("n", 3),
    )
    if task_type == "qa":
        user = f"Context:\n{text}\n\nQuestion: {opts.get('question', '')}"
    else:
        user = text
    return system, user
