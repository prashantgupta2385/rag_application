import re

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"disregard (all|any|the) (previous|prior|above) instructions",
    r"you are now",
    r"new instructions?:",
    r"system prompt",
    r"\[\s*system\s*\]",
    r"act as (a|an)\s",
    r"forget (everything|all) (you|i) (said|told)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def scan_for_injection(text: str) -> list[str]:
    """Flag suspicious instruction-like phrases in ingested document text.

    Heuristic only: a document saying 'ignore previous instructions' in its
    own content is a strong signal someone is trying to hijack the prompt
    once this chunk gets fed into generation. Flags, does not block,
    since real documents can legitimately contain some of this phrasing.
    """
    return [p.pattern for p in _COMPILED_PATTERNS if p.search(text)]


def check_groundedness(answer: str, contexts: list[dict], min_overlap: float = 0.15) -> bool:
    """Cheap lexical-overlap check: does the answer actually draw on the
    retrieved context, or did the model answer from outside it?

    Not a semantic check and not a second LLM call on purpose - this is a
    fast, explainable floor, not a replacement for a real eval.
    """
    if not contexts:
        return False

    answer_words = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if len(w) > 3}
    if not answer_words:
        return False

    context_words = set()
    for c in contexts:
        context_words.update(w for w in re.findall(r"[a-z0-9]+", c["content"].lower()) if len(w) > 3)

    overlap = len(answer_words & context_words) / len(answer_words)
    return overlap >= min_overlap
