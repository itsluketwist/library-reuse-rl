"""Map how a generation ended to this project's shared stop_reason vocabulary."""


def map_stop_reason(finish_reason: str | None) -> str:
    """
    Map "stop" (natural end-of-turn) to "eos" and pass "length" (hit max_tokens) through.
    Shared by vllm and the OpenAI-compatible APIs, which both report these same two
    names. Anything else passes through verbatim so it stays
    visible rather than inflating the overflow count, and a missing reason is "unknown".

    Returns the mapped stop reason.
    """
    if finish_reason is None:
        return "unknown"
    return {"stop": "eos", "length": "length"}.get(finish_reason, finish_reason)
