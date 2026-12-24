import os
import time

from dotenv import load_dotenv
from litellm import completion, RateLimitError
from contracts import LLMResult

load_dotenv(".env", override=True)


def completion_with_retry(
    max_attempts: int = 3,
    initial_delay: float = 20,
    **kwargs
):
    for attempt in range(1, max_attempts + 1):
        try:
            return completion(**kwargs)

        except RateLimitError:
            if attempt == max_attempts:
                raise

            delay = initial_delay * (2 ** (attempt - 1))

            print(
                f"Rate limit reached. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)


def call_llm_result(
    prompt: str,
    max_tokens: int = 1500,
    reasoning_effort: str = "low"
) -> LLMResult:

    start_time = time.perf_counter()

    response = completion_with_retry(
        model=os.environ["LLM_MODEL"],
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort
    )

    elapsed = time.perf_counter() - start_time

    choice = response.choices[0]
    usage = response.usage

    result = LLMResult(
        content=choice.message.content or "",
        model=response.model,
        finish_reason=choice.finish_reason,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
        latency=elapsed
    )

    print("\n--- LLM METRICS ---")
    print(f"Model: {result.model}")
    print(f"Input tokens: {result.input_tokens}")
    print(f"Output tokens: {result.output_tokens}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Latency: {result.latency:.2f} seconds")
    print(f"Finish reason: {result.finish_reason}")
    print(f"Generation complete: {result.is_complete}")
    print("-------------------\n")

    return result


def call_llm(
    prompt: str,
    max_tokens: int = 1500,
    reasoning_effort: str = "low"
) -> str:

    result = call_llm_result(
        prompt=prompt,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort
    )

    return result.content