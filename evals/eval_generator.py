"""
evals/eval_generator.py
Component-level evaluation of the GENERATOR, in isolation (golden context).

    python -m evals.eval_generator
"""

import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from evals.nim_judge import NvidiaNIMModel   # keep first: sets DeepEval timeouts

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate, NVIDIA_GENERATOR_MODEL
from evals.harness import load_goldens, summarize_by_metric, print_summary

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7
MAX_CONCURRENT = 2

JUDGE_MODEL = NvidiaNIMModel()

ABSTENTION_PREFIX = "i don't have enough information"


def is_abstention(answer: str) -> bool:
    return answer.strip().lower().startswith(ABSTENTION_PREFIX)


def run():
    goldens = load_goldens(GOLDEN_PATH)
    print(f"\nTotal goldens loaded: {len(goldens)}")

    test_cases = []
    abstained = []
    for i, g in enumerate(goldens, start=1):
        print(f"Generating answer {i}/{len(goldens)}")
        context = g["ideal_context"]
        answer = generate(g["query"], context)

        if not answer or not answer.strip():
            print(f"  WARNING: empty answer for golden {i}: {g['query']!r}")
            continue   # skip it (or retry, see below)

        if is_abstention(answer):
            abstained.append((i, g["query"]))
            print(f"  ABSTAINED for golden {i}: {g['query']!r}")
            continue

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    if abstained:
        print(f"\n{len(abstained)} abstention(s) excluded from metric scoring:")
        for i, query in abstained:
            print(f"  - golden {i}: {query}")

    if not test_cases:
        print("\nNo answerable test cases to evaluate.")
        return {}

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
            penalize_ambiguous_claims=True,
        ),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    print(f"\nGenerator model: {NVIDIA_GENERATOR_MODEL}")
    print(f"Judge model:     {JUDGE_MODEL.get_model_name()}")

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(
            run_async=True,
            max_concurrent=MAX_CONCURRENT,
            throttle_value=1,
        ),
        hyperparameters={
            "generator_model": NVIDIA_GENERATOR_MODEL,
            "judge_model": JUDGE_MODEL.get_model_name(),
            "golden_set": GOLDEN_PATH,
            "abstentions": len(abstained),
        },
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())