
# eval_retriever.py

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric
)

from src.reranker import RerankingRetriever
from nvidia_nim_model import NvidiaNIMModel

from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary
)

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"

THRESHOLD = 0.7

# NVIDIA NIM - Nemotron as LLM Judge
JUDGE_MODEL = NvidiaNIMModel()



def run(retriever):

    # 1. LOAD the golden dataset
    goldens = load_goldens(GOLDEN_PATH)
    print(f"\nTotal goldens loaded: {len(goldens)}")

    # 2. RUN the retriever and prepare test cases
    test_cases = []

    for g in goldens:

        retrieved = retriever.invoke(g["query"])

        retrieval_context = [
            doc.page_content for doc in retrieved
        ]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    print(f"Total test cases created: {len(test_cases)}")

    # 3. Configure evaluation metrics using NVIDIA NIM
    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True
        ),

        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True
        ),
    ]

    # 4. RUN EVALUATION IN BATCHES
    all_results = []

    batch_size = 2

    for i in range(0, len(test_cases), batch_size):

        batch = test_cases[i:i + batch_size]

        print(
            f"\nEvaluating batch "
            f"{i // batch_size + 1}/"
            f"{(len(test_cases) + batch_size - 1) // batch_size}"
        )

        result = evaluate(
            test_cases=batch,
            metrics=metrics,
            hyperparameters={
                "retriever": "reranker",
                "embedding_model": "text-embedding-3-large",
                "chunk_size": 1000,
                "chunk_overlap": 150,
                "top_k": 5,
                "judge_model": JUDGE_MODEL.get_model_name(),
                "golden_set": GOLDEN_PATH,
            },
        )

        all_results.extend(result.test_results)

    # 5. SUMMARIZE ALL BATCH RESULTS
    return summarize_by_metric(all_results)


def run_local():
    """Standalone convenience: build the retriever, then run."""

    return run(RerankingRetriever())


if __name__ == "__main__":

    print_summary(
        "retriever",
        run_local()
    )
