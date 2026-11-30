
# evals/eval_retriever.py

import os
import json
import time
import asyncio

from dotenv import load_dotenv

# Load environment variables before DeepEval imports
load_dotenv()



# DeepEval timeout configuration
os.environ.setdefault(
    "DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "3600"
)

os.environ.setdefault(
    "DEEPEVAL_TASK_GATHER_BUFFER_SECONDS_OVERRIDE", "300"
)
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "600"     # per single LLM attempt
from openai import (
    OpenAI,
    AsyncOpenAI,
    APIStatusError,
    APIConnectionError,
)

from deepeval.models import DeepEvalBaseLLM
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from src.reranker import RerankingRetriever

from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
)


# ==================================================
# CONFIGURATION
# ==================================================

GOLDEN_PATH = "goldens/retriever_goldens.json"

THRESHOLD = 0.7

MAX_CONCURRENT = 3

MAX_RETRIES = 5

# NVIDIA NIM configuration
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL",
    "https://integrate.api.nvidia.com/v1",
)


# ==================================================
# NVIDIA NIM CUSTOM DEEPEVAL MODEL
# ==================================================

class NvidiaNIMModel(DeepEvalBaseLLM):

    def __init__(self, model=None):

        self.model = model or NVIDIA_MODEL

        self.api_key = NVIDIA_API_KEY

        self.base_url = NVIDIA_BASE_URL

        if not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing. "
                "Please configure it in your .env file."
            )

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
            timeout=180.0,
        )

        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
            timeout=180.0,
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    # ----------------------------------------------
    # JSON RESPONSE PARSER
    # ----------------------------------------------

    @staticmethod
    def parse_response(content, schema=None):

        if schema is None:
            return content

        try:
            return schema.model_validate_json(content)

        except AttributeError:
            return schema(**json.loads(content))

    # ----------------------------------------------
    # RETRY DELAY
    # ----------------------------------------------

    @staticmethod
    def get_retry_delay(error, attempt):

        headers = getattr(error, "headers", None)

        if headers:

            retry_after = headers.get("retry-after")

            if retry_after:
                try:
                    return min(float(retry_after), 30)
                except (ValueError, TypeError):
                    pass

            retry_after_ms = headers.get("retry-after-ms")

            if retry_after_ms:
                try:
                    return min(float(retry_after_ms) / 1000, 30)
                except (ValueError, TypeError):
                    pass

        return min(2 ** attempt, 30)

    # ----------------------------------------------
    # RETRYABLE ERROR CHECK
    # ----------------------------------------------

    @staticmethod
    def is_retryable(error):

        if isinstance(error, APIConnectionError):
            return True

        if isinstance(error, APIStatusError):

            return (
                error.status_code in (408, 409, 429)
                or error.status_code >= 500
            )

        return False

    # ----------------------------------------------
    # SYNCHRONOUS GENERATION
    # ----------------------------------------------

    def generate(self, prompt: str, schema=None):

        for attempt in range(MAX_RETRIES + 1):

            try:

                kwargs = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "temperature": 0,
                }

                if schema:
                    kwargs["response_format"] = {
                        "type": "json_object"
                    }

                response = self.client.chat.completions.create(
                    **kwargs
                )

                content = response.choices[0].message.content

                if not content:
                    raise ValueError(
                        "NVIDIA NIM returned an empty response."
                    )

                return self.parse_response(content, schema)

            except Exception as error:

                if (
                    attempt >= MAX_RETRIES
                    or not self.is_retryable(error)
                ):
                    raise

                delay = self.get_retry_delay(error, attempt)

                print(
                    f"NVIDIA API retry "
                    f"{attempt + 1}/{MAX_RETRIES} "
                    f"after {delay:.1f}s: {error}"
                )

                time.sleep(delay)

    # ----------------------------------------------
    # ASYNCHRONOUS GENERATION
    # ----------------------------------------------

    async def a_generate(self, prompt: str, schema=None):

        for attempt in range(MAX_RETRIES + 1):

            try:

                kwargs = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "temperature": 0,
                }

                if schema:
                    kwargs["response_format"] = {
                        "type": "json_object"
                    }

                response = await (
                    self.async_client.chat.completions.create(
                        **kwargs
                    )
                )

                content = response.choices[0].message.content

                if not content:
                    raise ValueError(
                        "NVIDIA NIM returned an empty response."
                    )

                return self.parse_response(content, schema)

            except asyncio.CancelledError:
                # Do not swallow DeepEval task cancellation
                raise

            except Exception as error:

                if (
                    attempt >= MAX_RETRIES
                    or not self.is_retryable(error)
                ):
                    raise

                delay = self.get_retry_delay(error, attempt)

                print(
                    f"NVIDIA async retry "
                    f"{attempt + 1}/{MAX_RETRIES} "
                    f"after {delay:.1f}s: {error}"
                )

                await asyncio.sleep(delay)


# ==================================================
# INITIALIZE NVIDIA JUDGE MODEL
# ==================================================

JUDGE_MODEL = NvidiaNIMModel()


# ==================================================
# RETRIEVER EVALUATION
# ==================================================

def run(retriever):

    # 1. LOAD GOLDEN DATASET

    goldens = load_goldens(GOLDEN_PATH)

    print(
        f"\nTotal goldens loaded: {len(goldens)}"
    )

    # 2. RETRIEVE CONTEXT AND CREATE TEST CASES

    test_cases = []

    for index, golden in enumerate(goldens, start=1):

        print(
            f"Retrieving context "
            f"{index}/{len(goldens)}"
        )

        retrieved = retriever.invoke(
            golden["query"]
        )

        retrieval_context = [
            doc.page_content
            for doc in retrieved
        ]

        test_case = LLMTestCase(
            input=golden["query"],
            expected_output=golden["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output=(
                "(generator not evaluated in this run)"
            ),
        )

        test_cases.append(test_case)

    print(
        f"\nTotal test cases created: {len(test_cases)}"
    )

    # 3. CONFIGURE METRICS

    metrics = [

        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        ),

        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        ),

    ]

    # 4. CONFIGURE ASYNC EXECUTION

    async_config = AsyncConfig(
        run_async=True,
        max_concurrent=MAX_CONCURRENT,
        throttle_value=1,
    )

    # 5. RUN EVALUATION

    print("\nStarting NVIDIA NIM evaluation...")

    print(
        f"Judge model: {JUDGE_MODEL.get_model_name()}"
    )

    print(
        f"Test cases: {len(test_cases)}"
    )

    print(
        f"Maximum concurrent tasks: {MAX_CONCURRENT}"
    )

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=async_config,

        hyperparameters={
            "retriever": "reranker",
            "embedding_model": "text-embedding-3-large",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": 3,
            "judge_model": JUDGE_MODEL.get_model_name(),
            "golden_set": GOLDEN_PATH,
        },
    )

    # 6. SUMMARIZE RESULTS

    return summarize_by_metric(result)


# ==================================================
# LOCAL EXECUTION
# ==================================================

def run_local():

    retriever = RerankingRetriever()

    return run(retriever)


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    summary = run_local()

    print_summary(
        "retriever",
        summary,
    )
