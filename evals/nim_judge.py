# evals/nim_judge.py
import os
import re
import json
import time
import asyncio

from dotenv import load_dotenv
load_dotenv()

# Set BEFORE deepeval is imported anywhere
os.environ["DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE"] = "3600"
os.environ["DEEPEVAL_TASK_GATHER_BUFFER_SECONDS_OVERRIDE"] = "300"

from openai import OpenAI, AsyncOpenAI, APIStatusError, APIConnectionError
from pydantic import ValidationError
from deepeval.models import DeepEvalBaseLLM

NVIDIA_JUDGE_MODEL = os.getenv("NVIDIA_MODEL", "mistralai/mistral-large-4-1t-a52b")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

MAX_RETRIES = 5
CLIENT_TIMEOUT = 600.0
MAX_TOKENS = int(os.getenv("NVIDIA_MAX_TOKENS", "16384"))


def _extract_json(text: str) -> str:
    """Strip <think> blocks and ``` fences, then grab the outermost JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end != -1 else text


class EmptyResponseError(RuntimeError):
    pass


class NvidiaNIMModel(DeepEvalBaseLLM):
    def __init__(self, model=None):
        self.model = model or NVIDIA_JUDGE_MODEL
        if not NVIDIA_API_KEY:
            raise ValueError("NVIDIA_API_KEY is missing. Set it in your .env file.")
        self.client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL,
                             max_retries=0, timeout=CLIENT_TIMEOUT)
        self.async_client = AsyncOpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL,
                                        max_retries=0, timeout=CLIENT_TIMEOUT)

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    @staticmethod
    def _parse(content, schema=None):
        if schema is None:
            return content
        cleaned = _extract_json(content)
        try:
            return schema.model_validate_json(cleaned)
        except AttributeError:
            return schema(**json.loads(cleaned))

    @staticmethod
    def _retry_delay(error, attempt):
        headers = getattr(error, "headers", None)
        if headers and headers.get("retry-after"):
            try:
                return min(float(headers["retry-after"]), 30)
            except (ValueError, TypeError):
                pass
        return min(2 ** attempt, 30)

    @staticmethod
    def _retryable(error):
        if isinstance(error, (EmptyResponseError, ValidationError, json.JSONDecodeError)):
            return True
        if isinstance(error, APIConnectionError):
            return True
        if isinstance(error, APIStatusError):
            return error.status_code in (408, 409, 429) or error.status_code >= 500
        return False

    def _kwargs(self, prompt, schema):
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
        }
        if schema:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def generate(self, prompt: str, schema=None):
        for attempt in range(MAX_RETRIES + 1):
            try:
                r = self.client.chat.completions.create(**self._kwargs(prompt, schema))
                content = r.choices[0].message.content
                if not content or not content.strip():
                    raise EmptyResponseError("NVIDIA NIM returned an empty response.")
                return self._parse(content, schema)
            except Exception as e:
                if attempt >= MAX_RETRIES or not self._retryable(e):
                    raise
                d = self._retry_delay(e, attempt)
                print(f"NVIDIA retry {attempt + 1}/{MAX_RETRIES} after {d:.1f}s: {e}")
                time.sleep(d)

    async def a_generate(self, prompt: str, schema=None):
        for attempt in range(MAX_RETRIES + 1):
            try:
                r = await self.async_client.chat.completions.create(**self._kwargs(prompt, schema))
                content = r.choices[0].message.content
                if not content or not content.strip():
                    raise EmptyResponseError("NVIDIA NIM returned an empty response.")
                return self._parse(content, schema)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if attempt >= MAX_RETRIES or not self._retryable(e):
                    raise
                d = self._retry_delay(e, attempt)
                print(f"NVIDIA async retry {attempt + 1}/{MAX_RETRIES} after {d:.1f}s: {e}")
                await asyncio.sleep(d)