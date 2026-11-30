
import os
import asyncio

from dotenv import load_dotenv
from openai import (
    OpenAI,
    AsyncOpenAI,
    APIStatusError,
    APIConnectionError,
)
from deepeval.models import DeepEvalBaseLLM


load_dotenv()


class NvidiaNIMModel(DeepEvalBaseLLM):

    MAX_RETRIES = 3

    def __init__(self, model=None):
        self.model = model or os.getenv(
            "NVIDIA_MODEL",
            "nvidia/nemotron-3.5-lightning-30b-a3b"
        )

        self.api_key = os.getenv("NVIDIA_API_KEY")

        self.base_url = os.getenv(
            "NVIDIA_BASE_URL",
            "https://integrate.api.nvidia.com/v1"
        )

        if not self.api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing. Please set it in your .env file."
            )

        # Disable SDK retries because we handle retries ourselves.
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0
        )

        self.async_client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    def _get_retry_delay(self, error, attempt):
        """Respect server retry hints, otherwise use exponential backoff."""

        headers = getattr(
            getattr(error, "response", None),
            "headers",
            {}
        )

        retry_after_ms = headers.get("retry-after-ms")

        if retry_after_ms:
            try:
                return min(float(retry_after_ms) / 1000, 30)
            except (ValueError, TypeError):
                pass

        retry_after = headers.get("retry-after")

        if retry_after:
            try:
                return min(float(retry_after), 30)
            except (ValueError, TypeError):
                pass

        return min(2 ** (attempt + 1), 30)

    def _should_retry(self, error):
        if isinstance(error, APIConnectionError):
            return True

        if isinstance(error, APIStatusError):
            return (
                error.status_code in (408, 409, 429)
                or error.status_code >= 500
            )

        return False

    def _request_kwargs(self, schema=None):
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": ""}
            ],
            "temperature": 0,
        }

        if schema:
            kwargs["response_format"] = {
                "type": "json_object"
            }

        return kwargs

    def generate(self, prompt: str, schema=None):

        kwargs = self._request_kwargs(schema)
        kwargs["messages"][0]["content"] = prompt

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    **kwargs
                )

                content = response.choices[0].message.content

                if content is None:
                    raise ValueError("NVIDIA returned an empty response.")

                if schema:
                    return schema.model_validate_json(content)

                return content

            except (APIStatusError, APIConnectionError) as error:

                if not self._should_retry(error):
                    raise

                if attempt == self.MAX_RETRIES:
                    raise

                delay = self._get_retry_delay(error, attempt)

                print(
                    f"NVIDIA API retry {attempt + 1}/"
                    f"{self.MAX_RETRIES} after {delay:.1f}s"
                )

                import time
                time.sleep(delay)

    async def a_generate(self, prompt: str, schema=None):

        kwargs = self._request_kwargs(schema)
        kwargs["messages"][0]["content"] = prompt

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = await self.async_client.chat.completions.create(
                    **kwargs
                )

                content = response.choices[0].message.content

                if content is None:
                    raise ValueError("NVIDIA returned an empty response.")

                if schema:
                    return schema.model_validate_json(content)

                return content

            except (APIStatusError, APIConnectionError) as error:

                if not self._should_retry(error):
                    raise

                if attempt == self.MAX_RETRIES:
                    raise

                delay = self._get_retry_delay(error, attempt)

                print(
                    f"NVIDIA async API retry {attempt + 1}/"
                    f"{self.MAX_RETRIES} after {delay:.1f}s"
                )

                await asyncio.sleep(delay)
