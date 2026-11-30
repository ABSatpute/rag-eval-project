import os, glob, json, random, asyncio
from dotenv import load_dotenv
from pydantic import BaseModel
from openai import OpenAI, AsyncOpenAI
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

load_dotenv()

class NvidiaNIMModel(DeepEvalBaseLLM):
    def __init__(self):
        self.model_name = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
        api_key = os.getenv("NVIDIA_API_KEY")
        base_url = os.getenv("NVIDIA_BASE_URL", "https://nvidia.com")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY is missing in your .env file.")

        self.sync_client = OpenAI(base_url=base_url, api_key=api_key)
        self.async_client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    def load_model(self):
        return self.sync_client

    def _build_messages(self, prompt: str, schema: BaseModel | None):
        if schema is None:
            return [{"role": "user", "content": prompt}]
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        return [
            {
                "role": "system",
                "content": (
                    "Respond ONLY with valid JSON matching this exact JSON Schema:\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": prompt},
        ]

    def generate(self, prompt: str, schema: BaseModel | None = None):
        kwargs = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, schema),
            "temperature": 0.2,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.sync_client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return schema.model_validate_json(content) if schema else content

    async def a_generate(self, prompt: str, schema: BaseModel | None = None):
        kwargs = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, schema),
            "temperature": 0.2,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        response = await self.async_client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        return schema.model_validate_json(content) if schema else content

    def get_model_name(self):
        return self.model_name

# --- reuse your own VTT cleaning + chunking ---
def load_chunks():
    texts = []
    for path in glob.glob("data/*.vtt"):
        with open(path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and ln.strip() != "WEBVTT" and "-->" not in ln]
        texts.append(" ".join(lines))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_text("\n\n".join(texts))

# --- generate ---
chunks = load_chunks()
sample = random.sample(chunks, min(15, len(chunks)))
contexts = [[c] for c in sample]

nim_llm = NvidiaNIMModel()
synthesizer = Synthesizer(model=nim_llm, max_concurrent=3)

goldens = synthesizer.generate_goldens_from_contexts(
    contexts=contexts,
    include_expected_output=True,
    max_goldens_per_context=1,
)

# --- convert to YOUR schema (id / query / ideal_answer / source) ---
rows = []
for i, g in enumerate(goldens, 1):
    rows.append({
        "id": f"g{i:03d}",
        "query": g.input,
        "ideal_answer": g.expected_output,
        "source": "TODO-verify",
    })

output_path = "goldens/retriever_deepeval_goldens.json"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

print(f"wrote {len(rows)} DRAFT goldens -> {output_path}")
print("!! REVIEW EVERY ONE before using: check grounding, trim padding, fix leading questions.")
