import json
import re
from typing import TypeVar
import torch
from pydantic import BaseModel, ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer

T = TypeVar("T", bound=BaseModel)


# HuggingFace transformers wrapper for local Qwen with strict JSON output
class QwenTransformersClient:
    def __init__(self, model_name: str = "Qwen/Qwen3-4B-Instruct-2507") -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.device == "mps" else torch.float32

        print(f"Loading {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()

    # Strip <think>...</think> blocks and extract the JSON object from model output
    def _extract_json(self, raw_text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"JSON object not found in LLM output: {cleaned[:200]}")
        return match.group(0)

    # Generate a structured response validated against the given Pydantic schema
    @torch.no_grad()
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
        max_retries: int = 2,
    ) -> T:
        schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT INSTRUCTION:\n"
            "Respond ONLY with a valid JSON object matching this exact JSON Schema. "
            "Do not include markdown fences, comments, or extra text.\n"
            f"JSON Schema:\n{schema_json}"
        )

        messages = [
            {"role": "system", "content": strict_system},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Exception | None = None
        for _ in range(max_retries + 1):
            text_input = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer([text_input], return_tensors="pt").to(self.device)

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
            new_tokens = generated_ids[0][inputs.input_ids.shape[1] :]
            raw_output = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            try:
                clean_json = self._extract_json(raw_output)
                return schema_cls.model_validate_json(clean_json)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": raw_output})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Validation error: {exc}. Fix the JSON and return ONLY valid JSON.",
                    }
                )

        raise RuntimeError(f"Failed to parse {schema_cls.__name__} after retries: {last_error}")