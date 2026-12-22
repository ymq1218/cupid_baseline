"""Gateway transport for the original CUPID Generator prompt contract."""
from contextvars import ContextVar
from pathlib import Path

import yaml

from .parsing import parse_json
from .result import process_generation_result

transport = ContextVar("cupid_transport")


class Generator:
    def __init__(self, model_name, prompt_path, temperature=0, max_tokens=1024, verbose=False):
        prompt_file = Path(__file__).parent / "prompts" / prompt_path
        prompt = yaml.safe_load(prompt_file.read_text(encoding="utf-8"))
        self.system_template = prompt["system_prompt"]
        self.prompt_template = prompt["user_prompt"]
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stage = prompt_file.stem

    def __call__(self, *args, **kwargs):
        client = transport.get()
        if self.model_name != client.model:
            raise ValueError("Evaluator snapshot mismatch")

        def check(raw):
            if self.stage == "response_judger":
                try:
                    _, score = self.process_output(raw)
                except UnboundLocalError as exc:
                    raise ValueError("Missing evaluation score") from exc
                score = process_generation_result({"alignment": {"score": score}})["score"]
                if not 1 <= score <= 10:
                    raise ValueError("Invalid response score")
            elif self.stage == "preference_decomposer":
                entries = parse_json(raw)["checklist"]
                if (
                    not isinstance(entries, list)
                    or not entries
                    or not all(isinstance(s, str) and s.strip() for s in entries)
                ):
                    raise ValueError("Invalid decomposition")
            else:
                matches = parse_json(raw)["results"]
                if sorted(x["index"] for x in matches) != list(range(1, len(self.entries) + 1)):
                    raise ValueError("Incomplete checklist")
                if any(
                    x["label"] not in ("Fully Covered", "Partially Covered", "Not Covered")
                    for x in matches
                ):
                    raise ValueError("Invalid match label")
            return raw.strip()

        return client.ask(
            self.stage,
            self.system_template.format(*args, **kwargs),
            self.prompt_template.format(*args, **kwargs),
            self.max_tokens,
            self.temperature,
            check,
        )
