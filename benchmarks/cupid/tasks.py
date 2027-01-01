"""CUPID's two independent prediction tasks and checklist micro-aggregation."""
from pathlib import Path
import re

import yaml

from .data import KINDS
from .evaluator.generation import transport
from .evaluator.preference_decomposer import PreferenceDecomposer
from .evaluator.preference_matcher import PreferenceMatcher
from .evaluator.response_judger import ResponseJudger
from .evaluator.result import calculate_prf, process_generation_result, process_inference_result


def render(memory):
    lines = []
    for key in ("profile", "user_knowledge", "assistant_knowledge"):
        value = memory.get(key)
        if value:
            lines.append(
                f"### {key.replace('_', ' ')}\n"
                + (value if isinstance(value, str) else "\n".join(value))
            )
    for page in sorted(memory["recalled"] + memory["recent"], key=lambda p: p["timestamp"]):
        lines.append(
            f"### {page['timestamp']}\nUser: {page['user_input']}\nAssistant: {page['agent_response']}"
        )
        if page.get("meta_info"):
            lines.append("Conversation overview: " + page["meta_info"])
    return "\n\n".join(lines)


def preference(raw):
    parts = re.split(r"(?im)^###\s*\**Most Likely Preference\**\s*:?", raw)
    if len(parts) != 2 or not parts[1].strip():
        raise ValueError("Missing preference section")
    return parts[1].strip().splitlines()[0].strip()


def prompt_task(client, query, context, name, check):
    path = Path(__file__).parent / "evaluator" / "prompts" / "evaluation" / (name + ".yaml")
    prompt = yaml.safe_load(path.read_text(encoding="utf-8"))
    user = prompt["user_prompt"].format(interaction_log=context, curr_request=query)
    return client.ask(name, prompt["system_prompt"], user, 8192, 0, check)


def predict(client, query, memory):
    context = render(memory)
    return {
        "request": query,
        "preference": prompt_task(client, query, context, "preference_inferrer", preference),
        "answer": prompt_task(client, query, context, "response_generator", str.strip),
    }


def score_preference(client, row, pref):
    token = transport.set(client)
    try:
        ref, gt = row["current_contextual_preference"], row["current_checklist"]
        inferred = PreferenceDecomposer(model_name=client.model)(pref) if pref.strip() else []

        def match(items, target):
            if not items or not target.strip():
                return []
            matcher = PreferenceMatcher(model_name=client.model)
            matcher.entries = items
            return matcher(items, target)[0]

        return {
            "groundtruth": {"preference": ref, "checklist": gt},
            "inferred": {"preference": pref, "checklist": inferred},
            "match": {"infer_to_gt": match(inferred, ref), "gt_to_infer": match(gt, pref)},
        }
    finally:
        transport.reset(token)


def score(client, row, prediction):
    inference = score_preference(client, row, prediction["preference"])
    token = transport.set(client)
    try:
        answer = prediction["answer"]
        analysis, value = ResponseJudger(model_name=client.model)(
            row["current_request"], answer, row["current_contextual_preference"],
            row["current_checklist"]
        )
        return {
            "inference": inference,
            "generation": {
                "user_request": row["current_request"],
                "ai_response": answer,
                "alignment": {"analysis": analysis, "score": value},
            },
        }
    finally:
        transport.reset(token)


def aggregate(grades):
    counts = [process_inference_result(g["inference"]) for g in grades]
    totals = {key: sum(r[key] for r in counts) for key in counts[0]}
    scores = [process_generation_result(g["generation"])["score"] for g in grades]
    return {
        "inference": {**totals, **calculate_prf(**totals)},
        "generation": {"average_score": sum(scores) / len(scores), "n_instances": len(scores)},
    }


def summarize(rows, grades):
    groups = {"all": aggregate(list(grades.values()))}
    for kind in KINDS:
        groups[kind] = aggregate([grades[i] for i, row in rows if row["instance_type"] == kind])
    return groups
