"""MemoryOS adapter for ordered dialogue sessions. No benchmark labels enter here."""
import json
import logging
from datetime import datetime, timedelta
from tempfile import TemporaryDirectory


def pages(sessions):
    for day, session in enumerate(sessions):
        for i in range(0, len(session), 2):
            user, *reply = session[i : i + 2]
            if user["role"] != "user" or (reply and reply[0]["role"] != "assistant"):
                raise ValueError("Unexpected role order")
            # Upstream drops evicted QA pairs with an empty assistant string.
            answer = reply[0]["content"] if reply else "[No assistant reply recorded]"
            stamp = datetime(2000, 1, 1) + timedelta(days=day, minutes=i // 2)
            yield user["content"], answer, str(stamp)


def validate_summary(raw):
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    items = json.loads(raw)
    if not isinstance(items, list) or not all(
        isinstance(item.get("content"), str)
        and isinstance(item.get("keywords"), list)
        and all(isinstance(k, str) for k in item["keywords"])
        for item in items
    ):
        raise ValueError("Malformed topics")
    return raw


def boolean(raw):
    result = raw.strip(".").lower()
    if result not in ("true", "false"):
        raise ValueError("Invalid continuity flag")
    return result


class MemoryClient:
    def __init__(self, client):
        from .vendor import prompts as p

        self.client = client
        self.stages = {
            p.CONTINUITY_CHECK_SYSTEM_PROMPT: ("continuity", boolean),
            p.META_INFO_SYSTEM_PROMPT: ("chain", str.strip),
            p.MULTI_SUMMARY_SYSTEM_PROMPT: ("topics", validate_summary),
            p.PERSONALITY_ANALYSIS_SYSTEM_PROMPT: ("profile", str.strip),
            p.KNOWLEDGE_EXTRACTION_SYSTEM_PROMPT: ("knowledge", str.strip),
        }

    def chat_completion(self, model, messages, temperature=0.7, max_tokens=2000):
        system, text = [m["content"] for m in messages]
        stage, check = self.stages[system]
        # Reserve room for Gemini reasoning even for one-word outputs.
        return self.client.ask(stage, system, text, max(4096, max_tokens), temperature, check)


def prepare(embedding):
    from .vendor.utils import get_embedding

    get_embedding("warmup", model_name=embedding)


def retrieve(client, query, sessions, embedding):
    from .vendor import Memoryos

    with TemporaryDirectory() as tmp:
        memory = Memoryos(
            "user",
            "",
            tmp,
            llm_model=client.model,
            embedding_model_name=embedding,
            client=MemoryClient(client),
        )
        for i, (user, reply, stamp) in enumerate(pages(sessions), 1):
            memory.add_memory(user, reply, timestamp=stamp)
            logging.info("memory page %d %s", i, stamp)
        result = memory.retriever.retrieve_context(query, memory.user_id)

        def visible(page):
            return {
                k: page[k]
                for k in ("user_input", "agent_response", "timestamp", "meta_info")
                if k in page
            }

        return dict(
            profile=memory.get_user_profile_summary(),
            user_knowledge=[x["knowledge"] for x in result["retrieved_user_knowledge"]],
            assistant_knowledge=[x["knowledge"] for x in result["retrieved_assistant_knowledge"]],
            recalled=[visible(x) for x in result["retrieved_pages"]],
            recent=[visible(x) for x in memory.short_term_memory.get_all()],
            mid_sessions=len(memory.mid_term_memory.sessions),
            pages=i,
        )
