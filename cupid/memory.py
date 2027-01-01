"""Per-case A-MEM state. Only the encoder and its content cache are shared."""
import json
import logging
import threading
from types import SimpleNamespace

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from core.client import digest
from .amem import RobustAgenticMemorySystem, RobustMemoryNote


class Encoder:
    def __init__(self, model, directory):
        self.model_name = model
        self.model = None
        self.directory = directory
        directory.mkdir(exist_ok=True, parents=True)
        self.lock = threading.Lock()

    def __call__(self, text):
        path = self.directory / (digest(text) + ".npy")
        with self.lock:
            if path.exists():
                return np.load(path, allow_pickle=False)
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
            v = np.asarray(self.model.encode([text], show_progress_bar=False)[0], dtype=np.float32)
            if not np.isfinite(v).all():
                raise ValueError("Invalid embedding")
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, v, allow_pickle=False)
            tmp.replace(path)
            return v


class Retriever:
    def __init__(self, encode):
        self.encode = encode
        self.vectors = []

    def add_documents(self, docs):
        self.vectors.extend(self.encode(doc) for doc in docs)

    def search(self, query, k):
        self.query = self.encode(query)
        self.cosine = cosine_similarity([self.query], self.vectors)[0]
        return np.argsort(self.cosine)[-k:][::-1]


def checkpoint(path, agent, **arrays):
    state = dict(notes=[vars(n) for n in agent.memories.values()], evo=agent.evo_cnt)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, state=json.dumps(state, default=int),
                 vectors=np.asarray(agent.retriever.vectors), **arrays)
    tmp.replace(path)


def retrieve(client, encode, path, query, sessions, top_k):
    def completion(prompt, temperature=0.7):
        return client.ask("amem", "Follow the format specified in the prompt exactly. "
                          "Do not add extra commentary.", prompt, 4096, temperature)

    r = Retriever(encode)
    controller = SimpleNamespace(llm=SimpleNamespace(get_completion=completion))
    agent = RobustAgenticMemorySystem(r, controller)
    history = ["\n".join(m["role"] + ": " + m["content"] for m in session)
               for session in sessions]
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            state = json.loads(saved["state"].item())
            r.vectors = list(saved["vectors"])
        agent.evo_cnt = state["evo"]
        agent.memories = {v["id"]: RobustMemoryNote(**v) for v in state["notes"]}
        if (len(agent.memories) != len(r.vectors) or
                [n.content for n in agent.memories.values()] != history[:len(r.vectors)]):
            raise ValueError(f"Invalid snapshot {path}")
    for i in range(len(r.vectors), len(history)):
        agent.add_note(history[i], time=f"Session {i + 1}")
        checkpoint(path, agent)
        logging.info("case %s saved note %d/%d", path.parent.name, i + 1, len(history))

    rank = r.search(query, len(history))
    checkpoint(path, agent, query=r.query, cosine=r.cosine, ranking=rank + 1)
    notes = list(agent.memories.values())
    selected = sorted(int(i) for i in rank[:top_k])
    context = "\n\n".join(
        f"### Session {i+1}\nContext: {notes[i].context}\nKeywords: {notes[i].keywords}\n"
        f"Tags: {notes[i].tags}\n{notes[i].content}" for i in selected
    )
    return dict(ranking=(rank + 1).tolist(), cosine=r.cosine.tolist(),
                selected=[i + 1 for i in selected], context=context)
