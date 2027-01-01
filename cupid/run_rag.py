"""CUPID dense RAG over raw sessions, with the A-MEM evaluation pipeline."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cupid.run_amem import main as run
from cupid.memory import Retriever
import numpy as np


def retrieve(client, encode, path, query, sessions, top_k):
    history = ["\n".join(m["role"] + ": " + m["content"] for m in session)
               for session in sessions]
    r = Retriever(encode)
    r.add_documents(history)
    rank = r.search(query, len(history))
    selected = sorted(int(i) for i in rank[:top_k])
    context = "\n\n".join(f"### Session {i+1}\n{history[i]}" for i in selected)

    # Keep the raw content in the snapshot format expected by cupid/verify.py.
    state = dict(notes=[dict(content=text) for text in history])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, state=json.dumps(state), vectors=np.asarray(r.vectors),
                 query=r.query, cosine=r.cosine, ranking=rank + 1)
    tmp.replace(path)
    return dict(ranking=(rank + 1).tolist(), cosine=r.cosine.tolist(),
                selected=[i + 1 for i in selected], context=context)


if __name__ == "__main__":
    run("RAG", retrieve)
