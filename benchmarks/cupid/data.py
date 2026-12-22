"""Only the sampler and scorer have access to CUPID labels."""
import json

KINDS = ("consistent", "contrastive", "changing")


def sample(path, people=1, offset=0):
    if people < 1 or offset < 0:
        raise ValueError("Specify a positive number of personas and a nonnegative offset")
    groups = {}
    with open(path, encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            user = row["persona_id"]
            if user not in groups and len(groups) >= offset + people:
                continue
            group = groups.setdefault(user, {})
            kind = row["instance_type"]
            if kind in group or kind not in KINDS:
                raise ValueError("Unexpected CUPID grouping")
            group[kind] = (idx, row)
    chosen = list(groups.values())[offset : offset + people]
    if len(chosen) != people or any(set(g) != set(KINDS) for g in chosen):
        raise ValueError("Incomplete persona triplet")
    return [g[k] for g in chosen for k in KINDS]


def inputs(row):
    dialogues = [
        [{"role": m["role"], "content": m["content"]} for m in h["dialogue"]]
        for h in row["prior_interactions"]
    ]
    if len(dialogues) != 8 or any(not d or d[0]["role"] != "user" for d in dialogues):
        raise ValueError("Expected eight user-initiated sessions")
    return row["current_request"], dialogues
