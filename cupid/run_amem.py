"""Run all 756 CUPID preference inference cases, automatically resuming on restart."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from functools import partial
import logging
import os
from pathlib import Path
import sys
import time
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")

from dotenv import load_dotenv
from filelock import FileLock
from benchmarks.cupid.data import KINDS, inputs, sample
from benchmarks.cupid.tasks import preference, prompt_task, score_preference
from benchmarks.cupid.evaluator.result import calculate_prf, process_inference_result
from core.confirm import confirm_full_run
from core.client import Client, digest, read, save
from cupid.memory import Encoder, retrieve


class Pacer:
    """Space actual network requests, including retries, across all case workers."""
    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0
        self.interval = 0.5
        self.good = 0
        self.last_drop = 0

    def before(self, request):
        while True:
            with self.lock:
                now = time.monotonic()
                if now >= self.next:
                    self.next = now + self.interval
                    return
                delay = self.next - now
            time.sleep(delay)

    def after(self, response):
        with self.lock:
            now = time.monotonic()
            if response.status_code in (429, 503):
                self.good = 0
                if now - self.last_drop >= 10:
                    self.last_drop = now
                    self.interval = min(3.0, self.interval * 1.5)
                    logging.warning("gateway busy, request interval %.2fs", self.interval)
                wait = response.headers.get("Retry-After", "")
                self.next = max(self.next, now + (int(wait) if wait.isdigit() else 2))
            elif response.status_code == 200:
                self.good += 1
                if self.good >= 20:
                    self.interval = max(0.28, self.interval * 0.85)
                    self.good = 0


def metrics(counts):
    return {**counts, **calculate_prf(**counts)}


def summarize(results):
    groups = {}
    for kind in ("all", *KINDS):
        subset = [r for r in results.values() if kind == "all" or r["instance_type"] == kind]
        counts = {k: sum(r["metrics"][k] for r in subset)
                  for k in ("true_matched", "predicted_matched", "n_true", "n_predicted")}
        groups[kind] = dict(n=len(subset), **metrics(counts))
    return groups


def run_case(client, encoder, folder, index, row, top_k, retrieve_fn=retrieve):
    folder.mkdir(parents=True, exist_ok=True)
    logging.info("case %04d start %s", index, row["instance_type"])
    memory = folder / "memory.json"
    pred = folder / "prediction.json"
    query, sessions = inputs(row)
    if not memory.exists():
        save(memory, retrieve_fn(client, encoder, folder / "vectors.npz", query, sessions, top_k))
    if not pred.exists():
        text = prompt_task(client, query, read(memory)["context"], "preference_inferrer", preference)
        save(pred, dict(request=query, preference=text))
    prediction = read(pred)
    score = score_preference(client, row, prediction["preference"])
    result = dict(index=index, persona_id=row["persona_id"], instance_type=row["instance_type"],
                  **prediction, inference=score, metrics=metrics(process_inference_result(score)))
    save(folder / "result.json", result)
    return result


def execute(client, rows, out, config, workers, vectors, retrieve_fn=retrieve, *, build_fn=None):
    path = out / "manifest.json"
    previous = read(path) if path.exists() else {}
    if previous and previous["config"] != config:
        raise ValueError("Configuration mismatch")
    folders = {i: out / "cases" / f"{i:04d}" for i, _ in rows}
    results = {}
    for i, folder in folders.items():
        if build_fn:
            if (folder / "index.npz").is_file() and (folder / "bank.json").is_file():
                results[i] = None
        elif (folder / "result.json").exists():
            result = read(folder / "result.json")
            if result["index"] != i or result["metrics"] != metrics(
                    process_inference_result(result["inference"])):
                raise ValueError(f"Invalid result {i}")
            results[i] = result
    pending = {i: row for i, row in rows if i not in results}
    errors = {}
    state = dict(config=config, status="running", total=len(rows), pid=os.getpid(),
                 started=previous.get("started", datetime.now().isoformat(timespec="seconds")))

    def publish():
        state.update(updated=datetime.now().isoformat(timespec="seconds"),
                     completed=len(results), failed=errors, attempts_this_launch=client.attempts,
                     cache_hits_this_launch=client.hits)
        if not build_fn:
            state["metrics"] = summarize(results)
        save(path, state)

    publish()
    logging.info("run %s resume %d/%d workers=%d", out, len(results), len(rows), workers)
    try:
        encoder = None
        if pending and (build_fn or any(not (folders[i] / "memory.json").exists() for i in pending)):
            encoder = Encoder(config["embedding"], vectors)
        for attempt in range(6):
            if not pending or client.stop.is_set():
                break
            if attempt:
                logging.info("retry %d failed cases", len(pending))
                time.sleep(30 * attempt)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                if build_fn:
                    jobs = {pool.submit(build_fn, client, encoder, folders[i], inputs(row)[1]): i
                            for i, row in pending.items()}
                else:
                    jobs = {pool.submit(run_case, client, encoder, folders[i], i, row,
                                        config["top_k"], retrieve_fn): i for i, row in pending.items()}
                try:
                    for job in as_completed(jobs):
                        i = jobs[job]
                        try:
                            results[i] = job.result()
                        except Exception as exc:
                            logging.exception("case %04d failed", i)
                            errors[i] = str(exc)[:180]
                            if client.stop.is_set() or client.replay or (
                                    client.budget is not None and client.attempts >= client.budget):
                                raise
                        else:
                            del pending[i]
                            errors.pop(i, None)
                            logging.info("case %04d complete %d/%d %s", i, len(results),
                                         len(rows), "indexed" if build_fn else results[i]["metrics"])
                        publish()
                except BaseException:
                    client.stop.set()
                    for job in jobs:
                        job.cancel()
                    raise
        if pending:
            raise RuntimeError(f"{len(pending)} unfinished cases")
        if not build_fn:
            summary = summarize(results)
            save(out / "summary.json", summary)
            logging.info("complete %s", summary)
        state["status"] = "complete"
    finally:
        if state["status"] != "complete":
            state["status"] = "incomplete"
        publish()


def main(baseline="A-mem", retrieve_fn=retrieve, *, method_config=None, build_fn=None):
    load_dotenv(ROOT / ".env", interpolate=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--people", type=int, default=252)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data/cupid.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    if build_fn:
        parser.add_argument("--stage", choices=("build", "eval", "all"), default="all",
                            help="Build memory only, evaluate existing memory, or run both")
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.top_k <= 8:
        parser.error("Use positive workers and top-k in 1..8")
    key = os.getenv("CUPID_API_KEY") or os.getenv("LLM_API_KEY", "")
    if args.replay:
        os.environ["HF_HUB_OFFLINE"] = "1"
    elif not key:
        parser.error("Missing LLM_API_KEY or CUPID_API_KEY")
    rows = sample(args.data, args.people, args.offset)
    if args.people == 252 and sorted(i for i, _ in rows) != list(range(756)):
        parser.error("Incomplete CUPID test set")
    for _, row in rows:
        inputs(row)
    config = dict(baseline=baseline, benchmark="cupid", model=os.getenv("LLM_MODEL", "gemini-3-flash-preview"),
                  protocol=os.getenv("LLM_PROTOCOL", "messages"),
                  base_url=os.getenv("LLM_BASE_URL", "https://api.agicto.cn/v1"),
                  embedding=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
                  top_k=args.top_k, data_hash=digest(rows), people=args.people,
                  offset=args.offset, version=1)
    if method_config:
        config["method"] = method_config
    out = args.out / f"{baseline}-cupid-{args.offset}-{args.people}-{digest(config)[:10]}"
    if build_fn:
        # Memory identity depends only on the ordered histories and construction settings.
        build_config = {k: v for k, v in config.items() if k not in ("top_k", "data_hash")}
        build_config["history_hash"] = digest([(i, inputs(row)[1]) for i, row in rows])
        store = args.out / f"{baseline}-store-{args.offset}-{args.people}-{digest(build_config)[:12]}"
        config["store"] = store.name
        out = args.out / f"{baseline}-cupid-{args.offset}-{args.people}-k{args.top_k}-{digest(config)[:10]}"
        print(f"阶段 {args.stage}  记忆库 {store.resolve()}", flush=True)
        if args.stage == "eval":
            manifest = store / "manifest.json"
            state = read(manifest) if manifest.is_file() else {}
            if (state.get("config") != build_config or state.get("status") != "complete"
                    or any(not (store / "cases" / f"{i:04d}" / name).is_file()
                           for i, _ in rows for name in ("bank.json", "index.npz"))):
                parser.error("Missing or incomplete memory store. Run --stage build first.")
        if args.stage == "build":
            confirm_full_run(args, build_config, rows, store, args.data)
        else:
            confirm_full_run(args, config, rows, out, args.data)
    else:
        confirm_full_run(args, config, rows, out, args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
                        handlers=[logging.FileHandler(logs / f"{baseline}-cupid-{date.today()}.log",
                                                      encoding="utf8"), logging.StreamHandler()])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = Client(args.out / "cache", key, config["model"], config["base_url"],
                    config["protocol"], args.budget, args.replay)
    pacer = Pacer()
    client.http.event_hooks = {"request": [pacer.before], "response": [pacer.after]}
    try:
        with FileLock(str(args.out / ".amem.lock"), timeout=0):
            vectors = args.out / "vectors" / digest(config["embedding"])[:16]
            if build_fn:
                if args.stage != "eval":
                    execute(client, rows, store, build_config, args.workers, vectors,
                            build_fn=build_fn)
                if args.stage == "build":
                    return
                retrieve_fn = partial(retrieve_fn, store=store)
            execute(client, rows, out, config, args.workers, vectors, retrieve_fn)
    except BaseException:
        logging.exception("Run interrupted")
        raise
    finally:
        client.http.close()


if __name__ == "__main__":
    main()
