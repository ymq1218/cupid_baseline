"""Run and resume benchmark × baseline experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import date
from importlib import import_module
import logging
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from filelock import FileLock

from core.confirm import confirm_full_run
from core.client import Client, digest, read, save

ROOT = Path(__file__).resolve().parent
BENCHMARKS = {"cupid": "benchmarks.cupid"}
BASELINES = {"memoryos": "baselines.memoryos"}


def run_case(benchmark, baseline, client, embedding, out, index, row):
    logging.info("start case %d", index)
    folder = out / "cases" / f"{index:04d}"
    context, pred, grade = [folder / (name + ".json") for name in ("memory", "prediction", "score")]
    if grade.exists() and pred.exists():
        logging.info("resume skipped completed case %d", index)
        return read(grade)
    if not pred.exists():
        query, sessions = benchmark.inputs(row)
        if not context.exists():
            save(context, baseline.retrieve(client, query, sessions, embedding))
        save(pred, benchmark.predict(client, query, read(context)))
    save(grade, benchmark.score(client, row, read(pred)))
    logging.info("complete case %d", index)
    return read(grade)


def execute(args, benchmark, baseline, client, rows, out, config):
    manifest = out / "manifest.json"
    previous = read(manifest) if manifest.exists() else {}
    if previous and previous["config"] != config:
        raise ValueError("Run configuration mismatch. Select a different output root.")
    state = dict(
        status="incomplete",
        config=config,
        attempts_total=previous.get("attempts_total", previous.get("attempts_this_launch", 0)),
    )
    save(manifest, state)
    try:
        if any(not (out / "cases" / f"{i:04d}" / "memory.json").exists() for i, _ in rows):
            logging.info("Loading embedding model")
            baseline.prepare(config["embedding"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {
                pool.submit(
                    run_case, benchmark, baseline, client, config["embedding"], out, i, row
                ): i
                for i, row in rows
            }
            try:
                grades = {tasks[f]: f.result() for f in as_completed(tasks)}
            except BaseException:
                client.stop.set()
                for job in tasks:
                    job.cancel()
                raise
        summary = benchmark.summarize(rows, grades)
        save(out / "summary.json", summary)
        logging.info("summary %s", summary["all"])
        state["status"] = "complete"
    finally:
        state["attempts_total"] += client.attempts
        state.update(
            attempts_this_launch=client.attempts,
            cache_hits_this_launch=client.hits,
            completed=[i for i, _ in rows if (out / "cases" / f"{i:04d}" / "score.json").exists()],
        )
        save(manifest, state)
        logging.info("%s requests=%s hits=%s", state["status"], client.attempts, client.hits)


def output_paths(args, config):
    parent = args.out / args.benchmark
    prefix = f"{config['model']}_{args.baseline}_"
    name = f"offset{args.offset}_people{args.people}_{digest(config)[:10]}"
    if args.resume:
        for root in sorted(parent.glob(prefix + "????-??-??"), reverse=True):
            path = root / name / "manifest.json"
            if path.is_file() and read(path)["config"] == config:
                return root, root / name
        raise FileNotFoundError(
            "No matching run to resume. Check the dataset, model and selection."
        )
    root = parent / (prefix + str(args.date or date.today()))
    return root, root / name


def main():
    load_dotenv(ROOT / ".env", interpolate=False)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", choices=BENCHMARKS, default="cupid")
    cli.add_argument("--baseline", choices=BASELINES, default="memoryos")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--people", type=int, default=1)
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    when = cli.add_mutually_exclusive_group()
    when.add_argument("--date", type=date.fromisoformat, help="Original run date YYYY-MM-DD")
    when.add_argument(
        "--resume", action="store_true", help="Reuse latest matching run across dates"
    )
    cli.add_argument("--budget", type=int)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if args.replay:
        os.environ["HF_HUB_OFFLINE"] = "1"
    key = os.getenv("CUPID_API_KEY") or os.getenv("LLM_API_KEY", "")
    if not key and not args.replay:
        cli.error("Set LLM_API_KEY in .env")
    model = os.environ.get("LLM_MODEL", "gemini-3-flash-preview")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model):
        cli.error("Invalid model name")
    benchmark = import_module(BENCHMARKS[args.benchmark])
    baseline = import_module(BASELINES[args.baseline])
    data = args.data or ROOT / os.getenv(
        args.benchmark.upper() + "_DATA", f"data/{args.benchmark}.jsonl"
    )
    if not data.is_file():
        cli.error(f"Missing dataset {data}. See README.md or specify --data")
    rows = benchmark.sample(data, args.people, args.offset)
    base = os.getenv("LLM_BASE_URL", "https://api.agicto.cn/v1")
    protocol = os.getenv("LLM_PROTOCOL", "messages")
    config = dict(
        benchmark=args.benchmark,
        baseline=args.baseline,
        model=model,
        protocol=protocol,
        base_url=base,
        embedding=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        indices=[i for i, _ in rows],
        data_hash=digest(rows),
        version=1,
    )
    root, out = output_paths(args, config)
    confirm_full_run(args, config, rows, out, data)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log", encoding="utf8"), logging.StreamHandler()],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.info("run %s", out)
    client = Client(root / "cache", key, model, base, protocol, args.budget, args.replay)
    try:
        with FileLock(str(root / ".run.lock"), timeout=0), open(
            os.devnull, "w"
        ) as quiet, redirect_stdout(quiet):
            execute(args, benchmark, baseline, client, rows, out, config)
    except BaseException:
        logging.exception("Run interrupted")
        raise
    finally:
        client.http.close()


if __name__ == "__main__":
    main()
