import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

from baselines.memoryos import pages, validate_summary
from benchmarks import cupid
from benchmarks.cupid.data import KINDS
from benchmarks.cupid.tasks import preference
from core.client import Client, read, save
from run import execute, output_paths


def instance(kind):
    messages = [
        {"role": role, "content": text, "annotation": "HIDDEN"}
        for role, text in [("user", "draft"), ("assistant", "reply"), ("user", "feedback")]
    ]
    return dict(
        persona_id="A",
        instance_type=kind,
        current_request="write",
        current_contextual_preference="HIDDEN",
        current_checklist=["gold?"],
        prior_interactions=[dict(dialogue=messages, preference="HIDDEN")] * 8,
    )


class TestPipeline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.jsonl"
        self.path.write_text("".join(json.dumps(instance(k)) + "\n" for k in reversed(KINDS)))
        self.rows = cupid.sample(self.path)

    def client(self, budget=None, replay=False, protocol="messages"):
        client = Client(
            self.root / "cache",
            "dummy",
            "gemini-3-flash-preview",
            "https://example.org/v1",
            protocol,
            budget,
            replay,
        )
        self.addCleanup(client.http.close)
        return client

    def test_data(self):
        self.assertEqual([i for i, _ in self.rows], [2, 1, 0])
        with self.assertRaises(ValueError):
            cupid.sample(self.path, 2)
        query, sessions = cupid.inputs(self.rows[0][1])
        self.assertNotIn("HIDDEN", repr((query, sessions)))
        history = list(pages(sessions))
        self.assertEqual(len(history), 16)
        self.assertEqual(history[-1][0], "feedback")
        self.assertEqual(history, sorted(history, key=lambda x: x[2]))

    def test_cross_day_resume(self):
        args = Mock(
            out=self.root,
            benchmark="cupid",
            baseline="memoryos",
            offset=0,
            people=1,
            date="2026-01-02",
            resume=False,
        )
        config = {"model": "gemini-3-flash-preview", "data_hash": "abc"}
        root, out = output_paths(args, config)
        self.assertEqual(root.name, "gemini-3-flash-preview_memoryos_2026-01-02")
        save(out / "manifest.json", dict(config=config, status="incomplete"))
        args.date, args.resume = None, True
        self.assertEqual(output_paths(args, config), (root, out))
        with self.assertRaises(FileNotFoundError):
            output_paths(args, dict(config, data_hash="different"))

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            validate_summary("[{}]")
        with self.assertRaises(ValueError):
            preference("invalid")
        self.assertEqual(preference("### **Most Likely Preference**\nBrief"), "Brief")

    def test_chat_and_replay(self):
        client = self.client(protocol="chat")
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        with patch.object(
            client.http, "post", return_value=httpx.Response(200, json=reply)
        ) as post:
            self.assertEqual(client.ask("response", "system", "hello"), "ok")
            self.assertTrue(post.call_args.args[0].endswith("/chat/completions"))
        replay = self.client(replay=True, protocol="chat")
        self.assertEqual(replay.ask("response", "system", "hello"), "ok")
        with self.assertRaises(RuntimeError):
            replay.ask("response", "system", "different")
        self.assertEqual(replay.attempts, 0)

    def test_retries_and_cache(self):
        client = self.client()
        bad = httpx.Response(429)
        good = httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})
        with patch.object(client.http, "post", side_effect=[bad, good]), patch(
            "core.client.time.sleep"
        ):
            self.assertEqual(client.ask("stage", "a", "b"), "ok")
            self.assertEqual(client.ask("stage", "a", "b"), "ok")
        self.assertEqual((client.attempts, client.hits), (2, 1))

    def test_budget_resume_and_full_replay(self):
        baseline = Mock()
        baseline.retrieve.return_value = dict(recalled=[], recent=[])
        config = dict(embedding="local")
        args = Mock(workers=1)
        replies = iter(
            [
                "### Most Likely Preference\nconcise",
                "answer",
                '{"checklist":["short?"]}',
                '{"results":[{"index":1,"label":"Partially Covered"}]}',
                '{"results":[{"index":1,"label":"Fully Covered"}]}',
                "### Evaluation Score\n8/10",
            ]
        )

        def respond(url, json):
            self.assertTrue(url.endswith("/messages"))
            value = next(replies)
            if "concise" in value or value == "answer":
                self.assertNotIn("HIDDEN", str(json))
            return httpx.Response(200, json={"content": [{"type": "text", "text": value}]})

        def launch(client):
            with patch.object(client.http, "post", side_effect=respond):
                execute(args, cupid, baseline, client, self.rows, self.root, config)

        with self.assertRaisesRegex(RuntimeError, "budget"):
            launch(self.client(budget=1))
        self.assertEqual(read(self.root / "manifest.json")["status"], "incomplete")
        self.assertFalse((self.root / "summary.json").exists())
        resumed = self.client()
        launch(resumed)
        self.assertEqual(resumed.attempts, 5)
        self.assertEqual(baseline.retrieve.call_count, 3)
        self.assertEqual(read(self.root / "manifest.json")["status"], "complete")
        summary = read(self.root / "summary.json")["all"]
        self.assertAlmostEqual(summary["inference"]["f1"], 2 / 3)
        self.assertEqual(summary["generation"]["average_score"], 8)
        offline = self.client(replay=True)
        launch(offline)
        self.assertEqual(offline.attempts, 0)
        self.assertEqual(baseline.retrieve.call_count, 3)
