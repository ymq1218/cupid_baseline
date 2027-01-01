"""Offline checks for the full CUPID runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from benchmarks.cupid.data import inputs
from benchmarks.cupid.tasks import score_preference
from core.client import read
from cupid.memory import retrieve
from cupid.run_amem import execute, summarize


def row():
    return dict(persona_id=12, instance_type="changing", current_request="Write",
                current_contextual_preference="HIDDEN", current_checklist=["HIDDEN?"],
                prior_interactions=[dict(dialogue=[dict(role="user", content=f"session {i}",
                                                         annotation="HIDDEN")]) for i in range(8)])


def encode(text):
    return np.array([1, len(text), sum(map(ord, text)) % 100], dtype=np.float32)


def reply(stage, system, prompt, tokens, temperature, check=str.strip):
    if stage in ("amem", "preference_inferrer"):
        assert "HIDDEN" not in prompt
    if stage == "amem":
        if prompt.startswith("Analyze"):
            return "KEYWORDS: one, two, three\nCONTEXT: Something.\nTAGS: one, two, three"
        return "DECISION: NO_EVOLUTION"
    if stage == "preference_inferrer":
        return check("### Most Likely Preference\nConcise")
    if stage == "preference_decomposer":
        return check('{"checklist":["short?"]}')
    assert stage == "preference_matcher"
    label = "Fully Covered" if "short?" in prompt else "Partially Covered"
    return check('{"results":[{"index":1,"label":"' + label + '"}]}')


class TestAmem(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = Mock(model="gemini-3-flash-preview", attempts=0, hits=0,
                           replay=False, budget=None)
        self.client.stop.is_set.return_value = False
        self.client.ask.side_effect = reply

    def test_rag_raw_sessions_and_scoring(self):
        from cupid.run_rag import retrieve as rag
        from cupid.verify import verify_case

        def vector(text):
            if text == "Write":
                return np.array([1., 0.])
            return np.array([1., [8, 2, 6, 7, 1, 5, 3, 4][int(text[-1])]])

        def launch():
            execute(self.client, [(5, row())], self.root, dict(top_k=3, embedding="test"),
                    1, self.root, rag)

        with patch("cupid.run_amem.Encoder", return_value=vector):
            launch()
        folder = self.root / "cases/0005"
        memory = read(folder / "memory.json")
        self.assertEqual(memory["ranking"][:3], [5, 2, 7])
        self.assertEqual(memory["selected"], [2, 5, 7])
        self.assertEqual(memory["context"], "\n\n".join(
            f"### Session {i}\nuser: session {i-1}" for i in [2, 5, 7]))
        result = verify_case(folder, 5, row(), 3)
        self.assertAlmostEqual(result["metrics"]["f1"], 2 / 3)
        self.assertEqual(self.client.ask.call_count, 4)
        self.client.ask.reset_mock()
        launch()
        self.client.ask.assert_not_called()

    def test_memorybank_resume_and_verify(self):
        from functools import partial
        from cupid.run_memorybank import build, retrieve as memorybank
        from cupid.verify import verify_case

        def respond(stage, system, prompt, *args, **kwargs):
            if stage == "memorybank":
                self.assertNotIn("HIDDEN", prompt)
                self.assertNotIn("Write", prompt)
                if self.client.ask.call_count == 5:
                    raise RuntimeError("interrupted")
                return "A short summary"
            return reply(stage, system, prompt, *args, **kwargs)

        self.client.ask.side_effect = respond
        store = self.root / "store"
        folder = store / "cases/0005"
        query, sessions = inputs(row())
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            build(self.client, encode, folder, sessions)
        self.assertEqual(len(read(folder / "bank.json")["personality"]), 2)
        self.assertFalse((folder / "index.npz").exists())
        with patch("cupid.run_amem.Encoder", return_value=encode):
            execute(self.client, [(5, row())], store, dict(embedding="test"),
                    1, self.root, build_fn=build)
        self.assertEqual(self.client.ask.call_count, 19)
        self.assertFalse((folder / "prediction.json").exists())
        self.assertEqual(read(store / "manifest.json")["status"], "complete")
        frozen = {p: p.read_bytes() for p in folder.iterdir()}
        scorer = partial(memorybank, store=store)
        encoder = Mock(side_effect=encode)
        for k in (1, 5):
            self.client.ask.reset_mock()
            out = self.root / f"k{k}"
            with patch("cupid.run_amem.Encoder", return_value=encoder):
                execute(self.client, [(5, row())], out, dict(top_k=k, embedding="test"),
                        1, self.root, scorer)
            encoder.assert_called_once_with(query)
            self.assertEqual(self.client.ask.call_count, 4)
            case = out / "cases/0005"
            result = verify_case(case, 5, row(), k, "MemoryBank", store)
            self.assertAlmostEqual(result["metrics"]["f1"], 2 / 3)
            memory = read(case / "memory.json")
            self.assertIn("### User profile", memory["context"])
            self.assertEqual(memory["selected"], sorted(memory["ranking"][:k]))
            self.assertEqual(frozen, {p: p.read_bytes() for p in folder.iterdir()})

    def test_memorybank_distinct_sessions(self):
        from cupid.run_memorybank import recall
        bank = dict(overall_history="summary", overall_personality="profile")
        docs = [dict(session=sid, text=str(i)) for i, sid in enumerate([1, 1, 2, 4, 5])]
        cosine = np.array([0.8, 0.9, 0.2, 0.7, 1.0])
        memory = recall(bank, docs, cosine, 3)
        self.assertEqual(memory["ranking"], [5, 1, 4, 2])
        self.assertEqual(memory["selected"], [1, 4, 5])
        self.assertTrue(memory["context"].startswith("### Session 1\n1\n\n### Session 4"))
        self.assertEqual(recall(bank, docs[:3], cosine[:3], 3)["selected"], [1, 2])
        self.assertEqual(recall(bank, [], np.array([]), 3)["selected"], [])

    def test_resume_after_session(self):
        query, sessions = inputs(row())
        path = self.root / "vectors.npz"

        def fail(*args):
            if self.client.ask.call_count == 4:
                raise RuntimeError("interrupted")
            return reply(*args)

        self.client.ask.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            retrieve(self.client, encode, path, query, sessions, 3)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(saved["vectors"].shape, (2, 3))
        self.client.ask.reset_mock()
        self.client.ask.side_effect = reply
        resumed = retrieve(self.client, encode, path, query, sessions, 3)
        self.assertEqual(self.client.ask.call_count, 12)
        self.assertEqual(resumed, retrieve(self.client, encode, self.root / "fresh.npz",
                                           query, sessions, 3))
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(saved["vectors"].shape, (8, 3))
            np.testing.assert_array_equal(saved["query"], encode(query))
            np.testing.assert_array_equal(saved["ranking"], resumed["ranking"])

    def test_resume_after_prediction_and_result(self):
        def launch():
            execute(self.client, [(5, row())], self.root, dict(top_k=3, embedding="test"),
                    1, self.root)
        folder = self.root / "cases/0005"
        with patch("cupid.run_amem.Encoder", return_value=encode), patch(
                "cupid.run_amem.score_preference", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                launch()
        self.assertTrue((folder / "prediction.json").exists())
        self.assertFalse((self.root / "summary.json").exists())
        self.assertEqual(read(self.root / "manifest.json")["status"], "incomplete")
        self.client.ask.reset_mock()
        launch()
        self.assertEqual(self.client.ask.call_count, 3)
        grade = read(folder / "result.json")
        self.assertAlmostEqual(grade["metrics"]["f1"], 2 / 3)
        self.assertEqual(read(self.root / "manifest.json")["status"], "complete")
        self.client.ask.reset_mock()
        launch()
        self.client.ask.assert_not_called()
        self.assertEqual(read(self.root / "summary.json")["all"]["n"], 1)

    def test_micro_not_mean_and_empty(self):
        empty = score_preference(self.client, row(), "")
        self.client.ask.assert_not_called()
        self.assertEqual(len(empty["groundtruth"]["checklist"]), 1)
        self.assertEqual(empty["match"]["gt_to_infer"], [])
        cases = {i: dict(instance_type="consistent",
                         metrics=dict(n_true=1, n_predicted=n, predicted_matched=m,
                                      true_matched=t))
                 for i, (n, m, t) in enumerate([(1, 1, 1), (3, 0, 0.5), (0, 0, 0)])}
        scores = summarize(cases)["all"]
        self.assertEqual(scores["precision"], 0.25)
        self.assertEqual(scores["recall"], 0.5)
        self.assertAlmostEqual(scores["f1"], 1 / 3)


    def test_comparison_direction(self):
        from cupid.verify import compare
        ref = dict(n_true=4, precision=0.5, recall=0.5, f1=0.5)
        better = dict(ref, precision=0.75, f1=0.6)
        outcome = compare({"all": better}, {"all": {"inference": ref}})["all"]
        self.assertTrue(outcome["meets_target"])
        self.assertEqual(outcome["delta_percentage_points"]["precision"], 25)
        outcome = compare({"all": dict(better, recall=0.49)}, {"all": ref})["all"]
        self.assertFalse(outcome["meets_target"])
        with self.assertRaises(ValueError):
            compare({"all": dict(better, n_true=5)}, {"all": ref})

    def test_rate_limit(self):
        from cupid.run_amem import Pacer
        pacer = Pacer()
        with patch("cupid.run_amem.time.monotonic", return_value=300):
            pacer.after(Mock(status_code=503, headers={"Retry-After": "20"}))
            self.assertGreater(pacer.interval, 0.5)
            self.assertGreaterEqual(pacer.next, 320)
            slower = pacer.interval
            for _ in range(20):
                pacer.after(Mock(status_code=200))
            self.assertLess(pacer.interval, slower)
