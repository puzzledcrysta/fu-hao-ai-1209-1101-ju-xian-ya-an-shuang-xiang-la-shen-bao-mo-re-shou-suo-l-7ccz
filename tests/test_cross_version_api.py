"""End-to-end API tests for cross-version continuation, reconcile purification, and rollback."""

from __future__ import annotations

from dataclasses import asdict
import unittest

from pi_shrink_align.film_replay.service import generate_synthetic_roll_stream
from pi_shrink_align.http_api import ShrinkAlignApp, dispatch_request


class TestCrossVersionContinuationApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)

    def tearDown(self) -> None:
        self.app.close()

    def _post(self, path, body):
        return dispatch_request("POST", path, body, self.app)

    def _get(self, path):
        return dispatch_request("GET", path, None, self.app)

    def _step(self) -> int:
        return self._get("/healthz")[1]["active_step_index"]

    def _payload(self, batch_id, roll_id, seed, version_id, expected_step):
        stream, cutoff = generate_synthetic_roll_stream(
            count=24, seed=seed, roll_id=roll_id, inject_padded=3, inject_future=2
        )
        return {
            "batch_id": batch_id,
            "cutoff_ts": cutoff,
            "expected_version_id": version_id,
            "expected_step_index": expected_step,
            "micro_batch_size": 5,
            "fixed_width": 7,
            "records": [asdict(o) for o in stream],
        }

    def _switch_recipe(self, name: str):
        health = self._get("/healthz")[1]
        old = self.app._vault.get_recipe_version(health["active_version_id"])
        return self.app.switch_active_recipe(
            name,
            feature_means=old.feature_means,
            feature_stds=tuple(v * 1.05 for v in old.feature_stds),
            notes="test switch",
        )

    def test_old_roll_continues_on_pinned_recipe_new_roll_uses_active(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]

        c, r1 = self._post(
            "/api/film/batches", self._payload("old-1", "PI-OLD", 8101, v1, self._step())
        )
        self.assertEqual(c, 200)
        self.assertEqual(r1["recipe_version_id"], v1)
        self.assertFalse(r1["recipe_pinned"])

        switch = self._switch_recipe("pi-v2")
        v2 = switch["recipe"]["version_id"]
        self.assertEqual(self._get("/healthz")[1]["active_version_id"], v2)
        # Switch preserves the step lineage rather than resetting to zero.
        self.assertEqual(self._get("/healthz")[1]["active_step_index"], switch["carried_step_index"])

        c, r_old = self._post(
            "/api/film/batches", self._payload("old-2", "PI-OLD", 8102, v1, self._step())
        )
        self.assertEqual(c, 200)
        self.assertEqual(r_old["recipe_version_id"], v1)
        self.assertTrue(r_old["recipe_pinned"])
        self.assertEqual(r_old["checkpoint"]["version_id"], v1)

        c, r_new = self._post(
            "/api/film/batches", self._payload("new-1", "PI-NEW", 8201, v2, self._step())
        )
        self.assertEqual(c, 200)
        self.assertEqual(r_new["recipe_version_id"], v2)
        self.assertFalse(r_new["recipe_pinned"])

        versions = self._get("/api/film/versions")[1]
        bindings = {b["roll_id"]: b["recipe_version_id"] for b in versions["roll_bindings"]}
        self.assertEqual(bindings["PI-OLD"], v1)
        self.assertEqual(bindings["PI-NEW"], v2)
        ledger = {b["batch_id"]: b for b in versions["batches"]}
        self.assertEqual(ledger["old-2"]["version_id"], v1)
        self.assertEqual(ledger["new-1"]["version_id"], v2)

    def test_stale_continuation_conflicts_and_does_not_move_reconcile_cursor(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]
        self._post("/api/film/batches", self._payload("ok-1", "PI-R", 8301, v1, self._step()))
        good_step = self._step()
        self._post("/api/film/batches", self._payload("ok-2", "PI-R", 8302, v1, good_step))

        stale = self._payload("stale-x", "PI-R", 8303, v1, 0)
        code, body = self._post("/api/film/batches", stale)
        self.assertEqual(code, 409)
        # The 409 must not overwrite the latest in-force reconciliation digest.
        digest = self._get("/api/film/reconcile")[1]["latest_digest"]
        self.assertEqual(digest["batch_id"], "ok-2")

    def test_idempotent_replay_keeps_latest_reconcile_cursor(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]
        s1 = self._step()
        self._post("/api/film/batches", self._payload("seq-1", "PI-R", 8401, v1, s1))
        s2 = self._step()
        self._post("/api/film/batches", self._payload("seq-2", "PI-R", 8402, v1, s2))

        code, replay = self._post(
            "/api/film/batches", self._payload("seq-1", "PI-R", 8401, v1, s1)
        )
        self.assertEqual(code, 200)
        self.assertTrue(replay["idempotent_replay"])
        digest = self._get("/api/film/reconcile")[1]["latest_digest"]
        self.assertEqual(digest["batch_id"], "seq-2")

    def test_rollback_purges_reconcile_view_and_only_effective_batch_remains(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]
        s1 = self._step()
        c, first = self._post(
            "/api/film/batches", self._payload("rb-1", "PI-RB", 8501, v1, s1)
        )
        self.assertEqual(c, 200)
        first_ckpt = first["checkpoint"]["checkpoint_id"]

        self._post("/api/film/batches", self._payload("rb-2", "PI-RB", 8502, v1, self._step()))
        self.assertEqual(
            self._get("/api/film/reconcile")[1]["latest_digest"]["batch_id"], "rb-2"
        )

        code, rb = self._post(
            "/api/film/rollback",
            {"target_checkpoint_id": first_ckpt, "reason": "api-test-rollback"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(rb["rolled_back_batches"], 1)

        status = self._get("/api/film/reconcile")[1]
        self.assertEqual(status["latest_digest"], {})
        self.assertEqual(status["quarantined_zones"], [])

        # Ledger retains the audit row but it is no longer an in-force result.
        versions = self._get("/api/film/versions")[1]
        rb2 = next(b for b in versions["batches"] if b["batch_id"] == "rb-2")
        self.assertEqual(rb2["status"], "rolled_back")
        self.assertFalse(self.app._vault.is_batch_effective("rb-2"))

        # A new in-force batch repopulates the reconcile cursor with its own recipe of record.
        code, cont = self._post(
            "/api/film/batches", self._payload("rb-3", "PI-RB", 8503, v1, self._step())
        )
        self.assertEqual(code, 200)
        self.assertEqual(cont["recipe_version_id"], v1)
        digest = self._get("/api/film/reconcile")[1]["latest_digest"]
        self.assertEqual(digest["batch_id"], "rb-3")
        self.assertEqual(digest["recipe_version_id"], v1)

    def test_multi_roll_batch_pins_every_roll_and_secondary_roll_continues(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]
        s1, c1 = generate_synthetic_roll_stream(
            count=12, seed=11, roll_id="PI-MA", inject_padded=1, inject_future=1
        )
        s2, c2 = generate_synthetic_roll_stream(
            count=12, seed=12, roll_id="PI-MB", inject_padded=1, inject_future=1
        )
        body = {
            "batch_id": "multi-1",
            "cutoff_ts": max(c1, c2),
            "expected_version_id": v1,
            "expected_step_index": self._step(),
            "micro_batch_size": 6,
            "records": [asdict(o) for o in (s1 + s2)],
        }
        code, res = self._post("/api/film/batches", body)
        self.assertEqual(code, 200)
        self.assertEqual(res["roll_id"], "PI-MA")  # deterministic primary roll

        bindings = {
            b["roll_id"]: b["recipe_version_id"]
            for b in self._get("/api/film/versions")[1]["roll_bindings"]
        }
        self.assertEqual(set(bindings), {"PI-MA", "PI-MB"})

        # The secondary roll is now also pinned and can continue on its own.
        cont = dict(body)
        cont["batch_id"] = "multi-mb-cont"
        cont["expected_step_index"] = self._step()
        cont["records"] = [asdict(o) for o in s2]
        code, res = self._post("/api/film/batches", cont)
        self.assertEqual(code, 200)
        self.assertEqual(res["roll_id"], "PI-MB")
        self.assertTrue(res["recipe_pinned"])
        self.assertEqual(res["recipe_version_id"], v1)

    def test_held_batch_does_not_overwrite_current_reconcile_cursor(self) -> None:
        v1 = self._get("/healthz")[1]["active_version_id"]
        self._post("/api/film/batches", self._payload("clean", "PI-HOLD", 8601, v1, self._step()))
        before = self._get("/api/film/reconcile")[1]["latest_digest"]

        # A batch consisting almost entirely of padded slots trips the padding-ratio hold.
        stream, cutoff = generate_synthetic_roll_stream(
            count=2, seed=8602, roll_id="PI-HOLD", inject_padded=40, inject_future=0
        )
        heavy = {
            "batch_id": "held-x",
            "cutoff_ts": cutoff,
            "expected_version_id": v1,
            "expected_step_index": self._step(),
            "micro_batch_size": 6,
            "records": [asdict(o) for o in stream],
        }
        code, body = self._post("/api/film/batches", heavy)
        self.assertEqual(code, 422)
        self.assertEqual(body["status"], "held")

        after = self._get("/api/film/reconcile")[1]["latest_digest"]
        self.assertEqual(after["batch_id"], before["batch_id"])


if __name__ == "__main__":
    unittest.main()
