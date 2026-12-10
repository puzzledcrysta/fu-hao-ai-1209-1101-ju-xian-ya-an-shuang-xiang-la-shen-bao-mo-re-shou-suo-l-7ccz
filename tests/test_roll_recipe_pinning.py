"""Unit tests for roll-to-recipe pinning across oven recipe switches and rollback."""

from __future__ import annotations

import unittest

from pi_shrink_align.recipe_vault import (
    OptimisticLockError,
    RecipeVaultService,
)


class TestRollRecipePinning(unittest.TestCase):
    def _seed(self):
        vault = RecipeVaultService(":memory:")
        r1 = vault.register_recipe_version(
            "pi-v1",
            feature_means=(30.0, 1.3, 1.2, 380.0, 42.0, 150.0),
            feature_stds=(5.0, 0.1, 0.1, 10.0, 5.0, 25.0),
        )
        ck0 = vault.seed_initial_checkpoint(r1.version_id, bias=0.22)
        return vault, r1, ck0

    def test_unseen_roll_is_pinned_to_active_recipe_inside_commit(self) -> None:
        vault, r1, _ = self._seed()
        try:
            receipt = vault.commit_checkpoint_atomic(
                batch_id="b1", payload_digest="d1",
                expected_version_id=r1.version_id, expected_step_index=0, new_step_index=1,
                bias=0.23, coeffs=(0.01,) * 6, l2_reg=1e-3, base_lr=0.05,
                sample_count=10, effective_weight=10.0, roll_id="PI-ROLL-OLD",
            )
            self.assertFalse(receipt.recipe_pinned)
            self.assertEqual(receipt.recipe_version_id, r1.version_id)
            binding = vault.get_roll_binding("PI-ROLL-OLD")
            self.assertIsNotNone(binding)
            self.assertEqual(binding.recipe_version_id, r1.version_id)
            self.assertEqual(binding.first_batch_id, "b1")
            self.assertIsNone(vault.get_roll_binding("PI-UNSEEN"))
        finally:
            vault.close()

    def test_pinned_roll_continues_on_old_recipe_after_switch(self) -> None:
        vault, r1, ck0 = self._seed()
        try:
            vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            r2 = vault.register_recipe_version(
                "pi-v2",
                feature_means=(32.0, 1.32, 1.22, 384.0, 43.0, 148.0),
                feature_stds=(4.5, 0.11, 0.11, 9.5, 4.5, 22.0),
                activate=True,
            )
            # New roll binds to the newly active v2 recipe.
            new_receipt = vault.commit_checkpoint_atomic(
                "b-new", "d-new", r2.version_id, 1, 2, 0.24, (0.02,) * 6, 1e-3, 0.05, 8, 8.0,
                roll_id="PI-ROLL-NEW",
            )
            self.assertEqual(new_receipt.recipe_version_id, r2.version_id)
            self.assertFalse(new_receipt.recipe_pinned)
            self.assertEqual(vault.get_roll_binding("PI-ROLL-NEW").recipe_version_id, r2.version_id)

            # Old roll continuation is accepted on pinned v1 even though v2 is active.
            old_receipt = vault.commit_checkpoint_atomic(
                "b-old-cont", "d2", r1.version_id, 2, 3, 0.25, (0.03,) * 6, 1e-3, 0.05, 12, 12.0,
                roll_id="PI-ROLL-OLD",
            )
            self.assertTrue(old_receipt.recipe_pinned)
            self.assertEqual(old_receipt.recipe_version_id, r1.version_id)
            self.assertEqual(old_receipt.checkpoint.version_id, r1.version_id)

            ledger = {b.batch_id: b for b in vault.list_committed_batches()}
            self.assertEqual(ledger["b-old-cont"].version_id, r1.version_id)
            self.assertEqual(ledger["b-new"].version_id, r2.version_id)
            bindings = {b.roll_id: b.recipe_version_id for b in vault.list_roll_bindings()}
            self.assertEqual(bindings, {"PI-ROLL-OLD": r1.version_id, "PI-ROLL-NEW": r2.version_id})
        finally:
            vault.close()

    def test_pinned_roll_wrong_recipe_version_is_rejected(self) -> None:
        vault, r1, _ = self._seed()
        try:
            vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            r2 = vault.register_recipe_version(
                "pi-v2",
                feature_means=(32.0, 1.32, 1.22, 384.0, 43.0, 148.0),
                feature_stds=(4.5, 0.11, 0.11, 9.5, 4.5, 22.0),
                activate=True,
            )
            # Claiming the new v2 version for a roll already pinned to v1 must fail the lock.
            with self.assertRaises(OptimisticLockError):
                vault.commit_checkpoint_atomic(
                    "b-wrong", "d-wrong", r2.version_id, 1, 2, 0.26, (0.02,) * 6, 1e-3, 0.05, 9, 9.0,
                    roll_id="PI-ROLL-OLD",
                )
            # Stale step index is still rejected regardless of recipe pinning.
            with self.assertRaises(OptimisticLockError):
                vault.commit_checkpoint_atomic(
                    "b-stale", "d-stale", r1.version_id, 0, 1, 0.26, (0.02,) * 6, 1e-3, 0.05, 9, 9.0,
                    roll_id="PI-ROLL-OLD",
                )
        finally:
            vault.close()

    def test_idempotent_replay_reports_pinned_recipe_without_duplicate_binding(self) -> None:
        vault, r1, _ = self._seed()
        try:
            vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            replay = vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertTrue(replay.recipe_pinned)
            self.assertEqual(replay.recipe_version_id, r1.version_id)
            self.assertEqual(len(vault.list_roll_bindings()), 1)
        finally:
            vault.close()

    def test_rollback_keeps_pinned_recipe_binding_and_allows_recommit(self) -> None:
        vault, r1, ck0 = self._seed()
        try:
            vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            vault.commit_checkpoint_atomic(
                "b2", "d2", r1.version_id, 1, 2, 0.27, (0.02,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            vault.rollback_to_checkpoint(ck0.checkpoint_id, reason="pinning-rollback")
            # Binding survives rollback so the roll still has a verifiable recipe of record.
            binding = vault.get_roll_binding("PI-ROLL-OLD")
            self.assertIsNotNone(binding)
            self.assertEqual(binding.recipe_version_id, r1.version_id)
            self.assertFalse(vault.is_batch_effective("b2"))
            self.assertFalse(vault.is_batch_effective("b1"))
            self.assertFalse(vault.is_batch_effective("never-existed"))

            # The rolled-back batch id can be recommitted cleanly on the same pinned recipe.
            re_commit = vault.commit_checkpoint_atomic(
                "b2", "d2-fresh", r1.version_id, 0, 1, 0.235, (0.015,) * 6, 1e-3, 0.05, 10, 10.0,
                roll_id="PI-ROLL-OLD",
            )
            self.assertFalse(re_commit.idempotent_replay)
            self.assertTrue(re_commit.recipe_pinned)
            self.assertEqual(re_commit.recipe_version_id, r1.version_id)
        finally:
            vault.close()

    def test_switch_checkpoint_carries_step_lineage(self) -> None:
        vault, r1, _ = self._seed()
        try:
            vault.commit_checkpoint_atomic(
                "b1", "d1", r1.version_id, 0, 1, 0.23, (0.01,) * 6, 1e-3, 0.05, 10, 10.0,
            )
            r2 = vault.register_recipe_version(
                "pi-v2",
                feature_means=(32.0, 1.32, 1.22, 384.0, 43.0, 148.0),
                feature_stds=(4.5, 0.11, 0.11, 9.5, 4.5, 22.0),
                activate=True,
            )
            switch_ckpt = vault.seed_recipe_switch_checkpoint(
                r2.version_id, bias=0.23, coeffs=(0.01,) * 6,
                l2_reg=1e-3, base_lr=0.05, step_index=1,
            )
            self.assertEqual(switch_ckpt.version_id, r2.version_id)
            self.assertEqual(switch_ckpt.step_index, 1)
            self.assertEqual(vault.get_active_checkpoint().checkpoint_id, switch_ckpt.checkpoint_id)
        finally:
            vault.close()


if __name__ == "__main__":
    unittest.main()
