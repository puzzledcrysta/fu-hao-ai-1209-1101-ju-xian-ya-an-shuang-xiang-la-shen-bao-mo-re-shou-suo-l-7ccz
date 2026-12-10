# pi_shrink_align — Technical Specification

## 1. Feature & Observation Schema

Each sensor record (`FilmZoneObservation`) represents one measurement from a polyimide biaxial stretching oven zone:

| Field | Type | Unit / Range | Notes |
| --- | --- | --- | --- |
| `roll_id` | `str` | non-empty | Film roll identifier (e.g. `PI-2026-R041`) |
| `zone_id` | `str` | non-empty | Oven zone identifier (e.g. `OVEN-Z1`) |
| `sample_seq` | `int` | `>= 0` | Monotonic sensor sequence within roll/zone |
| `film_thickness_um` | `float` | `5.0 – 250.0` | Film gauge in micrometers |
| `md_draw_ratio` | `float` | `1.0 – 3.0` | Machine-direction stretch ratio |
| `td_draw_ratio` | `float` | `1.0 – 3.0` | Transverse-direction stretch ratio |
| `oven_temp_c` | `float` | `200.0 – 500.0` (or high-offset shifted) | Oven zone temperature in Celsius |
| `dwell_sec` | `float` | `1.0 – 300.0` | Residence time in seconds |
| `moisture_ppm` | `float` | `0.0 – 2000.0` | Residual moisture in ppm |
| `observed_shrink_pct` | `float` | `0.0 – 5.0` | Measured thermal shrinkage percentage |
| `sample_weight` | `float` | `>= 0.0` | Sample importance weight (`0.0` for masked slots) |
| `is_padded` | `bool` | `true` / `false` | Padding / empty buffer slot marker |
| `event_ts` | `float` | UTC epoch seconds | Sensor capture timestamp |

Canonical ordering key for deterministic reduction:

```text
(roll_id, zone_id, sample_seq, round(event_ts, 6))
```

## 2. Numerical Contracts & Tolerances

- **Five-way Parity Tolerance**: `max_abs_diff <= 1e-11` across `single_sample`, `micro_batch`, `full_batch`, `shuffled`, and `multi_zone_sharded` updates for bias, all 6 feature coefficients, and weighted MSE loss.
- **Large-Offset Shift Invariance**: Adding `+1e8` to `oven_temp_c` preserves weighted variance and scaled z-scores within `1e-10`.
- **Constant Feature Guard**: Any feature with weighted standard deviation `< min_std_floor` (default `1e-9`) sets `scale = 1.0`, `is_constant = True`, and outputs scaled value `0.0`.
- **Sentinel Isolation**: Default sensor fault sentinels `{-999.0, -9999.0, 99999.0}` plus `NaN`/`+/-Inf` mark the record invalid (`valid_mask = False`, `effective_weight = 0.0`, scaled vector `[0.0] * 6`).
- **Gradient Step Formulation**:
  - Prediction: $\hat{y}_i = b + \sum_{j=0}^{5} w_j z_{ij}$
  - Weighted mean gradient over valid records:
    - $g_b = \frac{2}{W} \sum_{i \in \mathcal{V}} w_i (\hat{y}_i - y_i)$
    - $g_j = \frac{2}{W} \sum_{i \in \mathcal{V}} w_i (\hat{y}_i - y_i) z_{ij} + 2 \lambda w_j$
  - Norm clipping: if $\|g\|_2 > G_{\max}$, rescale $g \leftarrow g \cdot \frac{G_{\max}}{\|g\|_2}$.
  - Learning-rate decay: $\eta_t = \frac{\eta_0}{1 + \gamma \cdot t}$ where $t$ is `step_index`.

## 3. SQLite WAL Persistence Schema

Database mode: `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA foreign_keys=ON`.

- `film_recipe_versions`: versioned scaling parameters (`version_id`, `recipe_name`, `feature_means_json`, `feature_stds_json`, `sentinels_json`, `min_std_floor`, `is_active`, `created_ts`, `notes`).
- `shrink_checkpoints`: model parameter checkpoints pinned to `version_id` (`checkpoint_id`, `version_id`, `step_index`, `bias`, `coeffs_json`, `l2_reg`, `base_lr`, `batch_digest`, `is_active`, `created_ts`).
- `committed_roll_batches`: idempotency and audit ledger (`batch_id`, `version_id`, `checkpoint_id`, `sample_count`, `effective_weight`, `payload_digest`, `status`, `committed_ts`).
- `quarantined_zones`: isolated oven-zone anomalies linked to batch/checkpoint lifecycle (`quarantine_id`, `batch_id`, `roll_id`, `zone_id`, `reason`, `metric_value`, `threshold`, `created_ts`).
- `roll_recipe_bindings`: roll-to-recipe pin registry (`roll_id` PRIMARY KEY, `recipe_version_id`, `first_batch_id`, `pinned_ts`). A roll is pinned to the recipe active at its first committed batch and every continuation batch keeps scaling with that pinned version, even after a later recipe switch. Unseen rolls are pinned to the currently active recipe inside the commit transaction.

### Roll–Recipe Pinning and Continuation Rules

- Each batch resolves one scaling recipe per distinct `roll_id`: a known roll uses its pinned `recipe_version_id`; an unseen roll uses the active recipe and creates its binding atomically on commit.
- A continuation batch whose `expected_version_id` disagrees with the roll's pinned version is rejected with `409` (`OptimisticLockError`). The linear `expected_step_index` lock is still enforced, so stale or out-of-order continuations are rejected regardless of recipe pinning.
- Recipe switching activates the new recipe and seeds a matching checkpoint that carries forward the current weights and `step_index`, keeping the step lineage and rollback history coherent.
- Batches, checkpoints, and reconciliation digests all carry the effective `recipe_version_id`, so every verifiable result states the recipe that produced it.
- Rollback never deletes a `roll_recipe_bindings` row: the rolled-back roll remains attributable to its recipe of record and may recommit cleanly on that same pinned recipe.

### Reconciliation View Purity

- The in-memory "latest digest" cursor only advances after a batch is actually committed (not on a hold or a `409`), and idempotent replays never move it backwards.
- `GET /api/film/reconcile` hides any digest whose batch is no longer in force (`status != 'committed'`); a rollback invalidates the cursor and isolates rolled-back quarantines, so the current reconciliation view only ever reports still-effective batches.

## 4. CLI & HTTP API Contracts

### CLI (`python3 -m pi_shrink_align.cli`)

- `demo`: Runs a multi-zone roll update with reconciliation and SQLite checkpointing, printing a JSON summary.
- `bench --items <N> --batches <B>`: Streams `N` observations across `B` batches under `tracemalloc`, reporting items/sec, peak memory KiB, and parity status.
- `fault-replay`: Executes five-way numeric parity plus optimistic-lock conflict, idempotent replay, and rollback dirty-state verification.
- `serve --host <HOST> --port <PORT>`: Starts `ThreadingHTTPServer` (default port `18480`).

### HTTP Endpoints

- `GET /healthz` -> `200 {"status": "ok", "active_version_id": ..., "active_step_index": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/film/batches` -> Ingests `{"batch_id", "cutoff_ts", "expected_version_id", "expected_step_index", "micro_batch_size", "records", [...]}`; resolves each roll's pinned recipe, returns `200` on commit/idempotent replay (response adds `roll_id`, `recipe_version_id`, `recipe_name`, `recipe_pinned`), `409` on optimistic lock, pinned-recipe mismatch, or batch conflict, `422` on reconciliation hold or invalid payload. Holds and `409`s do not move the latest reconciliation cursor.
- `GET /api/film/versions` -> `200 {"recipes": [...], "active_checkpoint": ..., "checkpoints": [...], "batches": [...], "roll_bindings": [...]}` where `roll_bindings` is the auditable roll-to-pinned-recipe registry.
- `POST /api/film/rollback` -> Rolls back to `{"target_checkpoint_id", "reason"}`; returns `200` with restored checkpoint or `404` if missing. Rollback invalidates the latest reconciliation digest and restores the target checkpoint's recipe as active, while roll-recipe pins remain intact.
- `GET /api/film/reconcile` -> `200 {"latest_digest": ..., "quarantined_zones": [...]}`; `latest_digest` is empty once its batch is rolled back or otherwise no longer in force.
