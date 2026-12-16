from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from rotator_library.usage_manager import UsageManager
from rotator_library.usage_persistence import _credential_fingerprint as fingerprint
from rotator_library.usage_persistence import safe_usage_data_for_persistence
from rotator_library.usage_recovery import restore_usage


def test_opaque_ids_and_fair_cycles_are_stable() -> None:
    key = "fake-key"
    other = fingerprint("retired")
    alias = fingerprint(fingerprint(key))
    cycle = {"exhausted": [alias, other, fingerprint(key)]}
    data = {other: {}, "__fair_cycle__": {"provider": {"tier": {"group": cycle}}}}
    restore_usage(data, [key])
    assert cycle["exhausted"] == [key, other]
    safe = safe_usage_data_for_persistence(data)
    assert safe_usage_data_for_persistence(safe) == safe
    assert other in safe
    assert key not in json.dumps(safe)


def test_prior_periods_are_archived_once() -> None:
    key = "fake-key"
    first = fingerprint(key)
    old = {
        "models": {"model": {"success_count": 3, "quota_reset_ts": 100}},
        "daily": {"date": "2026-01-01", "models": {"other": {"success_count": 2}}},
        "global": {"models": {"other": {"success_count": 4}}},
    }
    new = {
        "models": {"model": {"success_count": 1, "window_start_ts": 120}},
        "daily": {"date": "2026-01-02", "models": {}},
    }
    data = restore_usage({first: new, fingerprint(first): old}, [key])
    assert data[key]["models"]["model"]["success_count"] == 1
    assert data[key]["global"]["models"] == {
        "model": {"success_count": 3},
        "other": {"success_count": 6},
    }


@pytest.mark.asyncio
async def test_restart_merges_disjoint_history_and_rotates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_GO_API_BASE", "https://example.invalid")
    path = tmp_path / "usage.json"
    a, b = "fake-key-a", "fake-key-b"
    model = "opencode_go/model"

    def daily(n: int) -> dict:
        return {
            "daily": {"models": {model: {"success_count": n, "prompt_tokens": 2 * n}}},
            "global": {"models": {}},
            "failures": {},
            "model_cooldowns": {},
        }

    alias = fingerprint(a)
    deep = alias
    for _ in range(52):
        deep = fingerprint(deep)
    path.write_text(
        json.dumps(
            {
                alias: daily(1),
                fingerprint(alias): daily(2),
                deep: daily(3),
                fingerprint(b): daily(5),
            }
        )
    )

    def restart() -> UsageManager:
        return UsageManager(path, daily_reset_time_utc=None, credentials=(a, b, a))

    manager = restart()
    chosen = await manager.acquire_key([a, b], model, time.time() + 2)
    assert chosen == b
    await manager.release_key(chosen, model)
    await manager.record_success(b, model)
    saved = path.read_text()
    assert a not in saved and b not in saved
    assert set(json.loads(saved)) == {alias, fingerprint(b)}
    manager = restart()
    await manager.reload_from_disk()
    assert manager._get_usage_count(a, model) == manager._get_usage_count(b, model) == 6
    assert manager._get_usage_count(a, model, "prompt_tokens") == 12
    await manager._save_usage()
    assert path.read_text() == saved
