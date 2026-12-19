"""A18 memory release verification for main-process relay pool inspection (S18 §1.3 Q1)."""

import gc
import weakref

from rl import ppo
from rl.relay import generate

CFG = {"stage": "medieval", "difficulty": "prince"}


def test_training_pools_released_after_metadata_inspection(tmp_path, monkeypatch):
    prefix = tmp_path / "p"
    generate(
        output_prefix=prefix,
        ladder_bands="0:25,50:100",
        size=1,
        seed_start=1400005,
        **CFG,
    )
    p0 = prefix.with_name("p_b50_100.jsonl")
    p1 = prefix.with_name("p_b0_25.jsonl")
    refs = []
    real_load_pools = ppo.load_pools

    def spy_load_pools(*args, **kwargs):
        pools = real_load_pools(*args, **kwargs)
        refs.extend(weakref.ref(p) for p in pools)
        return pools

    monkeypatch.setattr(ppo, "load_pools", spy_load_pools)
    modes, versions, overlap, hold = ppo._inspect_relay_pools(
        [p0, p1], p0, "medieval", "prince"
    )
    gc.collect()
    assert len(refs) == 2
    assert all(r() is None for r in refs)
    assert modes == ["siege_contact", "siege_contact"]
    assert versions == [["0.3.5"], ["0.3.5"]]
    assert overlap == 1
    assert hold is not None
