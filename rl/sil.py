"""Positive-return self-imitation with lossless, byte-bounded replay."""

import heapq
import math
import random
import struct
import zlib
from collections import Counter, deque

import numpy as np

LEGACY_MAGIC = b"VICSIL2!"
MAGIC = b"VICSIL3!"
SOURCE = struct.Struct("<qQ")
MAX_CAPACITY = 8192
# Charge for Python records, scalars, bytes headers, and container slots too.
OVERHEAD = 320
REPLAY_BYTES = 13_000_000
PENDING_BYTES = 16_000_000
RECORD = struct.Struct("<dQqI")


class SILBuffer:
    """Keep high discounted returns. Pending suffixes span PPO updates."""

    def __init__(
        self,
        obs,
        capacity=MAX_CAPACITY,
        seed=0,
        balance_pools=False,
        max_per_seed: int = 0,
    ):
        if not 1 <= capacity <= MAX_CAPACITY:
            raise ValueError("sil_capacity must be in [1,8192]")
        if type(max_per_seed) is not int or max_per_seed < 0:
            raise ValueError("max_per_seed must be a nonnegative integer")
        self.max_per_seed = max_per_seed
        # Sequence -> (pool, snapshot seed, first sequence of the episode).
        # Only live transitions are indexed, never pending or discarded episodes.
        self.sources = {}
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.layout = np.dtype([(k, v.dtype, v.shape[1:]) for k, v in obs.items()])
        workers = len(next(iter(obs.values())))
        self.pending = [deque() for _ in range(workers)]
        self.pending_bytes = [0] * workers
        self.pending_dropped_steps = 0
        self.balance_pools = balance_pools
        self.heaps = {}
        self.pool_sizes = Counter()
        self.sequence = self.used = 0

    def __len__(self):
        return sum(self.pool_sizes.values())

    def reset_step_stats(self):
        self.pending_dropped_steps = 0

    @property
    def nbytes(self):
        return self.used + sum(self.pending_bytes)

    @property
    def best_return(self):
        return max((r[0] for heap in self.heaps.values() for r in heap), default=None)

    @property
    def unique_seeds(self):
        return len({seed for _, seed, _ in self.sources.values()})

    def _discard(self, row):
        _, seq, _, data, key = row
        self.sources.pop(seq, None)
        self.pool_sizes[key] -= 1
        if not self.pool_sizes[key]:
            del self.pool_sizes[key]
        self.used -= len(data) + OVERHEAD

    def _trim_episodes(self, incoming=None):
        """Keep newest episodes per (pool, seed), including a prospective insertion."""
        if not self.max_per_seed:
            return
        groups = {}
        for key, seed, episode in self.sources.values():
            if incoming is None or (key, seed) == incoming[:2]:
                groups.setdefault((key, seed), set()).add(episode)
        if incoming is not None:
            groups.setdefault(incoming[:2], set()).add(incoming[2])
        expired = {
            e for ids in groups.values() for e in sorted(ids)[: -self.max_per_seed]
        }
        if not expired:
            return
        for bucket, heap in list(self.heaps.items()):
            kept = []
            for row in heap:
                source = self.sources.get(row[1])
                if source is not None and source[2] in expired:
                    self._discard(row)
                else:
                    kept.append(row)
            if not kept:
                del self.heaps[bucket]
            elif len(kept) != len(heap):
                heapq.heapify(kept)
                self.heaps[bucket] = kept

    def _insert(self, score, sequence, action, payload, pool_key="0", source=None):
        size = len(payload) + OVERHEAD
        if score <= 0 or not math.isfinite(score) or size > REPLAY_BYTES:
            return
        if source is not None:
            self.sources[sequence] = source
        self.sequence = max(self.sequence, sequence)
        bucket = pool_key if self.balance_pools else None
        heapq.heappush(
            self.heaps.setdefault(bucket, []),
            (score, sequence, action, payload, pool_key),
        )
        self.pool_sizes[pool_key] += 1
        self.used += size
        while self.used > REPLAY_BYTES or len(self) > self.capacity:
            # Among equally large pools evict the weakest, then oldest record.
            victim = min(
                self.heaps, key=lambda k: (-len(self.heaps[k]), self.heaps[k][0][:2])
            )
            heap = self.heaps[victim]
            self._discard(heapq.heappop(heap))
            if not heap:
                del self.heaps[victim]

    def _finish(self, queue, gamma, pool_key, seed=None):
        score = 0.0
        source = None
        key = str(pool_key)
        while queue:
            reward, a, data = queue.pop()
            score = reward + gamma * score
            if (
                seed is not None
                and source is None
                and score > 0
                and math.isfinite(score)
            ):
                source = (key, int(seed), self.sequence + 1)
                self._trim_episodes(source)
            self._insert(score, self.sequence + 1, a, data, key, source)

    def add_episode(self, episode, gamma=0.99, pool_key="0", seed: int | None = None):
        """Add chronological (unbatched observation, action, reward) triples."""
        queue = deque()
        used = 0
        for obs, action, reward in episode:
            if (
                not 0 <= action < len(obs["action_mask"])
                or not obs["action_mask"][action]
            ):
                raise ValueError("Illegal replay action")
            data = zlib.compress(
                b"".join(obs[k].tobytes() for k in self.layout.names), 1
            )
            queue.append((float(reward), int(action), data))
            used += len(data) + OVERHEAD
            while used > PENDING_BYTES or len(queue) > self.capacity:
                used -= len(queue.popleft()[2]) + OVERHEAD
                self.pending_dropped_steps += 1
        self._finish(queue, gamma, pool_key, seed)

    def observe(self, obs, actions, rewards, done, gamma, pool_keys=None, seeds=None):
        for i, queue in enumerate(self.pending):
            action = int(actions[i])
            if (
                not 0 <= action < len(obs["action_mask"][i])
                or not obs["action_mask"][i, action]
            ):
                raise ValueError("Illegal replay action")
            payload = zlib.compress(
                b"".join(obs[k][i].tobytes() for k in self.layout.names), 1
            )
            queue.append((float(rewards[i]), action, payload))
            self.pending_bytes[i] += len(payload) + OVERHEAD
            while (
                self.pending_bytes[i] > PENDING_BYTES // len(self.pending)
                or len(queue) > self.capacity
            ):
                self.pending_bytes[i] -= len(queue.popleft()[2]) + OVERHEAD
                self.pending_dropped_steps += 1
            if done[i]:
                self._finish(
                    queue,
                    gamma,
                    pool_keys[i] if pool_keys is not None else "0",
                    seeds[i] if seeds is not None else None,
                )
                self.pending_bytes[i] = 0

    def sample(self, size=32):
        if self.balance_pools and self.heaps:
            # Two uniform draws give each nonempty pool the same mass, even for a singleton.
            heaps = list(self.heaps.values())
            rows = [
                self.rng.choice(self.rng.choice(heaps))
                for _ in range(min(size, len(self)))
            ]
        else:
            rows = self.rng.sample(self.heaps.get(None, []), min(size, len(self)))
        batch = np.empty(len(rows), dtype=self.layout)
        for i, (_, _, _, data, _) in enumerate(rows):
            batch[i] = np.frombuffer(zlib.decompress(data), dtype=self.layout, count=1)[
                0
            ]
        obs = {k: batch[k].copy() for k in self.layout.names}
        return obs, [r[2] for r in rows], [r[0] for r in rows]

    def save(self, path):
        # Stream only completed transitions. Resume resets all environments.
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(MAGIC)
            for heap in self.heaps.values():
                for score, seq, action, data, key in heap:
                    encoded = key.encode()
                    f.write(RECORD.pack(score, seq, action, len(data)))
                    f.write(struct.pack("<H", len(encoded)))
                    f.write(encoded)
                    _, seed, episode = self.sources.get(seq, (key, 0, 0))
                    f.write(SOURCE.pack(seed, episode))
                    f.write(data)
        tmp.replace(path)

    def load(self, path):
        with path.open("rb") as f:
            version = f.read(len(MAGIC))
            tagged = version in (MAGIC, LEGACY_MAGIC)
            if not tagged:
                f.seek(0)
            while header := f.read(RECORD.size):
                score, seq, action, size = RECORD.unpack(header)
                if size > self.layout.itemsize + 1024:
                    raise ValueError("Invalid SIL record size")
                key = "0"
                if tagged:
                    (key_size,) = struct.unpack("<H", f.read(2))
                    key = f.read(key_size).decode()
                source = None
                if version == MAGIC:
                    seed, episode = SOURCE.unpack(f.read(SOURCE.size))
                    if episode:
                        source = (key, seed, episode)
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("Truncated SIL record")
                self._insert(score, seq, action, data, key, source)
        self._trim_episodes()


def sil_loss(logits, values, actions, returns):
    """Only the critic term differentiates through the positive advantage."""
    import torch

    advantage = (returns - values).clamp_min(0)
    logp = (
        torch.log_softmax(logits.float(), dim=-1).gather(1, actions[:, None]).squeeze(1)
    )
    return (-logp * advantage.detach() + 0.5 * advantage.square()).mean()
