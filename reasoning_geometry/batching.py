from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, Iterator, List, Sequence

from torch.utils.data import Sampler


def bucket_indices_by_count(counts: Sequence[int]) -> Dict[int, List[int]]:
    buckets: Dict[int, List[int]] = defaultdict(list)
    for index, count in enumerate(counts):
        if count < 0:
            raise ValueError("counts must be non-negative.")
        buckets[int(count)].append(index)
    return dict(buckets)


def build_bucketed_batches(
    counts: Sequence[int],
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 0,
    drop_last: bool = False,
    curriculum_lengths: Sequence[int] | None = None,
    curriculum_shuffle_ties: bool = True,
) -> list[list[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if curriculum_lengths is not None and len(curriculum_lengths) != len(counts):
        raise ValueError("curriculum_lengths must match counts length.")

    buckets = bucket_indices_by_count(counts)
    rng = random.Random(seed)
    batches: list[list[int]] = []
    for count in sorted(buckets):
        bucket_indices = list(buckets[count])
        if curriculum_lengths is not None:
            ordered_bucket_indices: list[int] = []
            curriculum_value_to_indices: Dict[int, list[int]] = defaultdict(list)
            for index in bucket_indices:
                curriculum_value_to_indices[int(curriculum_lengths[index])].append(index)
            for curriculum_value in sorted(curriculum_value_to_indices):
                tied_indices = list(curriculum_value_to_indices[curriculum_value])
                if shuffle and curriculum_shuffle_ties:
                    rng.shuffle(tied_indices)
                ordered_bucket_indices.extend(tied_indices)
            bucket_indices = ordered_bucket_indices
        elif shuffle:
            rng.shuffle(bucket_indices)
        for start in range(0, len(bucket_indices), batch_size):
            batch = bucket_indices[start : start + batch_size]
            if len(batch) < batch_size and drop_last:
                continue
            batches.append(batch)

    if shuffle and curriculum_lengths is None:
        rng.shuffle(batches)
    return batches


class BucketedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        counts: Sequence[int],
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.counts = list(counts)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        batches = build_bucketed_batches(
            self.counts,
            self.batch_size,
            shuffle=self.shuffle,
            seed=self.seed + self._epoch,
            drop_last=self.drop_last,
        )
        return iter(batches)

    def __len__(self) -> int:
        bucket_sizes = map(len, bucket_indices_by_count(self.counts).values())
        if self.drop_last:
            return sum(bucket_size // self.batch_size for bucket_size in bucket_sizes)
        return sum(math.ceil(bucket_size / self.batch_size) for bucket_size in bucket_sizes)
