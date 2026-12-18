"""Shuffle locally length-sorted batches without dropping long sentence pairs."""

import random

from torch.utils.data import DataLoader, Subset


class LengthBatchSampler:
    def __init__(self, lengths, batch_size, seed):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch, skip=0):
        rng = random.Random(self.seed + epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        batches = []
        # Random pools vary neighbours between epochs. Limit padding for outliers.
        pool = 100 * self.batch_size
        for start in range(0, len(order), pool):
            indices = sorted(order[start:start + pool], key=self.lengths.__getitem__, reverse=True)
            pos = 0
            while pos < len(indices):
                length = self.lengths[indices[pos]]
                size = max(1, min(self.batch_size, 4096 // length, 524288 // (length ** 2)))
                batches.append(indices[pos:pos + size])
                pos += size
        rng.shuffle(batches)
        if not 0 <= skip <= len(batches):
            raise ValueError("Invalid checkpoint batch offset.")
        self.batches = batches[skip:]

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


def bucket_training_loader(loader, seed):
    dataset = loader.dataset
    base, indices = (dataset.dataset, dataset.indices) if isinstance(dataset, Subset) else (dataset, range(len(dataset)))
    lengths = [base.batch_length(i) for i in indices]
    sampler = LengthBatchSampler(lengths, loader.batch_size, seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=loader.collate_fn,
                      generator=loader.generator, pin_memory=loader.pin_memory)
