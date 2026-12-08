import math
import os
import torch
from torch.utils.data.sampler import Sampler


class EnlargedSampler(Sampler):
    """Sampler that restricts data loading to a subset of the dataset.

    Modified from torch.utils.data.distributed.DistributedSampler
    Support enlarging the dataset for iteration-based training, for saving
    time when restart the dataloader after each epoch

    Args:
        dataset (torch.utils.data.Dataset): Dataset used for sampling.
        num_replicas (int | None): Number of processes participating in
            the training. It is usually the world_size.
        rank (int | None): Rank of the current process within num_replicas.
        ratio (int): Enlarging ratio. Default: 1.
    """

    def __init__(self, dataset, num_replicas, rank, ratio=1):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = math.ceil(len(self.dataset) * ratio / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        # deterministically shuffle based on epoch
        g = torch.Generator()
        g.manual_seed(self.epoch)
        indices = torch.randperm(self.total_size, generator=g).tolist()

        dataset_size = len(self.dataset)
        indices = [v % dataset_size for v in indices]

        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def task_of_path(path):
    """Task name of an all-in-one sample: the filename prefix before the first '_' (e.g. 'desplash_0001.jpg')."""
    return os.path.basename(path).split('_')[0]


class TaskBalancedSampler(Sampler):
    """Iteration-based sampler that re-weights the degradation tasks of a combined (all-in-one) dataset.

    Each draw first picks a task t with probability p_t proportional to n_t ** alpha (n_t = number of images of the
    task), then an image of that task uniformly at random (with replacement). alpha=1 reproduces the natural task
    mix of uniform image sampling, alpha=0 gives every task the same share, and values in between interpolate
    (temperature sampling). The length and epoch logic match ``EnlargedSampler``, so the iteration arithmetic in
    ``train.py`` does not change.

    The task of index i is ``task_of_path(dataset.paths[i]['gt_path'])``.

    Args:
        dataset (torch.utils.data.Dataset): Dataset with a ``paths`` list of dicts holding ``gt_path``.
        num_replicas (int): Number of processes (world size).
        rank (int): Rank of the current process.
        ratio (int): Enlarging ratio. Default: 1.
        alpha (float): Task-sampling temperature. Default: 0.5.
        seed (int): Base seed; the epoch's generator is seeded with ``seed + epoch``. Default: 0.
    """

    def __init__(self, dataset, num_replicas, rank, ratio=1, alpha=0.5, seed=0):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.seed = seed
        self.alpha = float(alpha)
        self.num_samples = math.ceil(len(self.dataset) * ratio / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

        groups = {}
        for i, p in enumerate(dataset.paths):
            groups.setdefault(task_of_path(p['gt_path']), []).append(i)
        self.tasks = sorted(groups)
        self.task_indices = [torch.tensor(groups[t], dtype=torch.long) for t in self.tasks]
        counts = torch.tensor([len(groups[t]) for t in self.tasks], dtype=torch.float64)
        weights = counts**self.alpha
        self.task_probs = weights / weights.sum()
        self.task_counts = counts

    def summary(self):
        """Lines describing each task: images, natural share, sampled share, expected draws per image per epoch."""
        n = self.task_counts.sum()
        lines = [f'TaskBalancedSampler (alpha={self.alpha:g}, {self.total_size} draws per epoch):']
        for t, c, p in zip(self.tasks, self.task_counts.tolist(), self.task_probs.tolist()):
            lines.append(f'\t{t:<10} images {int(c):>5}  natural {c / n:6.1%}  sampled {p:6.1%}  '
                         f'draws/image/epoch {p * self.total_size / c:7.1f}')
        return '\n'.join(lines)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        task_ids = torch.multinomial(self.task_probs, self.total_size, replacement=True, generator=g)
        indices = torch.empty(self.total_size, dtype=torch.long)
        for k, idx in enumerate(self.task_indices):
            sel = task_ids == k
            picks = torch.randint(len(idx), (int(sel.sum()), ), generator=g)
            indices[sel] = idx[picks]
        indices = indices[self.rank:self.total_size:self.num_replicas].tolist()
        assert len(indices) == self.num_samples
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
