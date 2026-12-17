from collections import Counter

import pytest
import torch

from sup_pata.data.sampler import TaskSampler

from conftest import RandomImageDataset, TwoViews


@pytest.mark.parametrize("vicreg", [False, True])
def test_task_sampler_episode(vicreg):
    ds = RandomImageDataset(data_type="train", transform=TwoViews() if vicreg else None)
    n_way, n_shot, n_query = 3, 2, 4
    sampler = TaskSampler(ds, n_way=n_way, n_shot=n_shot, n_query=n_query, n_tasks=5, vicreg_training=vicreg)
    batches = list(iter(sampler))
    assert len(batches) == len(sampler) == 5

    for indices in batches:
        assert len(indices) == n_way * (n_shot + n_query)
        per_class = Counter(ds.label[i] for i in indices)
        assert len(per_class) == n_way
        assert set(per_class.values()) == {n_shot + n_query}

        sp, sp_labels, q, q_labels, cls_ids = sampler.episodic_collate_fn([ds[i] for i in indices])
        if vicreg:
            assert sp.shape == (2, n_way * n_shot, 3, 16, 16)
            assert q.shape == (2, n_way * n_query, 3, 16, 16)
        else:
            assert sp.shape == (n_way * n_shot, 3, 16, 16)
            assert q.shape == (n_way * n_query, 3, 16, 16)
        assert sp_labels.shape == (n_way * n_shot,)
        assert q_labels.shape == (n_way * n_query,)
        assert set(sp_labels.tolist()) == set(range(n_way))

        # episode labels index into cls_ids and map back to the dataset labels
        support_idx = [i for c in range(n_way) for i in indices[c * (n_shot + n_query):c * (n_shot + n_query) + n_shot]]
        query_idx = [i for c in range(n_way) for i in indices[c * (n_shot + n_query) + n_shot:(c + 1) * (n_shot + n_query)]]
        assert cls_ids[sp_labels].tolist() == [ds.label[i] for i in support_idx]
        assert cls_ids[q_labels].tolist() == [ds.label[i] for i in query_idx]


def test_task_sampler_checks_dataset_size():
    ds = RandomImageDataset(data_type="train")
    with pytest.raises(ValueError):
        TaskSampler(ds, n_way=10, n_shot=1, n_query=1, n_tasks=1)
    with pytest.raises(ValueError):
        TaskSampler(ds, n_way=2, n_shot=5, n_query=5, n_tasks=1)  # smallest class has 6
