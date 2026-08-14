from subset_sequential_sampler import BalancedSampler


def test_balanced_sampler_len_before_iter():
    supervised = [0, 1, 2]
    unsupervised = [3, 4, 5]
    sampler = BalancedSampler(
        indices=list(range(6)),
        supervised=supervised,
        unsupervised=unsupervised,
        ratio=1,
    )
    # __len__ must be correct before the first call to __iter__
    assert len(sampler) == 6
    items = list(sampler)
    assert len(items) == 6


def test_balanced_sampler_len_with_ratio():
    supervised = [0, 1]
    unsupervised = [2, 3, 4, 5, 6, 7]
    sampler = BalancedSampler(
        indices=list(range(8)),
        supervised=supervised,
        unsupervised=unsupervised,
        ratio=2,
    )
    expected_len = len(supervised) * (1 + 2)
    assert len(sampler) == expected_len
    assert len(list(sampler)) == expected_len
