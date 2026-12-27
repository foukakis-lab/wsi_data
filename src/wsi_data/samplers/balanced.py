# https://towardsdatascience.com/demystifying-pytorchs-weightedrandomsampler-by-example-a68aceccb452
"""Draw items for training so that every label is used about equally often."""
import torch
import numpy as np

from wsi_data.datasets.h5_datasets import DatasetHDF5


def get_weighted_random_sampler(
    dataset, label_key: str = "labels", replacement: bool = True
):
    """
    Returns a WeightedRandomSampler for a given dataset.
    The weights are calculated by taking the inverse of the class frequency.

    :param dataset: a FeatureDatasetHDF5, a DatasetHDF5 with class labels, or another dataset whose
        `get_label_distribution(label_key=...)` returns ((values, counts), labels). In a DatasetHDF5, one label for the
        whole slide counts for every image.
    :param label_key: name of the label in the `data_cols` of the dataset; always "labels" for a DatasetHDF5
    :param replacement: if True, an item can be drawn several times. If False, every item is drawn once and the
        weights only change the order.
    :return: a sampler for a DataLoader, which draws as many items as the dataset has
    :raises ValueError: if an item has more than one label, or a DatasetHDF5 has no class labels
    """
    # A subclass can have its own get_label_distribution(label_key=...), which is used like that of other datasets.
    if getattr(type(dataset), "get_label_distribution", None) is DatasetHDF5.get_label_distribution:
        labels = dataset._class_labels(label_key)
        class_sample_count = np.unique(labels, return_counts=True)
    else:
        class_sample_count, labels = dataset.get_label_distribution(label_key=label_key)
    labels = np.asarray(labels)
    if labels.size != len(labels):
        raise ValueError(f"Sampling needs one label per item, got labels of shape {labels.shape}")
    values, counts = class_sample_count
    weight = dict(zip(np.asarray(values).tolist(), 1.0 / np.asarray(counts, dtype=float)))
    samples_weight = torch.tensor([weight[label] for label in labels.ravel().tolist()])
    return torch.utils.data.WeightedRandomSampler(
        weights=samples_weight, num_samples=len(samples_weight), replacement=replacement
    )
