"""Two birds at once: the pairs are really two species, and the shares are counted right."""

import numpy as np
import torch

from birdsound_ml.evaluation.two_species import found_together, pick_pairs


def test_pairs_are_always_two_different_species() -> None:
    species = torch.tensor([0, 0, 0, 1, 2, 2, -1, -1])  # -1: no bird
    first, second = pick_pairs(species, 200, seed=0)
    assert len(first) == len(second) == 200
    assert (species[first] != species[second]).all()
    assert (species[first] >= 0).all()
    assert (species[second] >= 0).all()


def test_shares_of_pairs() -> None:
    thresholds = np.array([0.5, 0.2, 0.5])
    alone = np.array([[0.9, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.4]])
    species = np.array([0, 1, 2])
    first, second = np.array([0, 0]), np.array([1, 2])
    # The first mix: both are above their own thresholds. The second: only species 0 is
    mixed = np.array([[0.6, 0.25, 0.0], [0.9, 0.0, 0.1]])
    shares = found_together(mixed, alone, species, first, second, thresholds)
    assert shares["both"] == 0.5
    assert shares["one"] == 0.5
    assert shares["none"] == 0.0
    # Window 2 is not recognised even alone, so the second pair says nothing about mixing
    assert shares["both_if_each_known_alone"] == 1.0
