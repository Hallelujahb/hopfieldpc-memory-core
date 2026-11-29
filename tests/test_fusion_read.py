"""Logit-fusion read: memory adds class evidence without overwriting the classifier."""

import pytest
import torch

from hopfieldpc.functional import fusion_read, prototype_class_mass


def _setup(k=2, classes=10, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    templates = (torch.rand(classes, d, generator=g) > 0.7).float()
    memory = torch.cat([templates] * k)
    labels = torch.arange(classes).repeat(k)
    return templates, memory, labels


def test_class_mass_is_a_distribution_and_finds_the_class():
    t, m, y = _setup()
    mass = prototype_class_mass(t, m, y, beta=50.0)
    assert mass.shape == (10, 10)
    assert torch.allclose(mass.sum(-1), torch.ones(10), atol=1e-5)
    assert mass.argmax(-1).tolist() == list(range(10))


def test_lam_zero_is_plain_log_softmax():
    t, m, y = _setup()
    logits = torch.randn(10, 10, generator=torch.Generator().manual_seed(1))
    out = fusion_read(logits, t, m, y, lam=0.0)
    assert torch.allclose(out, torch.log_softmax(logits, -1), atol=1e-6)


def test_memory_can_correct_a_wrong_but_weak_classifier():
    t, m, y = _setup()
    q = t[3:4]
    logits = torch.zeros(1, 10)
    logits[0, 7] = 1.0                                   # head wrongly prefers class 7
    assert fusion_read(logits, q, m, y, lam=0.0).argmax(-1).item() == 7
    assert fusion_read(logits, q, m, y, lam=2.0).argmax(-1).item() == 3


def test_confident_classifier_is_not_overridden_by_small_lam():
    t, m, y = _setup()
    q = t[3:4]
    logits = torch.zeros(1, 10)
    logits[0, 7] = 40.0                                  # very confident head
    assert fusion_read(logits, q, m, y, lam=0.05).argmax(-1).item() == 7


def test_validation_errors():
    t, m, y = _setup()
    logits = torch.zeros(10, 10)
    with pytest.raises(ValueError):
        fusion_read(logits, t, m, y[:-1])                # labels length mismatch
    with pytest.raises(ValueError):
        fusion_read(logits, t, m, y, lam=-1.0)
    with pytest.raises(ValueError):
        fusion_read(torch.zeros(10, 5), t, m, y)         # label id >= num_classes
    with pytest.raises(ValueError):
        fusion_read(torch.zeros(3, 10), t, m, y)         # batch mismatch
