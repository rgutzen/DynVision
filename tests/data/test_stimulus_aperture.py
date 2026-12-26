"""The size-tuning stimulus: an image seen through a centered circular aperture.

``StimulusApertureDataLoader`` keeps the pixels within ``radius`` times the
image half-width of the image center and sets the rest to ``non_input_value``,
the blank screen before and after the stimulus (mean gray for normalized
input).
"""

import math

import pytest
import torch
from torch.utils.data import TensorDataset

from dynvision.data.dataloader import (
    StimulusApertureDataLoader,
    aperture_mask,
    get_data_loader,
    get_data_loader_class,
)


def test_small_aperture_keeps_the_central_pixels():
    # 16 x 16 image, radius 0.25 -> 2 px. Pixel centers lie at +-0.5, +-1.5, ...
    # from the image center. Inside (d^2 <= 4): the 4 pixels at (0.5, 0.5) and
    # the 8 at (0.5, 1.5); (1.5, 1.5) has d^2 = 4.5 and is outside.
    mask = aperture_mask(16, 16, 0.25)
    assert mask.shape == (16, 16)
    assert mask.sum().item() == 12
    assert mask[6:10, 6:10].sum().item() == 12
    assert mask[6, 6].item() == 0  # (1.5, 1.5) from the center
    assert mask[7, 6].item() == 1  # (0.5, 1.5)


def test_full_aperture_is_the_inscribed_circle():
    # radius 1 -> 8 px: the middle rows and columns are inside to the border,
    # the corners are outside, and the area is close to pi r^2
    mask = aperture_mask(16, 16, 1.0)
    assert mask[7].sum().item() == 16 and mask[:, 8].sum().item() == 16
    for y, x in [(0, 0), (0, 15), (15, 0), (15, 15)]:
        assert mask[y, x].item() == 0
    assert torch.equal(mask, mask.flip(0)) and torch.equal(mask, mask.T)
    assert abs(mask.sum().item() - math.pi * 8**2) < 0.05 * math.pi * 8**2


def test_mask_grows_with_the_radius():
    areas = [aperture_mask(32, 32, r).sum().item() for r in (0.05, 0.18, 0.43, 1.0)]
    assert areas == sorted(areas) and areas[0] >= 1


def test_negative_radius_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        aperture_mask(8, 8, -0.1)


def _loader(radius, non_input_value=0.0, n_timesteps=6, intro=1, stim=3):
    images = torch.full((2, 3, 16, 16), 0.7)
    labels = torch.tensor([3, 5])
    return get_data_loader(
        TensorDataset(images, labels),
        dataloader="StimulusAperture",
        batch_size=2,
        data_timesteps=n_timesteps,
        intro_duration=intro,
        stimulus_duration=stim,
        radius=radius,
        non_input_value=non_input_value,
    )


def test_loader_is_registered_under_its_config_name():
    assert get_data_loader_class("StimulusAperture") is StimulusApertureDataLoader


def test_loader_masks_the_stimulus_period_only():
    loader = _loader(radius=0.25, non_input_value=0.0)
    assert loader.aperture_radius == 0.25  # set through the 'radius' alias
    data, labels = next(iter(loader))
    assert data.shape == (2, 6, 3, 16, 16)

    mask = aperture_mask(16, 16, 0.25).bool()
    stimulus = data[:, 1:4]
    assert torch.all(stimulus[..., mask] == 0.7)  # image unchanged inside
    assert torch.all(stimulus[..., ~mask] == 0.0)  # gray outside
    assert torch.all(data[:, 0] == 0.0) and torch.all(data[:, 4:] == 0.0)
    assert labels[:, 1:4].tolist() == [[3, 3, 3], [5, 5, 5]]
    assert torch.all(labels[:, 0] == -1) and torch.all(labels[:, 4:] == -1)


def test_outside_takes_the_blank_screen_value():
    data, _ = next(iter(_loader(radius=0.5, non_input_value=-0.25)))
    mask = aperture_mask(16, 16, 0.5).bool()
    assert torch.all(data[:, 1:4][..., ~mask] == -0.25)
    assert torch.all(data[:, 0] == -0.25)  # the intro shows the same gray


def test_too_short_sequence_is_rejected():
    with pytest.raises(ValueError, match="Not enough time steps"):
        _loader(radius=0.5, n_timesteps=3, intro=1, stim=3)
