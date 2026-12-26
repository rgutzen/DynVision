"""``response_resolution: center`` stores the statistics of the central units.

Size tuning needs the units whose receptive fields sit at the aperture center:
the mean over all units of a population grows with the aperture, because a
larger aperture drives more receptive fields. The center resolution averages
over the central ceil(g/4) x ceil(g/4) grid positions of each population.
"""

import numpy as np
import pytest
import torch

from dynvision.base.storage import StorageBuffer, center_window


@pytest.mark.parametrize(
    "grid, size, start",
    [(8, 2, 3), (7, 2, 2), (56, 14, 21), (1, 1, 0), (3, 1, 1)],
)
def test_center_window_takes_a_quarter_of_the_grid(grid, size, start):
    positions = torch.arange(grid).view(1, 1, 1, 1, grid).expand(1, 1, 1, grid, grid)
    window = center_window(positions)
    assert window.shape[-2:] == (size, size)
    assert window[0, 0, 0, 0].tolist() == list(range(start, start + size))


def test_center_window_of_a_rectangular_grid():
    window = center_window(torch.zeros(2, 3, 4, 12, 20))
    assert window.shape == (2, 3, 4, 3, 5)


def _storage(resolution):
    return StorageBuffer(
        max_responses=1,
        response_strategy="fixed",
        response_resolution=resolution,
        cpu_offload=False,
        thread_safe=False,
    )


def _units():
    """[batch=2, time=3, channels=4, y=8, x=8]: -2 in the central 2 x 2, 10 around it."""
    units = torch.full((2, 3, 4, 8, 8), 10.0)
    units[..., 3:5, 3:5] = -2.0
    units[1] *= 3  # the second sample responds three times as strongly
    units[:, 2] *= 0.5  # the last step at half the response
    return units


def test_center_statistics_of_a_known_tensor():
    storage = _storage("center")
    storage.store_responses({"V1_L23": _units(), "classifier": torch.randn(2, 3, 10)})
    stored = storage.responses.to_dict(dim=0)

    # Mean absolute response of the central 2 x 2: |-2| = 2, scaled per sample and step
    expected = np.array([[2.0, 2.0, 1.0], [6.0, 6.0, 3.0]])
    np.testing.assert_allclose(stored["V1_L23_response_avg"].numpy(), expected)
    np.testing.assert_allclose(stored["V1_L23_response_std"].numpy(), 0.0, atol=1e-6)
    assert stored["V1_L23_response_avg"].dtype == torch.float32
    assert stored["classifier"].shape == (2, 3, 10)  # passes through


def test_center_differs_from_the_layer_mean():
    units = _units()
    layer, center = _storage("layer"), _storage("center")
    layer.store_responses({"V1_L4": units})
    center.store_responses({"V1_L4": units})
    layer_avg = layer.responses.to_dict(dim=0)["V1_L4_response_avg"]
    center_avg = center.responses.to_dict(dim=0)["V1_L4_response_avg"]
    # Layer mean: 4 of 64 positions at 2, 60 at 10
    np.testing.assert_allclose(
        layer_avg[0, 0].item(), (4 * 2 + 60 * 10) / 64, rtol=1e-6
    )
    np.testing.assert_allclose(center_avg[0, 0].item(), 2.0)


def test_tensor_without_grid_is_averaged_whole():
    storage = _storage("center")
    storage.store_responses({"pooled": torch.full((1, 2, 5), -4.0)})
    np.testing.assert_allclose(
        storage.responses.to_dict(dim=0)["pooled_response_avg"].numpy(), [[4.0, 4.0]]
    )


def test_unknown_resolution_is_rejected():
    with pytest.raises(ValueError, match="response_resolution"):
        _storage("middle")
