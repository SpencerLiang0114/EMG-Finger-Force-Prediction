import unittest

import numpy as np
import torch

from spatiotemporal_force import GridForceRegressor, SpatialBlock, SpatialSelectiveRegressor, TemporalBlock
from wearable_decoder import DENSE_ELECTRODES, ELECTRODES, pool_histories


class GridBlockTests(unittest.TestCase):
    def test_dense_patches_cover_every_electrode_in_physical_two_by_two_groups(self):
        block = SpatialBlock(False, len(DENSE_ELECTRODES))
        order = block.order.tolist()
        self.assertEqual(sorted(order), list(range(256)))
        for start in range(0, len(order), 4):
            names = [DENSE_ELECTRODES[i].split("-") for i in order[start:start + 4]]
            grids, rows, columns = zip(*names, strict=True)
            self.assertEqual(len(set(grids)), 1)
            r, c = min(map(int, rows)), min(map(int, columns))
            self.assertEqual(list(zip(map(int, rows), map(int, columns))),
                             [(r + 1, c + 1), (r + 1, c), (r, c + 1), (r, c)])
        torch.testing.assert_close(block.order[block.restore], torch.arange(256))

    def test_closed_form_matches_causal_recurrence(self):
        layer = TemporalBlock(16, 21).double()
        with torch.no_grad():
            layer.logits.normal_()
            layer.gain.normal_()
        x = torch.randn(3, 21, 16, dtype=torch.float64)
        a = layer.logits.sigmoid()
        state = torch.zeros(3, 16, 3, dtype=x.dtype)
        for frame in x.unbind(dim=1):
            state = a * state + (1 - a) * frame[..., None]
        torch.testing.assert_close(layer(x), layer.gain * state)

    def test_spatial_grouping_and_frame_locality(self):
        x = torch.randn(2, 21, 16)
        for mixed in (False, True):
            block = SpatialBlock(mixed)
            for ids in block.order.reshape(4, 4):
                names = [ELECTRODES[i].split("-") for i in ids]
                self.assertEqual(len({g for g, _, _ in names}), 4 if mixed else 1)
                self.assertEqual(len({(r, c) for _, r, c in names}), 4)
            changed = x.clone()
            changed[0, 4, block.order[0]] += 3.
            delta = block(changed) - block(x)
            allowed = torch.zeros_like(delta, dtype=torch.bool)
            allowed[0, 4, block.order[:4]] = True
            self.assertEqual(delta[~allowed].count_nonzero().item(), 0)
            self.assertGreater(delta.abs().sum().item(), 0.)

    def test_baseline_matches_wearable_bands(self):
        model = GridForceRegressor("pooled", 16)
        x = torch.randn(2, 21, 16)
        pooled = (x.transpose(1, 2) @ model.bands.T).transpose(1, 2).flatten(1)
        np.testing.assert_allclose(pooled.numpy(), pool_histories(x.numpy()), atol=1e-6)

    def test_selective_models_share_the_exact_temporal_control(self):
        torch.manual_seed(17)
        flat = SpatialSelectiveRegressor("selective_ssd", 16)
        torch.manual_seed(17)
        spatial = SpatialSelectiveRegressor("spatial_selective_ssd", 16)
        with torch.no_grad():
            spatial.spatial.patterns[-1].weight.zero_()
            spatial.spatial.patterns[-1].bias.zero_()
        x = torch.randn(4, 21, 16)
        torch.testing.assert_close(flat(x), spatial(x), rtol=0, atol=0)
