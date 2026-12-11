import unittest
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from temporal_mixers import MultiscaleConv, ssm_endpoint


class EndpointTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("transformers"), "Mamba-2 experiment dependency")
    def test_mamba2_matches_reference_blocks_and_ignores_future_input(self):
        from sequence_models import ForceRegressor

        model = ForceRegressor("mamba2", 16).eval()
        x = torch.randn(2, 21, 16, requires_grad=True)
        tokens = model.input_projection(x)
        local = model.encoder(tokens)
        native = tokens
        for block in model.encoder.blocks:
            native = block(native)
        torch.testing.assert_close(local, native, rtol=2e-5, atol=2e-6)
        direction = torch.randn_like(native)
        params = [x, *model.encoder.parameters()]
        a = torch.autograd.grad(local, params, direction, retain_graph=True)
        b = torch.autograd.grad(native, params, direction)
        for actual, expected in zip(a, b, strict=True):
            torch.testing.assert_close(actual, expected, rtol=5e-4, atol=8e-5)
        changed = x.clone()
        changed[:, 12:] += 5.
        with torch.no_grad():
            original = model.encoder(model.input_projection(x))
            perturbed = model.encoder(model.input_projection(changed))
        torch.testing.assert_close(original[:, :12], perturbed[:, :12])
        self.assertGreater((original[:, -1] - perturbed[:, -1]).abs().max().item(), 0.)

    def test_ssm_endpoint_matches_sequential_updates(self):
        rng = torch.Generator().manual_seed(43)

        def tensor(*shape):
            return torch.randn(shape, generator=rng, dtype=torch.float64)

        for length in (1, 3, 21):
            values, writes = tensor(2, length, 4, 5), tensor(2, length, 4, 4)
            dt, read, rate = tensor(2, length, 4).sigmoid(), tensor(2, 4, 4), tensor(4).exp()
            for rotating in (False, True):
                mix = tensor(2, length, 4).sigmoid() if rotating else None
                angles = tensor(2, length, 4, 2) if rotating else None
                state = torch.zeros(2, 4, 4, 5, dtype=torch.float64)
                previous = torch.zeros_like(state)
                for t in range(length):
                    step = dt[:, t, :, None, None]
                    source = writes[:, t, :, :, None] * values[:, t, :, None]
                    current_weight = 1.
                    if rotating:
                        current_weight = mix[:, t, :, None, None]
                        state = state + (1 - current_weight) * step * previous
                        a, b = state[:, :, 0::2], state[:, :, 1::2]
                        phase = angles[:, t, :, :, None]
                        state = torch.stack((phase.cos() * a - phase.sin() * b,
                                             phase.sin() * a + phase.cos() * b), dim=3).flatten(2, 3)
                    state = (-step * rate[:, None, None]).exp() * state + current_weight * step * source
                    previous = source
                expected = (read[..., None] * state).sum(2)
                torch.testing.assert_close(ssm_endpoint(values, writes, read, dt, rate, mix, angles), expected)

    def test_multiscale_filters_match_causal_convolution(self):
        model = MultiscaleConv(64)
        x = torch.randn(2, 21, 64)
        features = model.bottleneck(x).transpose(1, 2)
        endpoints = []
        for length, layer in zip(model.lengths, model.filters, strict=True):
            kernel = layer.weight.reshape(16, length, 8).transpose(1, 2)
            endpoints.append(F.conv1d(features, kernel, layer.bias)[:, :, -1])
        expected = x[:, -1] + model.out(F.gelu(torch.cat(endpoints, 1)))
        torch.testing.assert_close(model(x), expected)
