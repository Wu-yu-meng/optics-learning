import math

import numpy as np
import pytest
import torch

from legacy.custom_losses import DistillationLoss
from legacy.custom_student import SMFStudent, disperse, kerr, to_channels, to_complex


torch.set_num_threads(2)


@pytest.fixture
def settings():
    return dict(architecture="fno", n_modes=16, hidden_channels=4, n_layers=1, rank=0.25,
                power_scale_w=4.0, parameter_scales=[0.013, 5.0, 21.7, 5.0])


def test_single_bin_dispersion_phase_and_energy():
    #已知单频DFT基，直接验证正负beta2的解析相位及单位换算。
    n, dt, index = 128, 5.0, -11
    time_index = torch.arange(n, dtype=torch.float64)
    signal = torch.exp(2j * math.pi * index * time_index / n)
    field = torch.stack((signal, signal * (0.3 + 0.2j)))[None]
    for beta in (-21.7, 20.0):
        p = torch.tensor([[0.013, 0.37, beta, dt]], dtype=torch.float64)
        phase = 0.5 * beta * 1000 * 0.37 * (2 * math.pi * index / (n * dt))**2
        actual = disperse(field, p)
        expected = field * np.exp(1j * phase)
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(actual.abs().square().sum(), field.abs().square().sum())


def test_vector_kerr_matches_analytic_uv():
    rng = np.random.default_rng(123)
    field = rng.normal(size=(1, 2, 64)) + 1j * rng.normal(size=(1, 2, 64))
    u, v = (field[:, 0] + 1j * field[:, 1]) / np.sqrt(2), (field[:, 0] - 1j * field[:, 1]) / np.sqrt(2)
    pu, pv = abs(u)**2, abs(v)**2
    u = u * np.exp(1j * (2 / 3) * 0.013 * 5 * (pu + 2 * pv))
    v = v * np.exp(1j * (2 / 3) * 0.013 * 5 * (pv + 2 * pu))
    expected = np.stack((u + v, -1j * (u - v)), axis=1) / np.sqrt(2)
    actual = kerr(torch.from_numpy(field), torch.tensor([[0.013, 5, -21.7, 5]], dtype=torch.float64))
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.sum(abs(actual.numpy())**2), np.sum(abs(field)**2))


def test_known_limits_independent_of_learned_weights(settings):
    model = SMFStudent(settings)
    torch.nn.init.normal_(model.operator.projection.fcs[-1].weight, std=0.1)
    torch.nn.init.normal_(model.operator.projection.fcs[-1].bias, std=0.1)
    x = torch.randn(2, 4, 64) * 0.1
    for parameter_row in ([0, 5, -21.7, 5], [0.013, 0, -21.7, 5], [0.013, 5, 0, 5]):
        p = torch.tensor([parameter_row] * 2, dtype=torch.float32)
        if parameter_row[0] == 0:
            expected = to_channels(disperse(to_complex(x), p))
        elif parameter_row[1] == 0:
            expected = x
        else:
            expected = to_channels(kerr(to_complex(x), p))
        torch.testing.assert_close(model.step(x, p), expected, atol=1e-6, rtol=2e-5)
    p = torch.tensor([[0.013, 5, -21.7, 5]] * 2)
    torch.testing.assert_close(model.step(torch.zeros_like(x), p), torch.zeros_like(x))


def test_rollout_uses_own_predictions_and_backpropagates(settings):
    torch.manual_seed(3)
    model = SMFStudent(settings, rollout_steps=2)
    x = torch.randn(2, 4, 64) * 0.1
    p = torch.tensor([[0.013, 5, -21.7, 5]] * 2)
    first = model.step(x, p)
    expected = torch.stack((first, model.step(first, p)), dim=1)
    prediction = model(x, p, y=torch.randn_like(expected))
    torch.testing.assert_close(prediction, expected)
    target = expected.detach() * 0.9
    loss = DistillationLoss(0.1, 0.1)(prediction, target, x)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters())


def test_periodic_translation_equivariance(settings):
    model = SMFStudent(settings).eval()
    torch.nn.init.normal_(model.operator.projection.fcs[-1].weight, std=0.1)
    torch.nn.init.normal_(model.operator.projection.fcs[-1].bias, std=0.1)
    x = torch.randn(1, 4, 64) * 0.1
    p = torch.tensor([[0.013, 5, -21.7, 5]])
    torch.testing.assert_close(model.step(x.roll(13, -1), p), model.step(x, p).roll(13, -1), atol=1e-6, rtol=1e-5)


def test_checkpoint_roundtrip(settings, tmp_path):
    model = SMFStudent(settings)
    torch.nn.init.normal_(model.operator.projection.fcs[-1].weight, std=0.1)
    x = torch.randn(1, 4, 64) * 0.1
    p = torch.tensor([[0.013, 5, -21.7, 5]])
    model.save_checkpoint(tmp_path, "student")
    restored = SMFStudent(settings)
    state = torch.load(tmp_path / "student_state_dict.pt", weights_only=True)
    assert all(torch.is_tensor(value) for value in state.values())
    restored.load_state_dict(state)
    torch.testing.assert_close(model.step(x, p), restored.step(x, p))
