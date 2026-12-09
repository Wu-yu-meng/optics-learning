import torch
from torch import nn


def spectrum_power(values):
    field = torch.stack((torch.complex(values[..., 0, :], values[..., 1, :]),
                         torch.complex(values[..., 2, :], values[..., 3, :])), dim=-2)
    return torch.fft.fft(field, dim=-1).abs().square().sum(dim=-2)


def relative_field_error(prediction, target):
    return ((prediction - target).square().sum(dim=(-1, -2)) /
            target.square().sum(dim=(-1, -2)).clamp_min(1e-12)).sqrt()


def energy_error(prediction, initial):
    initial_energy = initial.square().sum(dim=(-1, -2))[:, None]
    return (prediction.square().sum(dim=(-1, -2)) - initial_energy) / initial_energy.clamp_min(1e-12)


class DistillationLoss(nn.Module):
    #NeuralOperator Trainer要求对batch求和，内部对各步求平均。
    reduction = "sum"

    def __init__(self, energy_weight, spectrum_weight):
        super().__init__()
        self.energy_weight, self.spectrum_weight = energy_weight, spectrum_weight

    def forward(self, prediction, y, x, **kwargs):
        field_loss = (prediction - y).square().sum(dim=(-1, -2)) / y.square().sum(dim=(-1, -2)).clamp_min(1e-12)
        loss = field_loss + self.energy_weight * energy_error(prediction, x).square()
        if self.spectrum_weight:
            actual_spectrum, target_spectrum = spectrum_power(prediction), spectrum_power(y)
            spectrum_loss = (actual_spectrum - target_spectrum).square().sum(dim=-1) / target_spectrum.square().sum(dim=-1).clamp_min(1e-12)
            loss = loss + self.spectrum_weight * spectrum_loss
        return loss.mean(dim=1).sum()


class FieldMetric(nn.Module):
    def forward(self, prediction, y, **kwargs):
        return relative_field_error(prediction, y).mean(dim=1).sum()
