import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from neuralop import Trainer, LpLoss
from neuralop.data.datasets.smf import SMFDataset, SMFDataProcessor


def test_smf_adjacent_pairs_keep_split(tmp_path):
    values = np.arange(4 * 4 * 4 * 16, dtype=np.float32).reshape(4, 4, 4, 16)
    np.save(tmp_path / "trajectories.npy", values)
    np.save(tmp_path / "parameters.npy", np.ones((4, 4), dtype=np.float32))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(shape=list(values.shape), splits=dict(train=[0, 2], validation=[1], test=[3]))))
    dataset = SMFDataset(tmp_path, "train", steps=1)
    assert len(dataset) == 6
    np.testing.assert_array_equal(dataset[1]["x"].numpy(), values[0, 1])
    np.testing.assert_array_equal(dataset[1]["y"].numpy(), values[0, 2:3])
    assert {index for index, _ in dataset.windows} == {0, 2}


class ScaleModel(torch.nn.Module):
    def __init__(self, value=2.0):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(value))

    def forward(self, x, **kwargs):
        return x[:, :4] * self.gain


def test_upstream_autoregression_uses_own_output_and_gradient():
    model = ScaleModel()
    processor = SMFDataProcessor(4, [1, 1, 1, 1]).to("cpu")
    trainer = Trainer(model=model, n_epochs=1, data_processor=processor, autoregressive_steps=2)
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer.regularizer = None
    trainer.n_samples = 0
    x = torch.ones(1, 4, 16)
    sample = dict(x=x, y=torch.ones(1, 2, 4, 16) * 3, parameters=torch.ones(1, 4))
    loss = trainer.train_one_batch(0, sample, LpLoss(d=2))
    #两步输出应为2x和4x，而不是反复使用标签3x。
    torch.testing.assert_close(processor.field, x * 4)
    loss.backward()
    assert model.gain.grad is not None and torch.isfinite(model.gain.grad)
    assert abs(model.gain.grad.item()) > 0
    assert trainer.n_samples == 1


def test_nonfinite_loss_does_not_update_optimizer():
    model = ScaleModel()
    trainer = Trainer(model=model, n_epochs=1, check_finite=True, gradient_clip_norm=1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    loader = DataLoader([dict(x=torch.ones(4, 16), y=torch.ones(4, 16))])
    before = model.gain.detach().clone()
    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        trainer.train(loader, {}, optimizer, scheduler, training_loss=lambda output, **kwargs: output.sum() * float("nan"))
    torch.testing.assert_close(model.gain, before)


def test_gradient_clipping_limits_parameter_update():
    model = ScaleModel(value=1.0)
    trainer = Trainer(model=model, n_epochs=1, check_finite=True, gradient_clip_norm=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    loader = DataLoader([dict(x=torch.ones(4, 16), y=torch.ones(4, 16))])
    trainer.train(loader, {}, optimizer, scheduler,
                  training_loss=lambda output, **kwargs: (output.mean() - 100).square(), eval_losses={})
    torch.testing.assert_close(model.gain, torch.tensor(1.1))
