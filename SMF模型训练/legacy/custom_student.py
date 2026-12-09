import math

import torch
from neuralop.models import FNO, TFNO
from torch import nn


def to_complex(field):
    return torch.stack((torch.complex(field[:, 0], field[:, 1]), torch.complex(field[:, 2], field[:, 3])), dim=1)


def to_channels(field):
    return torch.stack((field[:, 0].real, field[:, 0].imag, field[:, 1].real, field[:, 1].imag), dim=1)


def disperse(field, parameters):
    #标准DFT坐标：H=exp(+i*beta2*L*Omega^2/2)，ps^2/km转为fs^2/m。
    bins = torch.fft.fftfreq(field.shape[-1], device=field.device, dtype=field.real.dtype)
    omega = 2 * math.pi * bins[None] / parameters[:, 3:4]
    phase = 0.5 * parameters[:, 2:3] * 1000 * parameters[:, 1:2] * omega.square()
    transfer = torch.polar(torch.ones_like(phase), phase)
    return torch.fft.ifft(torch.fft.fft(field, dim=-1) * transfer[:, None], dim=-1)


def kerr(field, parameters):
    #与现有SMF相同的圆偏振基SPM/XPM，功率单位W，gamma单位W^-1*m^-1。
    u = (field[:, 0] + 1j * field[:, 1]) / math.sqrt(2)
    v = (field[:, 0] - 1j * field[:, 1]) / math.sqrt(2)
    power_u, power_v = u.abs().square(), v.abs().square()
    coefficient = (2.0 / 3.0 * parameters[:, 0] * parameters[:, 1])[:, None]
    phase_u, phase_v = coefficient * (power_u + 2 * power_v), coefficient * (power_v + 2 * power_u)
    u, v = u * torch.polar(torch.ones_like(phase_u), phase_u), v * torch.polar(torch.ones_like(phase_v), phase_v)
    return torch.stack((u + v, -1j * (u - v)), dim=1) / math.sqrt(2)


def physical_baseline(x, parameters):
    #一段对称SSFM作为物理基线；教师仍使用配置中的细分步长。
    half = parameters * parameters.new_tensor([1, 0.5, 1, 1])
    field = disperse(to_complex(x), half)
    return to_channels(disperse(kerr(field, parameters), half))


class SMFStudent(nn.Module):
    def __init__(self, settings, rollout_steps=1):
        super().__init__()
        self.settings = dict(settings)
        self.rollout_steps = rollout_steps
        self.amplitude_scale = math.sqrt(settings["power_scale_w"])
        self.register_buffer("parameter_scales", torch.tensor(settings["parameter_scales"], dtype=torch.float32))
        #直接使用官方FNO/TFNO，关闭位置编码，保持周期时间平移结构。
        model_class = {"fno": FNO, "tfno": TFNO}[settings["architecture"]]
        arguments = dict(n_modes=(settings["n_modes"],), in_channels=8, out_channels=4,
                         hidden_channels=settings["hidden_channels"], n_layers=settings["n_layers"],
                         lifting_channel_ratio=1, projection_channel_ratio=1,
                         positional_embedding=None, domain_padding=None, fno_block_precision="full")
        if settings["architecture"] == "tfno":
            arguments.update(factorization="Tucker", rank=settings["rank"])
        self.operator = model_class(**arguments)
        #初始学生等于物理基线，避免未训练的偏置在整个时间窗口产生背景能量。
        nn.init.zeros_(self.operator.projection.fcs[-1].weight)
        nn.init.zeros_(self.operator.projection.fcs[-1].bias)

    def step(self, x, parameters):
        #完整N点色散和Kerr保留解析表达，FNO学习粗分段与细分段教师之间的残差。
        baseline = physical_baseline(x, parameters)
        conditions = (parameters / self.parameter_scales)[..., None].expand(-1, -1, x.shape[-1])
        features = torch.cat((x / self.amplitude_scale, conditions), dim=1)
        #学习无量纲的复修正系数，乘在物理基线上，避免偏置凭空产生整窗背景。
        correction = to_complex(self.operator(features))
        peak_power = x.square().sum(dim=1).amax(dim=-1)
        nonlinear_scale = parameters[:, 0] * parameters[:, 1] * peak_power
        dispersion_scale = parameters[:, 2] * parameters[:, 1] / (self.parameter_scales[2] * self.parameter_scales[1])
        #gamma、L、beta2任一为0时退化到对应解析传播；零输入也严格为0。
        #一般情况下的能量守恒由损失约束，不对输出做强制归一化。
        factor = 1 + correction * (nonlinear_scale * dispersion_scale)[:, None, None]
        return to_channels(to_complex(baseline) * factor)

    def forward(self, x, parameters, y=None):
        #Trainer会传入y，但前向不读取标签；每一步只接收学生自己的输出。
        outputs = []
        for _ in range(self.rollout_steps):
            x = self.step(x, parameters)
            outputs.append(x)
        return torch.stack(outputs, dim=1)

    def save_checkpoint(self, save_folder, save_name):
        from pathlib import Path
        directory = Path(save_folder)
        directory.mkdir(parents=True, exist_ok=True)
        state = self.state_dict()
        #官方FNO会在state_dict写入含Python函数的构造元数据；本项目已另存JSON配置。
        #这里只保存张量，支持weights_only加载，也避免嵌套BaseModel的元数据键冲突。
        state.pop("_metadata", None)
        torch.save(state, directory / f"{save_name}_state_dict.pt")
