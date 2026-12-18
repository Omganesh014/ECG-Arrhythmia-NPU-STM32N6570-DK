"""NPU-friendly tiny CNN with 3-beat context, R-R interval branch, BN-folding, and int8 QAT."""

from __future__ import annotations

import torch
import torch.nn as nn


class FakeQuantPerTensor(nn.Module):
    """Differentiable per-tensor symmetric/affine int8 STE fake-quantizer for QAT."""

    def __init__(self, momentum: float = 0.05, qmin: int = -128, qmax: int = 127) -> None:
        super().__init__()
        self.momentum = momentum
        self.qmin = qmin
        self.qmax = qmax
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return self._quantize_dequantize(x, self.min_val, self.max_val)

        with torch.no_grad():
            cur_min = x.detach().amin()
            cur_max = x.detach().amax()
            if int(self.initialized.item()) == 0:
                self.min_val.copy_(cur_min)
                self.max_val.copy_(cur_max)
                self.initialized.fill_(1)
            else:
                self.min_val.lerp_(cur_min, self.momentum)
                self.max_val.lerp_(cur_max, self.momentum)

        return self._quantize_dequantize(x, self.min_val, self.max_val)

    def _quantize_dequantize(
        self, x: torch.Tensor, min_v: torch.Tensor, max_v: torch.Tensor
    ) -> torch.Tensor:
        min_adj = torch.minimum(min_v, torch.zeros_like(min_v))
        max_adj = torch.maximum(max_v, torch.zeros_like(max_v))
        scale = torch.clamp((max_adj - min_adj) / float(self.qmax - self.qmin), min=1e-6)
        zp = torch.round(-min_adj / scale) + float(self.qmin)
        zp = torch.clamp(zp, float(self.qmin), float(self.qmax))
        # Straight-through estimator (STE)
        x_q = torch.clamp(torch.round(x / scale + zp), float(self.qmin), float(self.qmax))
        x_dq = (x_q - zp) * scale
        return x + (x_dq - x).detach()


def fake_quant_weight_per_tensor(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor int8 STE fake-quantize matching ONNX Runtime QInt8 weights."""
    max_abs = torch.clamp(w.detach().abs().amax(), min=1e-6)
    scale = max_abs / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    w_dq = w_q * scale
    return w + (w_dq - w).detach()


class QATConv2d(nn.Conv2d):
    """Conv2d wrapper that applies per-tensor int8 STE weight fake-quantization."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight_per_tensor(self.weight) if self.training else self.weight
        return nn.functional.conv2d(
            x, w, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


def _fuse_conv_bn_weights(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytically fold BatchNorm2d parameters into Conv2d weight and bias."""
    assert bn.running_mean is not None and bn.running_var is not None
    w = conv.weight.detach().clone()
    b_conv = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=w.dtype, device=w.device)
    gamma = bn.weight.detach().clone()
    beta = bn.bias.detach().clone()
    mean = bn.running_mean.detach().clone()
    var = bn.running_var.detach().clone()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = (b_conv - mean) * scale + beta
    return w_fused, b_fused


class ECGTinyCNN(nn.Module):
    """Dual-branch 1D CNN (height-1 Conv2d) with 3-beat context + 4 R-R features.

    Inputs:
      ecg_ctx:  (N, 3, 1, 256) float32 ([prev_beat, cur_beat, next_beat])
      rr_feats: (N, 4, 1, 1)   float32 ([pre_rr_z, post_rr_z, local_mean_rr_z, pre_rr_ratio_z])
    Output:
      logits:   (N, 3)         float32 ([N, S, V])
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        rr_features: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.rr_features = rr_features

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=(1, 7), padding=(0, 3), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),

            nn.Conv2d(16, 32, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),

            nn.Conv2d(32, 48, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),

            nn.Conv2d(48, 64, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(1, 32), stride=(1, 32)),
        )
        self.rr_branch = nn.Sequential(
            nn.Conv2d(rr_features, 16, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.drop1 = nn.Dropout(p=dropout)
        self.head_conv = nn.Conv2d(64 + 16, 32, kernel_size=(1, 1), bias=True)
        self.head_relu = nn.ReLU()
        self.drop2 = nn.Dropout(p=dropout * 0.5)
        self.head_out = nn.Conv2d(32, num_classes, kernel_size=(1, 1), bias=True)
        self.flat = nn.Flatten()

    def forward(self, ecg_ctx: torch.Tensor, rr_feats: torch.Tensor) -> torch.Tensor:
        wf = self.features(ecg_ctx)
        rr = self.rr_branch(rr_feats)
        fused = torch.cat([wf, rr], dim=1)
        x = self.drop1(fused)
        x = self.head_relu(self.head_conv(x))
        x = self.drop2(x)
        x = self.head_out(x)
        return self.flat(x)


class ECGTinyCNNDeploy(nn.Module):
    """BN-folded, QAT-capable deployment equivalent of ECGTinyCNN (0 BN ops, Neural-ART pure HW)."""

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        rr_features: int = 4,
        enable_qat: bool = False,
    ) -> None:
        super().__init__()
        Conv = QATConv2d if enable_qat else nn.Conv2d
        self.enable_qat = enable_qat

        self.conv1 = Conv(in_channels, 16, kernel_size=(1, 7), padding=(0, 3), bias=True)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.conv2 = Conv(16, 32, kernel_size=(1, 5), padding=(0, 2), bias=True)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.conv3 = Conv(32, 48, kernel_size=(1, 5), padding=(0, 2), bias=True)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.conv4 = Conv(48, 64, kernel_size=(1, 3), padding=(0, 1), bias=True)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.AvgPool2d(kernel_size=(1, 32), stride=(1, 32))

        self.rr_conv = Conv(rr_features, 16, kernel_size=(1, 1), bias=True)
        self.rr_relu = nn.ReLU()

        self.head_conv = Conv(64 + 16, 32, kernel_size=(1, 1), bias=True)
        self.head_relu = nn.ReLU()
        self.head_out = Conv(32, num_classes, kernel_size=(1, 1), bias=True)
        self.flat = nn.Flatten()

        if enable_qat:
            self.fq_in_ecg = FakeQuantPerTensor()
            self.fq_in_rr = FakeQuantPerTensor()
            self.fq_a1 = FakeQuantPerTensor()
            self.fq_a2 = FakeQuantPerTensor()
            self.fq_a3 = FakeQuantPerTensor()
            self.fq_a4 = FakeQuantPerTensor()
            self.fq_rr = FakeQuantPerTensor()
            self.fq_h1 = FakeQuantPerTensor()
            self.fq_out = FakeQuantPerTensor()

    def _fq(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if self.enable_qat and self.training:
            return getattr(self, name)(x)
        return x

    def forward(self, ecg_ctx: torch.Tensor, rr_feats: torch.Tensor) -> torch.Tensor:
        x = self._fq(ecg_ctx, "fq_in_ecg")
        x = self.pool1(self._fq(self.relu1(self.conv1(x)), "fq_a1"))
        x = self.pool2(self._fq(self.relu2(self.conv2(x)), "fq_a2"))
        x = self.pool3(self._fq(self.relu3(self.conv3(x)), "fq_a3"))
        wf = self.pool4(self._fq(self.relu4(self.conv4(x)), "fq_a4"))

        r = self._fq(rr_feats, "fq_in_rr")
        r = self._fq(self.rr_relu(self.rr_conv(r)), "fq_rr")

        fused = torch.cat([wf, r], dim=1)
        h = self._fq(self.head_relu(self.head_conv(fused)), "fq_h1")
        out = self._fq(self.head_out(h), "fq_out")
        return self.flat(out)

    @classmethod
    def from_trained(cls, src: ECGTinyCNN, enable_qat: bool = False) -> "ECGTinyCNNDeploy":
        """Fold all Conv2d+BatchNorm2d pairs from a trained ECGTinyCNN into Deploy/QAT module."""
        src_eval = src.eval()
        dst = cls(
            num_classes=src.num_classes,
            in_channels=src.in_channels,
            rr_features=src.rr_features,
            enable_qat=enable_qat,
        )
        pairs = [
            (src_eval.features[0], src_eval.features[1], dst.conv1),
            (src_eval.features[4], src_eval.features[5], dst.conv2),
            (src_eval.features[8], src_eval.features[9], dst.conv3),
            (src_eval.features[12], src_eval.features[13], dst.conv4),
            (src_eval.rr_branch[0], src_eval.rr_branch[1], dst.rr_conv),
        ]
        with torch.no_grad():
            for conv, bn, target in pairs:
                wf, bf = _fuse_conv_bn_weights(conv, bn)
                target.weight.copy_(wf)
                assert target.bias is not None
                target.bias.copy_(bf)
            dst.head_conv.weight.copy_(src_eval.head_conv.weight)
            dst.head_conv.bias.copy_(src_eval.head_conv.bias)
            dst.head_out.weight.copy_(src_eval.head_out.weight)
            dst.head_out.bias.copy_(src_eval.head_out.bias)
        return dst
