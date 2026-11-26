"""
# Code Adapted from:
# https://github.com/sthalles/deeplab_v3
#
# MIT License
#
# Copyright (c) 2018 Thalles Santos Silva
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
"""

import torch
from torch import nn
from torch.nn import functional as F
from network import Resnet
from network.mynn import initialize_weights, Norm2d, Upsample
from network.cov_settings import CovMatrix_ISW
from network.instance_whitening import instance_whitening_loss


class _AtrousSpatialPyramidPoolingModule(nn.Module):
    """
    operations performed:
      1x1 x depth
      3x3 x depth dilation 6
      3x3 x depth dilation 12
      3x3 x depth dilation 18
      image pooling
      concatenate all together
      Final 1x1 conv
    """

    def __init__(self, in_dim, reduction_dim=256, output_stride=16, rates=(6, 12, 18)):
        super(_AtrousSpatialPyramidPoolingModule, self).__init__()

        # Check if we are using distributed BN and use the nn from encoding.nn
        # library rather than using standard pytorch.nn
        if output_stride == 8:
            rates = [2 * r for r in rates]
        elif output_stride == 4:
            rates = [4 * r for r in rates]
        elif output_stride == 16:
            pass
        elif output_stride == 32:
            rates = [r // 2 for r in rates]
        else:
            raise ValueError(f"Unsupported output stride: {output_stride}")

        self.features = []
        # 1x1
        self.features.append(
            nn.Sequential(
                nn.Conv2d(in_dim, reduction_dim, kernel_size=1, bias=False),
                Norm2d(reduction_dim),
                nn.ReLU(inplace=True),
            )
        )
        # other rates
        for r in rates:
            self.features.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_dim,
                        reduction_dim,
                        kernel_size=3,
                        dilation=r,
                        padding=r,
                        bias=False,
                    ),
                    Norm2d(reduction_dim),
                    nn.ReLU(inplace=True),
                )
            )
        self.features = torch.nn.ModuleList(self.features)

        # img level features
        self.img_pooling = nn.AdaptiveAvgPool2d(1)
        self.img_conv = nn.Sequential(
            nn.Conv2d(in_dim, 256, kernel_size=1, bias=False),
            Norm2d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x_size = x.size()

        img_features = self.img_pooling(x)
        img_features = self.img_conv(img_features)
        img_features = Upsample(img_features, x_size[2:])
        out = img_features

        for f in self.features:
            y = f(x)
            out = torch.cat((out, y), 1)
        return out


class DeepLabV3Plus(nn.Module):
    """Original ResNet-50/OS8 architecture with the original checkpoint keys."""

    def __init__(
        self,
        num_classes=13,
        wt_layer=(0, 0, 2, 2, 2, 0, 0),
        clusters=3,
        imagenet=False,
        device="cpu",
    ):
        super().__init__()
        if len(wt_layer) != 7 or any(x not in (0, 2) for x in wt_layer):
            raise ValueError("This release supports BatchNorm (0) and ISW (2) only")
        self.wt_layer = list(wt_layer)
        resnet = Resnet.resnet50(pretrained=imagenet, wt_layer=self.wt_layer)
        self.layer0 = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        # Configure the dilation and stride for output stride 8.
        for layer, dilation in [(self.layer3, 2), (self.layer4, 4)]:
            for name, module in layer.named_modules():
                if "conv2" in name:
                    module.dilation, module.padding, module.stride = (
                        (dilation, dilation),
                        (dilation, dilation),
                        (1, 1),
                    )
                elif "downsample.0" in name:
                    module.stride = (1, 1)
        self.output_stride = 8
        self.aspp = _AtrousSpatialPyramidPoolingModule(2048, 256, output_stride=8)

        self.bot_fine = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            Norm2d(48),
            nn.ReLU(inplace=True),
        )

        self.bot_aspp = nn.Sequential(
            nn.Conv2d(1280, 256, kernel_size=1, bias=False),
            Norm2d(256),
            nn.ReLU(inplace=True),
        )

        self.final1 = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),
            Norm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            Norm2d(256),
            nn.ReLU(inplace=True),
        )

        self.final2 = nn.Sequential(
            nn.Conv2d(256, num_classes, kernel_size=1, bias=True)
        )

        self.dsn = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, stride=1, padding=1),
            Norm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, num_classes, kernel_size=1, stride=1, padding=0, bias=True),
        )

        self.c1 = nn.Sequential(
            nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0, bias=False)
        )

        initialize_weights(self.dsn)

        initialize_weights(self.aspp)
        initialize_weights(self.bot_aspp)
        initialize_weights(self.bot_fine)
        initialize_weights(self.final1)
        initialize_weights(self.final2)

        self.cov_matrix_layer = []
        for flag, dim in zip(self.wt_layer, [0, 0, 64, 256, 512, 1024, 2048]):
            if flag == 2:
                self.cov_matrix_layer.append(
                    CovMatrix_ISW(dim, clusters=clusters, device=device)
                )

    def forward(self, images):
        maps = []
        x = self.layer0[0](images)
        if self.wt_layer[2] == 2:
            x, white = self.layer0[1](x)
            maps.append(white)
        else:
            x = self.layer0[1](x)
        x = self.layer0[3](self.layer0[2](x))
        x, maps = self.layer1([x, maps])
        low = x
        x, maps = self.layer2([x, maps])
        x, maps = self.layer3([x, maps])
        aux_features = x
        x, maps = self.layer4([x, maps])
        features = self.c1(x)
        decoder = self.bot_aspp(self.aspp(x))
        decoder = Upsample(decoder, low.shape[-2:])
        decoder = torch.cat([self.bot_fine(low), decoder], dim=1)
        logits = Upsample(self.final2(self.final1(decoder)), images.shape[-2:])
        auxiliary = self.dsn(aux_features) if self.training else None
        return {
            "logits": logits,
            "features": features,
            "auxiliary": auxiliary,
            "whitening": maps,
        }

    def whitening_loss(self, maps):
        if not self.cov_matrix_layer:
            return next(self.parameters()).sum() * 0
        if not all(layer.mask_matrix is not None for layer in self.cov_matrix_layer):
            raise RuntimeError(
                "ISW masks are not calibrated; run source covariance collection first"
            )
        values = [
            instance_whitening_loss(feature, *layer.get_mask_matrix())
            for feature, layer in zip(maps, self.cov_matrix_layer)
        ]
        return sum(values) / len(values)

    def matched_head_forward(self, features, size):
        return Upsample(self.final2(self.final1(features[:, :304])), size)

    @torch.no_grad()
    def collect_covariance(self, maps, unbiased=False):
        for feature, layer in zip(maps, self.cov_matrix_layer):
            flat = feature.flatten(2)
            cov = flat @ flat.transpose(1, 2) / max(1, flat.shape[-1] - 1)
            layer.set_variance_of_covariance(
                cov.var(0, unbiased=unbiased) * layer.reversal_i
            )

    def covariance_state(self):
        return [
            {"mask_matrix": layer.mask_matrix, "num_sensitive": layer.num_sensitive}
            for layer in self.cov_matrix_layer
        ]

    def restore_covariance(self, state):
        if len(state) != len(self.cov_matrix_layer):
            raise ValueError("Covariance state/architecture mismatch")
        for layer, saved in zip(self.cov_matrix_layer, state):
            mask = saved["mask_matrix"]
            layer.mask_matrix = None if mask is None else mask.to(layer.i.device)
            layer.num_sensitive = torch.as_tensor(
                saved["num_sensitive"], device=layer.i.device
            )
