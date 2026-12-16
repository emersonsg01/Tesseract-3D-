"""Blocos do cabeçote DPT, tirados do DPT original da Intel ISL (https://github.com/isl-org/DPT, MIT,
commit cd3fe90bb4c48577535cc4d51b602acca688a2ee, dpt/blocks.py).

O UniCeption usa uma versão adaptada pelo CroCo (CC BY-NC-SA 4.0, só não comercial). Para o MapAnything
continuar Apache 2.0, o Tesseract 3D Studio usa estes blocos do DPT original com a mesma interface e os mesmos
nomes de camada (os pesos encaixam). Só o caso que o MapAnything usa é aceito: largura de saída 1 e ativação
relu; os outros falham em vez de calcular diferente.

MIT License — Copyright (c) 2021 Intel ISL (Intel Intelligent Systems Lab). A licença completa está em
LICENSE-DPT nesta pasta.
"""
import torch.nn as nn


def pair(t):
    return t if isinstance(t, tuple) else (t, t)


def make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    outs = [out_shape * (2 ** i if expand else 1) for i in range(4)]
    for i, (cin, cout) in enumerate(zip(in_shape, outs), start=1):
        setattr(scratch, f"layer{i}_rn", nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, bias=False,
                                                   groups=groups))
    # a mesma lista que o cabeçote do UniCeption percorre (as convoluções são as mesmas, compartilhadas)
    scratch.layer_rn = nn.ModuleList([scratch.layer1_rn, scratch.layer2_rn, scratch.layer3_rn, scratch.layer4_rn])
    return scratch


def make_nonlinearity(nonlinearity, dim=None, on_channels=False):
    if nonlinearity != "relu":
        raise ValueError(f"Ativação não incluída no Tesseract 3D Studio: {nonlinearity}")
    return nn.ReLU()


class ResidualConvUnit_custom(nn.Module):
    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=not bn, groups=1)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=not bn, groups=1)
        if bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x):
        out = self.conv1(self.activation(x))
        if self.bn:
            out = self.bn1(out)
        out = self.conv2(self.activation(out))
        if self.bn:
            out = self.bn2(out)
        return out + x


class FeatureFusionBlock_custom(nn.Module):
    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=True):
        super().__init__()
        self.align_corners = align_corners
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit_custom(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit_custom(features, activation, bn)

    def forward(self, *xs):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        output = nn.functional.interpolate(output, scale_factor=2, mode="bilinear", align_corners=self.align_corners)
        return self.out_conv(output)


def make_fusion_block(features, use_bn, width_ratio=1, nonlinearity="relu"):
    if width_ratio != 1:
        raise ValueError("Largura de saída diferente de 1 não incluída no Tesseract 3D Studio.")
    return FeatureFusionBlock_custom(features, make_nonlinearity(nonlinearity), deconv=False, bn=use_bn,
                                     expand=False, align_corners=True)
