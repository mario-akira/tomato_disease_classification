"""
ResNet-8 com treinamento consciente de quantização (Jacob et al., 2018)
e conversão para um motor de inferência que usa somente inteiros.

Topologia (variação da ResNet-8 do MLPerf Tiny):
    entrada uint8 -> conv3x3/16 s2 -> [bloco 16] -> [bloco 32, s2] -> [bloco 64, s2]
    -> média global -> densa(num_classes)
Cada bloco: conv3x3+BN+ReLU -> conv3x3+BN -> (+ atalho; 1x1+BN quando muda a forma) -> ReLU
"""
from __future__ import annotations

import numpy as np
import keras

from jacob2018 import (FakeQuantActivation, QuantAddReLU, QConv2DBatchNorm, QDense,
                       nudge_range, quantize, requantize, int_conv2d, int_dense,
                       int_add, int_global_avg_pool)

BLOCKS = [(16, 1), (32, 2), (64, 2)]       # (filtros, stride) dos blocos


def build_resnet8_qat(input_shape, num_classes, act_quant_delay=0,
                      bn_freeze_delay=10 ** 9, ema_decay=0.99):
    def actq(name):
        return FakeQuantActivation(ema_decay, act_quant_delay, name=name)

    def conv(f, k, s, relu, name):
        return QConv2DBatchNorm(f, k, s, relu=relu, bn_freeze_delay=bn_freeze_delay,
                                name=name)

    inp = keras.Input(input_shape, name="imagem")              # valores 0..255
    x = keras.layers.Rescaling(1.0 / 255, name="escala")(inp)
    x = FakeQuantActivation(fixed_range=(0.0, 1.0), name="input_q")(x)  # S=1/255, Z=0

    x = conv(16, 3, 2, True, "stem")(x)
    x = actq("stem_q")(x)
    for i, (f, s) in enumerate(BLOCKS):
        y = actq(f"b{i}_q1")(conv(f, 3, s, True, f"b{i}_conv1")(x))
        y = actq(f"b{i}_q2")(conv(f, 3, 1, False, f"b{i}_conv2")(y))
        if s != 1 or x.shape[-1] != f:
            x = actq(f"b{i}_qs")(conv(f, 1, s, False, f"b{i}_short")(x))
        x = QuantAddReLU(ema_decay, act_quant_delay, name=f"b{i}_add")([x, y])

    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = actq("gap_q")(x)
    x = actq("fc_q")(QDense(num_classes, name="fc")(x))       # logits quantizados
    return keras.Model(inp, x, name="resnet8_qat")


# =============================================================================
# Exportação -> modelo uint8/int32 e inferência só com inteiros
# =============================================================================
def _act_params(model, name):
    layer = model.get_layer(name)
    if layer.fixed_range is not None:
        return nudge_range(*layer.fixed_range)
    return nudge_range(float(layer.min_var.numpy()), float(layer.max_var.numpy()))


def _quant_weights(w, s_in):
    s_w, z_w = nudge_range(w.min(), w.max(), narrow_range=True)
    q_w = quantize(w, s_w, z_w, narrow_range=True)
    return q_w, s_w, z_w


def export_integer_model(model):
    """Gera um dicionário só com uint8 (pesos/ativações), int32 (bias) e escalas.

    As escalas reais aparecem apenas para calcular os multiplicadores M; na
    inferência elas viram (M0, shift) inteiros dentro de `requantize`.
    """
    P = {"act": {}}

    def act(name):
        P["act"][name] = _act_params(model, name)
        return P["act"][name]

    def conv_entry(conv_name, in_name, out_name):
        layer = model.get_layer(conv_name)
        w, b = (t.numpy().astype(np.float64) for t in layer.folded_params())
        s_in, _ = P["act"][in_name]
        q_w, s_w, z_w = _quant_weights(w, s_in)
        s_out, z_out = act(out_name)
        P[conv_name] = dict(q_w=q_w, z_w=z_w, s_w=s_w,
                            bias=np.round(b / (s_in * s_w)).astype(np.int64),
                            stride=layer.strides, relu=layer.relu,
                            M=s_in * s_w / s_out, in_name=in_name, out_name=out_name)

    act("input_q")
    conv_entry("stem", "input_q", "stem_q")
    x_name = "stem_q"
    for i, (f, s) in enumerate(BLOCKS):
        conv_entry(f"b{i}_conv1", x_name, f"b{i}_q1")
        conv_entry(f"b{i}_conv2", f"b{i}_q1", f"b{i}_q2")
        short = f"b{i}_short"
        if short in [l.name for l in model.layers]:
            conv_entry(short, x_name, f"b{i}_qs")
            P[f"b{i}_skip"] = f"b{i}_qs"
        else:
            P[f"b{i}_skip"] = x_name
        act(f"b{i}_add")
        x_name = f"b{i}_add"
    P["gap_in"] = x_name
    act("gap_q")
    fc = model.get_layer("fc")
    w, b = fc.kernel.numpy().astype(np.float64), fc.bias.numpy().astype(np.float64)
    s_in, _ = P["act"]["gap_q"]
    q_w, s_w, z_w = _quant_weights(w, s_in)
    s_out, z_out = act("fc_q")
    P["fc"] = dict(q_w=q_w, z_w=z_w, s_w=s_w,
                   bias=np.round(b / (s_in * s_w)).astype(np.int64),
                   M=s_in * s_w / s_out)
    return P


def integer_inference(P, images_uint8):
    """Inferência da ResNet-8 usando apenas inteiros. Retorna os logits uint8."""
    A = P["act"]
    buf = {"input_q": np.asarray(images_uint8, np.int64)}   # S=1/255, Z=0: é o próprio pixel

    def run_conv(name):
        c = P[name]
        _, z_in = A[c["in_name"]]
        _, z_out = A[c["out_name"]]
        acc = int_conv2d(buf[c["in_name"]], z_in, c["q_w"], c["z_w"], c["bias"], c["stride"])
        buf[c["out_name"]] = requantize(acc, c["M"], z_out, relu=c["relu"])

    run_conv("stem")
    x_name = "stem_q"
    for i in range(len(BLOCKS)):
        run_conv(f"b{i}_conv1")
        run_conv(f"b{i}_conv2")
        if f"b{i}_short" in P:
            run_conv(f"b{i}_short")
        skip, main = P[f"b{i}_skip"], f"b{i}_q2"
        (s1, z1), (s2, z2), (so, zo) = A[skip], A[main], A[f"b{i}_add"]
        buf[f"b{i}_add"] = int_add(buf[skip], s1, z1, buf[main], s2, z2, so, zo, relu=True)
        x_name = f"b{i}_add"

    (si, zi), (sg, zg) = A[x_name], A["gap_q"]
    g = int_global_avg_pool(buf[x_name], si, zi, sg, zg)
    fc = P["fc"]
    acc = int_dense(g, zg, fc["q_w"], fc["z_w"], fc["bias"])
    return requantize(acc, fc["M"], A["fc_q"][1]).astype(np.uint8)


def dequantize_logits(P, q_logits):
    s, z = P["act"]["fc_q"]
    return s * (q_logits.astype(np.float64) - z)
