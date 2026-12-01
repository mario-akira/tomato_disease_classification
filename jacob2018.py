"""
Implementação da técnica de
    B. Jacob et al., "Quantization and Training of Neural Networks for Efficient
    Integer-Arithmetic-Only Inference", CVPR 2018 (arXiv:1712.05877).

O módulo cobre as duas metades do artigo:

1) Treinamento com quantização simulada (Seção 3 / Apêndice C)
   - Esquema afim  r = S (q - Z)  com q uint8 (Eq. 1).
   - Pesos: faixa [min(w), max(w)] por tensor, "nudged" para que o zero real seja
     exatamente representável; faixa estreita [1, 255] (como no TF).
   - Ativações: faixa [a, b] estimada por média móvel exponencial (EMA) de
     min/max durante o treino; quantização das ativações desligada nos primeiros
     passos (quant_delay), como sugerido na Seção 3.1.
   - Bias NÃO é quantizado no treino (vira int32 com S_bias = S_w * S_in, Z = 0).
   - Gradiente: straight-through estimator (o op fake_quant do TF já faz isso).
   - Batch Norm "dobrado" nos pesos (Seção 3.2, Fig. C.8):
         w_fold = gamma * w / sqrt(var + eps),  b_fold = beta - gamma*mu/sqrt(var+eps)
     Durante o treino usa-se mu/var do lote (e atualiza-se a EMA); depois de
     `bn_freeze_delay` passos passa-se a usar as estatísticas móveis, que são as
     mesmas usadas na inferência.
   - Ativação (ReLU) fundida à camada e seguida de quantização da saída.

2) Inferência apenas com aritmética inteira (Seção 2)
   - M = S1*S2/S3 representado como M0 * 2^-n com M0 int32 em [2^30, 2^31) (Eq. 6).
   - Acumulação int32 de (q1 - Z1)(q2 - Z2) + bias int32 (Eqs. 7-10).
   - Multiplicação de ponto fixo com arredondamento (SaturatingRoundingDoublingHighMul)
     seguida de deslocamento com arredondamento (RoundingDivideByPOT), como no gemmlowp.
   - Clamp no intervalo uint8 / ReLU fundida (Seção 2.4).
   - Soma de tensores com reescala em ponto fixo (Apêndice A.2).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras

NUM_BITS = 8
QMIN, QMAX = 0, 2 ** NUM_BITS - 1          # ativações: uint8 [0, 255]
QMIN_NARROW = 1                             # pesos: faixa estreita [1, 255]


# =============================================================================
# Parte 1 — Camadas para treinamento com quantização simulada
# =============================================================================
def _fake_quant(x, mn, mx, narrow_range=False):
    """Quantiza-dequantiza x em 8 bits na faixa [mn, mx] (com nudging) usando STE."""
    mn = tf.minimum(mn, 0.0)                # a faixa precisa conter o zero real
    mx = tf.maximum(mx, 0.0)
    mx = tf.maximum(mx, mn + 1e-6)
    return tf.quantization.fake_quant_with_min_max_vars(
        x, mn, mx, num_bits=NUM_BITS, narrow_range=narrow_range)


def fake_quant_weights(w):
    """Pesos: faixa = [min(w), max(w)] do próprio tensor (sem gradiente na faixa)."""
    mn = tf.stop_gradient(tf.reduce_min(w))
    mx = tf.stop_gradient(tf.reduce_max(w))
    return _fake_quant(w, mn, mx, narrow_range=True)


class FakeQuantActivation(keras.layers.Layer):
    """Quantização simulada de ativações com faixa por EMA de min/max.

    fixed_range=(a, b) fixa a faixa (usado na entrada: [0, 1] -> S = 1/255, Z = 0).
    """

    def __init__(self, ema_decay=0.99, quant_delay=0, fixed_range=None, **kw):
        super().__init__(**kw)
        self.ema_decay = ema_decay
        self.quant_delay = quant_delay
        self.fixed_range = fixed_range

    def build(self, input_shape):
        init_min, init_max = self.fixed_range or (0.0, 0.0)
        self.min_var = self.add_weight(name="min", shape=(), trainable=False,
                                       initializer=keras.initializers.Constant(init_min))
        self.max_var = self.add_weight(name="max", shape=(), trainable=False,
                                       initializer=keras.initializers.Constant(init_max))
        self.step = self.add_weight(name="step", shape=(), trainable=False,
                                    initializer="zeros")

    def call(self, x, training=None):
        if self.fixed_range is not None:
            return _fake_quant(x, tf.constant(self.fixed_range[0]),
                               tf.constant(self.fixed_range[1]))
        if not training:
            return _fake_quant(x, self.min_var, self.max_var)

        d = self.ema_decay
        bmin, bmax = tf.reduce_min(x), tf.reduce_max(x)
        first = tf.equal(self.step, 0.0)
        new_min = tf.where(first, bmin, d * self.min_var + (1 - d) * bmin)
        new_max = tf.where(first, bmax, d * self.max_var + (1 - d) * bmax)
        self.min_var.assign(new_min)
        self.max_var.assign(new_max)
        self.step.assign_add(1.0)
        xq = _fake_quant(x, new_min, new_max)
        # Seção 3.1: quantização das ativações desligada no início do treino
        return tf.where(self.step > self.quant_delay, xq, x)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(ema_decay=self.ema_decay, quant_delay=self.quant_delay,
                   fixed_range=self.fixed_range)
        return cfg


class QuantAddReLU(FakeQuantActivation):
    """Soma residual + ReLU + quantização da saída (fundidas, como na inferência)."""

    def call(self, inputs, training=None):
        a, b = inputs
        return super().call(tf.nn.relu(a + b), training=training)


class QConv2DBatchNorm(keras.layers.Layer):
    """Conv2D + BatchNorm dobrado nos pesos + ReLU opcional (Seção 3.2, Fig. C.8).

    A saída NÃO é quantizada aqui: coloque um FakeQuantActivation depois.
    """

    def __init__(self, filters, kernel_size, strides=1, relu=True, momentum=0.99,
                 epsilon=1e-3, bn_freeze_delay=10 ** 9, **kw):
        super().__init__(**kw)
        self.filters, self.kernel_size, self.strides = filters, kernel_size, strides
        self.relu, self.momentum, self.epsilon = relu, momentum, epsilon
        self.bn_freeze_delay = bn_freeze_delay

    def build(self, input_shape):
        cin, k, f = int(input_shape[-1]), self.kernel_size, self.filters
        self.kernel = self.add_weight(name="kernel", shape=(k, k, cin, f),
                                      initializer="he_normal")
        self.gamma = self.add_weight(name="gamma", shape=(f,), initializer="ones")
        self.beta = self.add_weight(name="beta", shape=(f,), initializer="zeros")
        self.moving_mean = self.add_weight(name="moving_mean", shape=(f,),
                                           initializer="zeros", trainable=False)
        self.moving_var = self.add_weight(name="moving_variance", shape=(f,),
                                          initializer="ones", trainable=False)
        self.step = self.add_weight(name="step", shape=(), initializer="zeros",
                                    trainable=False)

    def _conv(self, x, w):
        return tf.nn.conv2d(x, w, strides=self.strides, padding="SAME")

    def folded_params(self, mean=None, var=None):
        mean = self.moving_mean if mean is None else mean
        var = self.moving_var if var is None else var
        scale = self.gamma / tf.sqrt(var + self.epsilon)
        w_fold = self.kernel * scale                    # broadcast no eixo de saída
        b_fold = self.beta - mean * scale
        return w_fold, b_fold

    def call(self, x, training=None):
        if training:
            # 1ª convolução (float) só para obter as estatísticas do lote
            y = self._conv(x, self.kernel)
            bmean, bvar = tf.nn.moments(y, axes=[0, 1, 2])
            m = self.momentum
            self.moving_mean.assign(m * self.moving_mean + (1 - m) * bmean)
            self.moving_var.assign(m * self.moving_var + (1 - m) * bvar)
            self.step.assign_add(1.0)
            use_batch = self.step <= self.bn_freeze_delay
            mean = tf.where(use_batch, bmean, tf.convert_to_tensor(self.moving_mean))
            var = tf.where(use_batch, bvar, tf.convert_to_tensor(self.moving_var))
            w_fold, b_fold = self.folded_params(mean, var)
        else:
            w_fold, b_fold = self.folded_params()
        out = self._conv(x, fake_quant_weights(w_fold)) + b_fold
        return tf.nn.relu(out) if self.relu else out

    def get_config(self):
        cfg = super().get_config()
        cfg.update(filters=self.filters, kernel_size=self.kernel_size,
                   strides=self.strides, relu=self.relu, momentum=self.momentum,
                   epsilon=self.epsilon, bn_freeze_delay=self.bn_freeze_delay)
        return cfg


class QDense(keras.layers.Layer):
    """Camada densa com pesos com quantização simulada (bias em float -> int32)."""

    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, input_shape):
        self.kernel = self.add_weight(name="kernel", shape=(int(input_shape[-1]), self.units),
                                      initializer="glorot_uniform")
        self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")

    def call(self, x, training=None):
        return tf.matmul(x, fake_quant_weights(self.kernel)) + self.bias

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units)
        return cfg


# =============================================================================
# Parte 2 — Parâmetros de quantização e aritmética inteira (NumPy)
# =============================================================================
def nudge_range(mn, mx, narrow_range=False):
    """Mesmo 'nudging' do fake_quant: devolve (S, Z) com Z inteiro e 0.0 exato."""
    mn, mx = min(float(mn), 0.0), max(float(mx), 0.0)
    mx = max(mx, mn + 1e-6)
    qmin = QMIN_NARROW if narrow_range else QMIN
    scale = (mx - mn) / (QMAX - qmin)
    zp_from_min = qmin - mn / scale
    zp = int(np.clip(np.round(zp_from_min), qmin, QMAX))
    return scale, zp


def quantize(r, scale, zp, narrow_range=False):
    """r real -> q uint8 (Eq. 1 invertida, com clamp)."""
    qmin = QMIN_NARROW if narrow_range else QMIN
    q = np.floor(np.asarray(r, np.float64) / scale + 0.5) + zp
    return np.clip(q, qmin, QMAX).astype(np.int64)


def quantize_multiplier(M):
    """M real (>0) -> (M0 int32 em [2^30, 2^31), shift) com M = M0 * 2^(shift-31) (Eq. 6)."""
    if M == 0:
        return 0, 0
    q, shift = np.frexp(M)                  # M = q * 2^shift, q em [0.5, 1)
    M0 = int(np.round(q * (1 << 31)))
    if M0 == (1 << 31):
        M0 //= 2
        shift += 1
    return M0, int(shift)


def saturating_rounding_doubling_high_mul(a, b):
    """Parte alta de 2*a*b com arredondamento ao mais próximo (gemmlowp)."""
    a = np.asarray(a, np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    s = ab + nudge
    res = np.sign(s) * (np.abs(s) >> 31)    # divisão que trunca para zero, como em C
    overflow = (a == -(1 << 31)) & (b == -(1 << 31))
    return np.where(overflow, (1 << 31) - 1, res).astype(np.int64)


def rounding_divide_by_pot(x, exponent):
    """x / 2^exponent com arredondamento ao mais próximo (empates para longe do zero)."""
    if exponent == 0:
        return np.asarray(x, np.int64)
    x = np.asarray(x, np.int64)
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> exponent) + (remainder > threshold).astype(np.int64)


def multiply_by_quantized_multiplier(x, M0, shift):
    """Aplica M = M0 * 2^(shift-31) a um acumulador int32 usando só inteiros."""
    left = max(shift, 0)
    right = max(-shift, 0)
    x = np.asarray(x, np.int64) * (1 << left)
    return rounding_divide_by_pot(saturating_rounding_doubling_high_mul(x, M0), right)


def requantize(acc, M, zp_out, relu=False):
    """int32 -> uint8: q3 = Z3 + M*acc, com clamp [0,255] (ou [Z3,255] com ReLU)."""
    M0, shift = quantize_multiplier(M)
    q = multiply_by_quantized_multiplier(acc, M0, shift) + zp_out
    lo = zp_out if relu else QMIN
    return np.clip(q, lo, QMAX).astype(np.int64)


# ------------------------------- kernels inteiros ----------------------------
def _same_pads(n, k, s):
    out = -(-n // s)
    total = max((out - 1) * s + k - n, 0)
    return total // 2, total - total // 2, out


def int_conv2d(q_x, zx, q_w, zw, bias_q, stride):
    """Acumulador int32 de sum((q_x - Zx)(q_w - Zw)) + bias (Eqs. 7-10).

    O padding 'SAME' usa Zx (o zero real), como a Seção 2 exige.
    A soma é exata: |termos| < 2^16 e há < 2^20 termos, então cabe em float64.
    """
    n, h, w, c = q_x.shape
    k = q_w.shape[0]
    pt, pb, ho = _same_pads(h, k, stride)
    pl, pr, wo = _same_pads(w, k, stride)
    x = np.pad(q_x - zx, ((0, 0), (pt, pb), (pl, pr), (0, 0)))   # pad com 0 real
    win = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    win = win[:, ::stride, ::stride][:, :ho, :wo]              # (n, ho, wo, c, k, k)
    cols = win.reshape(n * ho * wo, c * k * k).astype(np.float64)
    wmat = (q_w - zw).transpose(2, 0, 1, 3).reshape(c * k * k, -1).astype(np.float64)
    acc = np.rint(cols @ wmat).astype(np.int64) + bias_q
    return acc.reshape(n, ho, wo, -1)


def int_dense(q_x, zx, q_w, zw, bias_q):
    acc = (q_x - zx).astype(np.float64) @ (q_w - zw).astype(np.float64)
    return np.rint(acc).astype(np.int64) + bias_q


def int_add(q1, s1, z1, q2, s2, z2, s_out, z_out, relu=True, left_shift=20):
    """Soma de dois tensores uint8 com escalas diferentes (Apêndice A.2)."""
    twice_max = 2.0 * max(s1, s2)
    a = multiply_by_quantized_multiplier((q1 - z1) * (1 << left_shift),
                                         *quantize_multiplier(s1 / twice_max))
    b = multiply_by_quantized_multiplier((q2 - z2) * (1 << left_shift),
                                         *quantize_multiplier(s2 / twice_max))
    return requantize(a + b, twice_max / ((1 << left_shift) * s_out), z_out, relu)


def int_global_avg_pool(q_x, s_in, z_in, s_out, z_out):
    n, h, w, c = q_x.shape
    acc = (q_x - z_in).sum(axis=(1, 2))                         # int32
    return requantize(acc, s_in / (h * w * s_out), z_out)
