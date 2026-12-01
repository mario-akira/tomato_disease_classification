#!/usr/bin/env python3
"""Confere se um .tflite atende às regras do firmware SSCMA do Grove Vision AI V2
(detector YOLOv5 ou classificador). Uso: python check_model.py modelo.tflite"""
import os, sys
from collections import Counter
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

INT8, UINT8 = 9, 3
FIRMWARE_OPS = {
    "ABS", "ADD", "ADD_N", "ARG_MAX", "ARG_MIN", "ASSIGN_VARIABLE", "AVERAGE_POOL_2D", "BATCH_TO_SPACE_ND",
    "BROADCAST_ARGS", "BROADCAST_TO", "CALL_ONCE", "CAST", "CEIL", "CIRCULAR_BUFFER", "CONCATENATION",
    "CONV_2D", "COS", "CUMSUM", "DEPTH_TO_SPACE", "DEPTHWISE_CONV_2D", "DEQUANTIZE",
    "TFLite_Detection_PostProcess", "DIV", "ELU", "EQUAL", "ethos-u", "EXP", "EXPAND_DIMS", "FILL", "FLOOR",
    "FLOOR_DIV", "FLOOR_MOD", "FULLY_CONNECTED", "GATHER", "GATHER_ND", "GREATER", "GREATER_EQUAL",
    "HARD_SWISH", "IF", "L2_NORMALIZATION", "L2_POOL_2D", "LEAKY_RELU", "LESS", "LESS_EQUAL", "LOG",
    "LOG_SOFTMAX", "LOGICAL_AND", "LOGICAL_NOT", "LOGICAL_OR", "LOGISTIC", "MAX_POOL_2D", "MAXIMUM", "MEAN",
    "MINIMUM", "MIRROR_PAD", "MUL", "NEG", "NOT_EQUAL", "PACK", "PAD", "PADV2", "PRELU", "QUANTIZE",
    "READ_VARIABLE", "REDUCE_MAX", "RELU", "RELU6", "RESHAPE", "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR",
    "ROUND", "RSQRT", "SELECT_V2", "SHAPE", "SIN", "SLICE", "SOFTMAX", "SPACE_TO_BATCH_ND", "SPACE_TO_DEPTH",
    "SPLIT", "SPLIT_V", "SQRT", "SQUARE", "SQUARED_DIFFERENCE", "SQUEEZE", "STRIDED_SLICE", "SUB", "SUM",
    "SVDF", "TANH", "TRANSPOSE", "TRANSPOSE_CONV", "UNIDIRECTIONAL_SEQUENCE_LSTM", "UNPACK", "VAR_HANDLE",
    "WHILE", "ZEROS_LIKE",
}

def load_schema():
    try:
        from tensorflow.lite.python import schema_py_generated as fb
        return fb.Model.GetRootAsModel, fb.BuiltinOperator
    except ImportError:
        from ethosu.vela.tflite.Model import Model
        from ethosu.vela.tflite.BuiltinOperator import BuiltinOperator
        return Model.GetRootAsModel, BuiltinOperator

def tensor_info(t):
    shape = [int(x) for x in t.ShapeAsNumpy()] if t.ShapeLength() else []
    q = t.Quantization(); scale, zp = 0.0, 0
    if q is not None and q.ScaleLength():
        scale, zp = float(q.ScaleAsNumpy()[0]), int(q.ZeroPointAsNumpy()[0])
    return shape, t.Type(), scale, zp

def main(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Arquivo não existe: {p}\n.tflite encontrados:\n  " +
                         "\n  ".join(str(f) for f in sorted(Path('.').rglob('*.tflite'))))
    if p.stat().st_size == 0:
        raise SystemExit(f"Arquivo vazio: {p}. A exportação ou o Vela falhou.")
    get_root, builtin_ops = load_schema()
    names = {v: k for k, v in vars(builtin_ops).items() if not k.startswith("_")}
    model = get_root(p.read_bytes(), 0); sg = model.Subgraphs(0)
    ops = Counter()
    for k in range(sg.OperatorsLength()):
        oc = model.OperatorCodes(sg.Operators(k).OpcodeIndex())
        code = max(getattr(oc, "BuiltinCode", lambda: 0)(), getattr(oc, "DeprecatedBuiltinCode", lambda: 0)())
        ops[oc.CustomCode().decode() if oc.CustomCode() else names.get(code, str(code))] += 1
    ok = True
    def check(cond, msg):
        nonlocal ok
        print(("  OK    " if cond else "  ERRO  ") + msg); ok &= bool(cond)
    print(f"Modelo: {p} ({p.stat().st_size / 1024:.0f} KB)\n  operadores: {dict(ops)}")
    if "ethos-u" in ops:
        print(f"  Vela aplicado. Fora da NPU: {({k: v for k, v in ops.items() if k != 'ethos-u'}) or 'nenhum'}")
    else:
        print("  AVISO: sem operador ethos-u, não passou pelo Vela (roda só na CPU).")
    missing = sorted(k for k in ops if k not in FIRMWARE_OPS)
    check(not missing, "todos os operadores existem no firmware" + (f" (FALTAM: {missing})" if missing else ""))
    if any(k in ops for k in ("DEQUANTIZE", "QUANTIZE")):
        print("  AVISO: QUANTIZE/DEQUANTIZE no grafo = trechos em ponto flutuante.")
    check(sg.InputsLength() == 1 and sg.OutputsLength() == 1, "1 entrada e 1 saída")
    ishape, itype, s_in, z_in = tensor_info(sg.Tensors(sg.Inputs(0)))
    oshape, otype, s_out, z_out = tensor_info(sg.Tensors(sg.Outputs(0)))
    print(f"  entrada {ishape} tipo={itype} escala={s_in:.6f} zp={z_in}")
    print(f"  saída   {oshape} tipo={otype} escala={s_out:.6f} zp={z_out}")

    check(len(ishape) == 4 and ishape[0] == 1 and ishape[3] in (1, 3), "entrada NHWC [1, H, W, 3 ou 1]")
    h, w = (ishape[1], ishape[2]) if len(ishape) == 4 else (0, 0)
    check(h >= 32 and h % 32 == 0, f"altura >= 32 e múltipla de 32 ({h})")
    if h != w:
        print(f"  AVISO: entrada não quadrada ({h}x{w}); prefira H = W")
    check(itype == INT8, "entrada int8")
    check(abs(s_in - 1 / 255) < 1e-4 and z_in == -128, "entrada = pixel/255 com zero point -128")

    if len(oshape) == 3:
        print("  Tipo detectado: detector YOLOv5")
        check(h == w, "detector exige entrada quadrada")
        n_expected = ((w >> 5) ** 2 + (w >> 4) ** 2 + (w >> 3) ** 2) * 3
        check(oshape[0] == 1 and oshape[1] == n_expected,
              f"N = {oshape[1]} (firmware exige {n_expected}: escalas 8/16/32 x 3 âncoras)")
        check(6 <= oshape[2] <= 85, f"5 + classes entre 6 e 85 (tem {oshape[2]})")
        check(otype == INT8, "saída int8")
        check(0 < s_out < 0.1, "escala da saída < 0.1 (coordenadas normalizadas 0..1)")
    elif len(oshape) == 2:
        print("  Tipo detectado: classificador")
        check(oshape[0] == 1 and oshape[1] >= 2, f"saída [1, C] com C >= 2 (C = {oshape[1]})")
        check(otype in (INT8, UINT8), "saída int8/uint8")
        check(0 < s_out < 0.1, "escala da saída < 0.1 (Softmax -> probabilidade 0..1)")
        if "SOFTMAX" not in ops and "ethos-u" not in ops:
            print("  AVISO: sem SOFTMAX no grafo; o firmware espera probabilidades 0..1")
    elif len(oshape) == 4:
        print("  Tipo detectado: FOMO (saída 4D). Este verificador não cobre as regras do FOMO;")
        print("  se a intenção era classificador, achate a saída para [1, C].")
        ok = False
    else:
        check(False, f"forma de saída {oshape} não corresponde a nenhum tipo suportado")
    print("\nResultado:", "compatível com o firmware" if ok else "INCOMPATÍVEL, veja os itens com ERRO")
    return 0 if ok else 1

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
