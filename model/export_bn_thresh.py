"""
Compute and export BatchNorm thresholds as signed 18-bit integers.

At inference, BN + binarize reduces to: act[n] = (acc[n] > thresh[n]) ? 1 : 0

Threshold derivation:
  float thresh[n] = running_mean[n] - (beta[n] / gamma[n]) * sqrt(running_var[n] + eps)

FC1 domain conversion (pixels stored as uint8, float = uint8/127.5 - 1):
  acc_hw[n] = sum_i(uint8[i] * sign(w[n,i]))
  acc_hw[n] = 127.5 * (acc_float[n] + offset[n])   where offset[n] = sum_i(sign(w[n,i]))
  thresh_hw[n] = round(127.5 * (thresh_float[n] + offset[n]))

FC2 domain (binary inputs ±1, identical in float and FPGA):
  thresh_hw[n] = round(thresh_float[n])

Output: hdl/src/mem/bn_thresh.mem
  640 lines × 18-bit signed 2's-complement hex (5 hex chars)
  Addresses 0..319   = FC1 thresholds
  Addresses 320..639 = FC2 thresholds
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

EPS = 1e-5
PIXEL_SCALE = 127.5  # uint8 → float conversion factor
ACC_BITS = 18
CKPT = Path(__file__).parent / "bnn_mnist.pth"
OUT_DIR = Path(__file__).parent.parent / "hdl" / "src" / "mem"


def float_thresh(gamma, beta, mean, var):
    return mean - (beta / gamma) * np.sqrt(var + EPS)


def to_signed_hex(values: np.ndarray, bits: int) -> list[str]:
    """Convert signed integer array to fixed-width 2's complement hex strings."""
    mask = (1 << bits) - 1
    hex_chars = (bits + 3) // 4
    result = []
    for v in values:
        result.append(f"{int(v) & mask:0{hex_chars}x}")
    return result


def main() -> None:
    state = torch.load(CKPT, map_location="cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- FC1 ---
    gamma1 = state["bn1.weight"].numpy()
    beta1  = state["bn1.bias"].numpy()
    mean1  = state["bn1.running_mean"].numpy()
    var1   = state["bn1.running_var"].numpy()
    w1     = state["fc1.weight"].numpy()

    assert np.all(gamma1 > 0), "Negative FC1 gamma — polarity handling not implemented"

    t_float1 = float_thresh(gamma1, beta1, mean1, var1)
    offset1  = (w1 > 0).astype(np.float64) * 2 - 1  # sign(w), shape [320, 784]
    offset1  = offset1.sum(axis=1)  # [320] sum of ±1 per output neuron
    t_hw1    = np.round(PIXEL_SCALE * (t_float1 + offset1)).astype(np.int32)

    max_val = 2 ** (ACC_BITS - 1) - 1
    if np.any(np.abs(t_hw1) > max_val):
        raise OverflowError(f"FC1 threshold overflows {ACC_BITS}-bit signed: "
                            f"range [{t_hw1.min()}, {t_hw1.max()}]")
    print(f"FC1 thresholds: range [{t_hw1.min()}, {t_hw1.max()}]  (18-bit max ±{max_val})")

    # --- FC2 ---
    gamma2 = state["bn2.weight"].numpy()
    beta2  = state["bn2.bias"].numpy()
    mean2  = state["bn2.running_mean"].numpy()
    var2   = state["bn2.running_var"].numpy()

    assert np.all(gamma2 > 0), "Negative FC2 gamma — polarity handling not implemented"

    t_float2 = float_thresh(gamma2, beta2, mean2, var2)
    t_hw2    = np.round(t_float2).astype(np.int32)
    print(f"FC2 thresholds: range [{t_hw2.min()}, {t_hw2.max()}]")

    # --- Write .mem file ---
    thresholds = np.concatenate([t_hw1, t_hw2])  # 640 entries
    lines = to_signed_hex(thresholds, ACC_BITS)
    out_path = OUT_DIR / "bn_thresh.mem"
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {out_path}  ({len(lines)} × {ACC_BITS}-bit entries)")


if __name__ == "__main__":
    main()
