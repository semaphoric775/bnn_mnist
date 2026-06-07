"""
Generate golden reference vectors for HDL testbenches.

Simulates the FPGA-domain BNN inference (integer arithmetic) and saves one
test vector per digit class (0-9). Cross-checks predictions against the
float PyTorch model.

Output files (hdl/test/golden/):
  img_{i}.hex    — 784 lines, 2-char hex uint8 pixel values
  act1_{i}.hex   — 1 line, 80-char hex packed 320-bit binary activation
  act2_{i}.hex   — 1 line, 80-char hex packed 320-bit binary activation
  logit_{i}.hex  — 10 lines, 5-char hex signed 18-bit FC3 accumulators
  pred_{i}.txt   — 1 line, predicted class digit
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).parent))
from bnn import BNN

EPS = 1e-5
PIXEL_SCALE = 127.5
CKPT = Path(__file__).parent / "bnn_mnist.pth"
DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent.parent / "hdl" / "test" / "golden"
ACC_BITS = 18


# ---------------------------------------------------------------------------
# FPGA-domain inference helpers
# ---------------------------------------------------------------------------

def binarize_weights(w: np.ndarray) -> np.ndarray:
    """sign(w) → {0, 1}, shape preserved."""
    return (w > 0).astype(np.int8)


def float_thresh(gamma, beta, mean, var):
    return mean - (beta / gamma) * np.sqrt(var + EPS)


def fc_layer_hw(inputs: np.ndarray, w_bin: np.ndarray) -> np.ndarray:
    """
    Compute FC layer accumulator in FPGA domain.
    inputs: [N_IN] — uint8 pixels (FC1) or binary {0,1} activations (FC2/FC3)
    w_bin:  [N_OUT, N_IN] — binarized weights {0,1}
    Returns: [N_OUT] int32 accumulator values
    """
    signs = w_bin * 2 - 1          # {0,1} → {-1,+1}
    inp_signed = inputs * 2 - 1    # for binary inputs: {0,1} → {-1,+1}
    # For FC1, inputs are uint8 so we use them directly (not converted to ±1)
    return (signs * inputs[np.newaxis, :]).sum(axis=1).astype(np.int32)


def fc1_hw(pixels: np.ndarray, w_bin: np.ndarray) -> np.ndarray:
    """FC1: sum_i(uint8[i] * sign_w[n,i])"""
    signs = w_bin.astype(np.int32) * 2 - 1  # {0,1} → {-1,+1}
    return (signs * pixels[np.newaxis, :].astype(np.int32)).sum(axis=1)


def fc_binary_hw(acts: np.ndarray, w_bin: np.ndarray) -> np.ndarray:
    """FC2/FC3: sum_i((2*act[i]-1) * (2*w[n,i]-1)) — XNOR-popcount."""
    act_signed = acts.astype(np.int32) * 2 - 1
    w_signed   = w_bin.astype(np.int32) * 2 - 1
    return (w_signed * act_signed[np.newaxis, :]).sum(axis=1)


def binarize_hw(acc: np.ndarray, thresh: np.ndarray) -> np.ndarray:
    """acc > thresh → {0, 1}"""
    return (acc > thresh).astype(np.uint8)


# ---------------------------------------------------------------------------
# Threshold computation (same formulas as export_bn_thresh.py)
# ---------------------------------------------------------------------------

def compute_thresholds(state: dict) -> tuple[np.ndarray, np.ndarray]:
    w1  = state["fc1.weight"].numpy()
    offset1 = ((w1 > 0).astype(np.float64) * 2 - 1).sum(axis=1)
    t_f1 = float_thresh(state["bn1.weight"].numpy(), state["bn1.bias"].numpy(),
                        state["bn1.running_mean"].numpy(), state["bn1.running_var"].numpy())
    thresh1 = np.round(PIXEL_SCALE * (t_f1 + offset1)).astype(np.int32)

    t_f2 = float_thresh(state["bn2.weight"].numpy(), state["bn2.bias"].numpy(),
                        state["bn2.running_mean"].numpy(), state["bn2.running_var"].numpy())
    thresh2 = np.round(t_f2).astype(np.int32)

    return thresh1, thresh2


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def pack_bits(bits: np.ndarray) -> str:
    """Pack a binary {0,1} array into a hex string, LSB = bit 0."""
    val = sum(int(b) << i for i, b in enumerate(bits))
    return f"{val:0{len(bits) // 4}x}"


def signed_hex(val: int, bits: int) -> str:
    mask = (1 << bits) - 1
    return f"{val & mask:0{(bits + 3) // 4}x}"


def write_vector(idx: int, pixels: np.ndarray, act1: np.ndarray, act2: np.ndarray,
                 logits: np.ndarray, pred: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUT_DIR / f"img_{idx}.hex", "w") as f:
        for p in pixels:
            f.write(f"{int(p):02x}\n")

    with open(OUT_DIR / f"act1_{idx}.hex", "w") as f:
        f.write(pack_bits(act1) + "\n")

    with open(OUT_DIR / f"act2_{idx}.hex", "w") as f:
        f.write(pack_bits(act2) + "\n")

    with open(OUT_DIR / f"logit_{idx}.hex", "w") as f:
        for v in logits:
            f.write(signed_hex(int(v), ACC_BITS) + "\n")

    with open(OUT_DIR / f"pred_{idx}.txt", "w") as f:
        f.write(f"{pred}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    state = torch.load(CKPT, map_location="cpu")

    w1_bin = binarize_weights(state["fc1.weight"].numpy())  # [320, 784]
    w2_bin = binarize_weights(state["fc2.weight"].numpy())  # [320, 320]
    w3_bin = binarize_weights(state["fc3.weight"].numpy())  # [10, 320]
    thresh1, thresh2 = compute_thresholds(state)

    # Float model for cross-check
    model = BNN(hidden_size=320)
    model.load_state_dict(state)
    model.eval()

    transform_float = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    test_ds = datasets.MNIST(DATA_DIR, train=False, download=False, transform=transform_float)

    found = {}  # digit → (pixels_uint8, float_tensor)
    for img_float, label in test_ds:
        label = int(label)
        if label in found:
            continue
        # Cross-check: float model must predict correctly
        with torch.no_grad():
            pred_float = int(model(img_float.unsqueeze(0)).argmax(dim=1))
        if pred_float != label:
            continue
        # Convert to uint8 for FPGA domain
        pixels_uint8 = np.round((img_float.numpy().flatten() + 1) * PIXEL_SCALE).clip(0, 255).astype(np.uint8)
        found[label] = pixels_uint8
        if len(found) == 10:
            break

    if len(found) < 10:
        raise RuntimeError(f"Could not find a correct example for every digit. Found: {sorted(found)}")

    mismatches = 0
    for digit in range(10):
        pixels = found[digit]

        # FPGA-domain forward pass
        acc1  = fc1_hw(pixels, w1_bin)
        act1  = binarize_hw(acc1, thresh1)
        acc2  = fc_binary_hw(act1, w2_bin)
        act2  = binarize_hw(acc2, thresh2)
        acc3  = fc_binary_hw(act2, w3_bin)
        pred  = int(acc3.argmax())

        write_vector(digit, pixels, act1, act2, acc3, pred)

        status = "OK" if pred == digit else f"MISMATCH (pred={pred})"
        print(f"  digit {digit}: pred={pred}  FC1 act={act1.sum()} ones  "
              f"FC2 act={act2.sum()} ones  [{status}]")
        if pred != digit:
            mismatches += 1

    print(f"\nWrote 10 vectors to {OUT_DIR}")
    if mismatches:
        print(f"WARNING: {mismatches} FPGA-domain prediction mismatches — "
              f"check fixed-point threshold accuracy")
    else:
        print("All 10 FPGA-domain predictions correct.")


if __name__ == "__main__":
    main()
