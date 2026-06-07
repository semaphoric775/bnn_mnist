"""
Export binarized weights to Verilog $readmemh .mem files.

Output layout (hdl/src/mem/):
  fc1_g{0..19}.mem  — 784 lines × 16-bit hex  (group of 16 output neurons, FC1)
  fc2_g{0..19}.mem  — 320 lines × 16-bit hex  (FC2)
  fc3_g0.mem        — 320 lines × 10-bit hex  (FC3, only 10 output neurons)

Each line i in a .mem file represents input index i.
Bit j of the hex word is the weight for output neuron (group*N_PAR + j):
  1 = positive weight (+1), 0 = negative weight (-1).
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

N_PAR = 16
CKPT = Path(__file__).parent / "bnn_mnist.pth"
OUT_DIR = Path(__file__).parent.parent / "hdl" / "src" / "mem"


def write_mem(path: Path, rows: np.ndarray, width_bits: int) -> None:
    """Write a 2D binary array [depth, width_bits] to a $readmemh .mem file.

    Each row is packed LSB-first into a hex integer: bit j = rows[i, j].
    """
    hex_chars = (width_bits + 3) // 4
    with open(path, "w") as f:
        for row in rows:
            val = int(sum(int(b) << j for j, b in enumerate(row)))
            f.write(f"{val:0{hex_chars}x}\n")


def export_layer(name: str, W: np.ndarray, n_par: int) -> None:
    """Binarize W [N_OUT, N_IN] and write one .mem file per neuron group."""
    w_bin = (W > 0).astype(np.uint8)  # 1 = +1, 0 = -1
    n_out, n_in = w_bin.shape
    n_groups = (n_out + n_par - 1) // n_par

    # Pad output dimension to a multiple of n_par
    pad = n_groups * n_par - n_out
    if pad:
        w_bin = np.vstack([w_bin, np.zeros((pad, n_in), dtype=np.uint8)])

    for g in range(n_groups):
        group = w_bin[g * n_par : (g + 1) * n_par, :]  # [n_par, n_in]
        rows = group.T  # [n_in, n_par] — one row per input index
        actual_width = n_out if name == "fc3" else n_par
        out_path = OUT_DIR / f"{name}_g{g}.mem"
        write_mem(out_path, rows, actual_width)
        print(f"  {out_path.name}  ({n_in} × {actual_width}-bit)")


def main() -> None:
    state = torch.load(CKPT, map_location="cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Exporting FC1 weights [320, 784] → 20 groups:")
    export_layer("fc1", state["fc1.weight"].numpy(), N_PAR)

    print("Exporting FC2 weights [320, 320] → 20 groups:")
    export_layer("fc2", state["fc2.weight"].numpy(), N_PAR)

    print("Exporting FC3 weights [10, 320] → 1 group:")
    export_layer("fc3", state["fc3.weight"].numpy(), 10)

    print("Done.")


if __name__ == "__main__":
    main()
