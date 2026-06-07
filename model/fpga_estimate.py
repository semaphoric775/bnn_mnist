"""
FPGA resource estimation for the BNN MNIST model.

Architecture: 784 -> 2048 -> 2048 -> 10
All weights are 1-bit (binary) at inference.
Hidden activations are 1-bit (binary) at inference.
First layer input: 8-bit fixed-point (paper Algorithm 4).
Output activations: integer accumulator, then BN (no binarization).
"""

import math

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
INPUT_SIZE  = 784
HIDDEN_SIZE = 320
OUTPUT_SIZE = 10
INPUT_BITS  = 8     # pixel precision (paper Algorithm 4)
BN_BITS     = 16    # fixed-point width for BN thresholds / params

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mb(bits):
    return bits / 1024**2

def acc_width(n_inputs):
    """Signed accumulator bits needed to sum n_inputs ±1 values."""
    return math.ceil(math.log2(n_inputs + 1)) + 1  # +1 for sign

# ---------------------------------------------------------------------------
# 1. Storage
# ---------------------------------------------------------------------------
print("=" * 60)
print("STORAGE")
print("=" * 60)

# Input image
input_bits = INPUT_SIZE * INPUT_BITS
print(f"\nInput image (28×28 @ {INPUT_BITS}-bit):")
print(f"  {input_bits:>10,} bits  ({mb(input_bits):.4f} Mb)")

# Binary weights (1 bit per weight — no bias, BN absorbs it)
fc1_w = INPUT_SIZE  * HIDDEN_SIZE   # 784  × 2048
fc2_w = HIDDEN_SIZE * HIDDEN_SIZE   # 2048 × 2048
fc3_w = HIDDEN_SIZE * OUTPUT_SIZE   # 2048 × 10
total_w = fc1_w + fc2_w + fc3_w

print(f"\nWeights (1-bit binary):")
print(f"  FC1  {INPUT_SIZE:>4}×{HIDDEN_SIZE}: {fc1_w:>10,} bits  ({mb(fc1_w):.4f} Mb)")
print(f"  FC2  {HIDDEN_SIZE}×{HIDDEN_SIZE}: {fc2_w:>10,} bits  ({mb(fc2_w):.4f} Mb)")
print(f"  FC3  {HIDDEN_SIZE}×{OUTPUT_SIZE:>4}: {fc3_w:>10,} bits  ({mb(fc3_w):.4f} Mb)")
print(f"  Total:             {total_w:>10,} bits  ({mb(total_w):.4f} Mb)")

# BatchNorm parameters
# Hidden layers 1 & 2: BN folds into a per-neuron threshold — sign(BN(s)) = (s > t_k),
# so only one threshold per output neuron is needed.
# Output layer 3: full BN (γ, β, running_mean, running_var) to produce real-valued logits.
bn1_bits = HIDDEN_SIZE  * BN_BITS          # 2048 thresholds
bn2_bits = HIDDEN_SIZE  * BN_BITS
bn3_bits = OUTPUT_SIZE  * 4 * BN_BITS      # γ, β, μ, σ for 10 neurons
total_bn = bn1_bits + bn2_bits + bn3_bits

print(f"\nBatchNorm params ({BN_BITS}-bit fixed-point):")
print(f"  BN1  threshold × {HIDDEN_SIZE}: {bn1_bits:>8,} bits  ({mb(bn1_bits):.4f} Mb)")
print(f"  BN2  threshold × {HIDDEN_SIZE}: {bn2_bits:>8,} bits  ({mb(bn2_bits):.4f} Mb)")
print(f"  BN3  4 params  × {OUTPUT_SIZE:>4}: {bn3_bits:>8,} bits  ({mb(bn3_bits):.4f} Mb)")
print(f"  Total:                    {total_bn:>8,} bits  ({mb(total_bn):.4f} Mb)")

# Activation buffers
# FC1: 8-bit input decomposed into bit planes; accumulator width = INPUT_BITS + log2(INPUT_SIZE)
fc1_acc_w = INPUT_BITS + math.ceil(math.log2(INPUT_SIZE))   # 8 + 10 = 18 bits
fc2_acc_w = acc_width(HIDDEN_SIZE)                           # 12 bits
fc3_acc_w = acc_width(HIDDEN_SIZE)                           # 12 bits

fc1_acc_bits = HIDDEN_SIZE * fc1_acc_w
fc2_acc_bits = HIDDEN_SIZE * fc2_acc_w
fc3_acc_bits = OUTPUT_SIZE * fc3_acc_w
bin1_bits    = HIDDEN_SIZE   # 1-bit after binarize
bin2_bits    = HIDDEN_SIZE   # 1-bit after binarize
total_act    = fc1_acc_bits + bin1_bits + fc2_acc_bits + bin2_bits + fc3_acc_bits

print(f"\nActivation buffers:")
print(f"  FC1 accumulators ({fc1_acc_w}-bit × {HIDDEN_SIZE}): {fc1_acc_bits:>8,} bits  ({mb(fc1_acc_bits):.4f} Mb)")
print(f"  Binary acts 1    ( 1-bit × {HIDDEN_SIZE}): {bin1_bits:>8,} bits  ({mb(bin1_bits):.4f} Mb)")
print(f"  FC2 accumulators ({fc2_acc_w}-bit × {HIDDEN_SIZE}): {fc2_acc_bits:>8,} bits  ({mb(fc2_acc_bits):.4f} Mb)")
print(f"  Binary acts 2    ( 1-bit × {HIDDEN_SIZE}): {bin2_bits:>8,} bits  ({mb(bin2_bits):.4f} Mb)")
print(f"  FC3 accumulators ({fc3_acc_w}-bit × {OUTPUT_SIZE:>4}): {fc3_acc_bits:>8,} bits  ({mb(fc3_acc_bits):.4f} Mb)")
print(f"  Total:                          {total_act:>8,} bits  ({mb(total_act):.4f} Mb)")

grand_total = input_bits + total_w + total_bn + total_act
print(f"\nGrand total storage:  {grand_total:,} bits  ({mb(grand_total):.4f} Mb)")

# ---------------------------------------------------------------------------
# 2. Operations
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("OPERATIONS (binary XNOR-equivalent)")
print("=" * 60)

# FC1: 8-bit input decomposed into INPUT_BITS binary planes (paper Algorithm 4).
# Each plane requires INPUT_SIZE × HIDDEN_SIZE XNORs.
fc1_xnor = INPUT_BITS * INPUT_SIZE * HIDDEN_SIZE
# FC2, FC3: fully binary I/O
fc2_xnor = HIDDEN_SIZE * HIDDEN_SIZE
fc3_xnor = HIDDEN_SIZE * OUTPUT_SIZE
total_xnor = fc1_xnor + fc2_xnor + fc3_xnor

# Popcount adder-tree depth per layer
fc1_depth = math.ceil(math.log2(INPUT_SIZE))    # 10
fc2_depth = math.ceil(math.log2(HIDDEN_SIZE))   # 11
fc3_depth = math.ceil(math.log2(HIDDEN_SIZE))   # 11

print(f"\nFC1  ({INPUT_BITS}×{INPUT_SIZE}→{HIDDEN_SIZE}, bit-plane decomp.):")
print(f"  XNOR ops:       {fc1_xnor:>12,}  ({100*fc1_xnor/total_xnor:.1f}% of total)")
print(f"  Popcount depth: {fc1_depth:>12} adder levels")

print(f"\nFC2  ({HIDDEN_SIZE}→{HIDDEN_SIZE}, binary I/O):")
print(f"  XNOR ops:       {fc2_xnor:>12,}  ({100*fc2_xnor/total_xnor:.1f}%)")
print(f"  Popcount depth: {fc2_depth:>12} adder levels")

print(f"\nFC3  ({HIDDEN_SIZE}→{OUTPUT_SIZE}, binary I/O):")
print(f"  XNOR ops:       {fc3_xnor:>12,}  ({100*fc3_xnor/total_xnor:.1f}%)")
print(f"  Popcount depth: {fc3_depth:>12} adder levels")

print(f"\nTotal XNOR ops:   {total_xnor:>12,}")

# ---------------------------------------------------------------------------
# 3. Latency in clock cycles
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("LATENCY (clock cycles)")
print("=" * 60)

# Scenario A: Fully serial — one XNOR per clock cycle.
A_fc1   = fc1_xnor
A_fc2   = fc2_xnor
A_fc3   = fc3_xnor
A_bn    = HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_SIZE * 3  # threshold cmp × 2 layers + scale/shift × 3 ops
A_total = A_fc1 + A_fc2 + A_fc3 + A_bn

print(f"\nScenario A — Fully serial (1 XNOR/cycle):")
print(f"  FC1:  {A_fc1:>12,}")
print(f"  FC2:  {A_fc2:>12,}")
print(f"  FC3:  {A_fc3:>12,}")
print(f"  BN:   {A_bn:>12,}")
print(f"  Total:{A_total:>12,} cycles")

# Scenario B: Layer-parallel — all output neurons computed simultaneously,
# inputs streamed one element per cycle into a shared XNOR-accumulate array,
# popcount adder tree adds pipeline depth after the last input.
# FC1: stream INPUT_BITS × INPUT_SIZE inputs (bit planes); all HIDDEN_SIZE neurons accumulate.
B_fc1   = INPUT_BITS * INPUT_SIZE + fc1_depth
B_fc2   = HIDDEN_SIZE + fc2_depth
B_fc3   = HIDDEN_SIZE + fc3_depth
B_bn    = 3   # 1 pipeline stage per BN layer
B_total = B_fc1 + B_fc2 + B_fc3 + B_bn

print(f"\nScenario B — Layer-parallel (all {HIDDEN_SIZE} output neurons in parallel,")
print(f"             inputs streamed serially, popcount tree pipelined):")
print(f"  FC1:  {B_fc1:>12,}  ({INPUT_BITS}×{INPUT_SIZE} stream + {fc1_depth} popcount levels)")
print(f"  FC2:  {B_fc2:>12,}  ({HIDDEN_SIZE} stream + {fc2_depth} popcount levels)")
print(f"  FC3:  {B_fc3:>12,}  ({HIDDEN_SIZE} stream + {fc3_depth} popcount levels)")
print(f"  BN:   {B_bn:>12,}  (pipelined)")
print(f"  Total:{B_total:>12,} cycles")

# Scenario C: Fully parallel — all neurons and all inputs simultaneously.
# Only the adder-tree depth (popcount) remains as latency.
# FC1 also has INPUT_BITS serial stages for the bit-plane accumulation.
C_fc1   = INPUT_BITS + fc1_depth
C_fc2   = fc2_depth
C_fc3   = fc3_depth
C_bn    = 3
C_total = C_fc1 + C_fc2 + C_fc3 + C_bn

print(f"\nScenario C — Fully parallel (all neurons AND all inputs at once,")
print(f"             theoretical minimum; unrealistic resource cost):")
print(f"  FC1:  {C_fc1:>12,}  ({INPUT_BITS} bit-plane stages + {fc1_depth} popcount levels)")
print(f"  FC2:  {C_fc2:>12,}  (popcount depth only)")
print(f"  FC3:  {C_fc3:>12,}")
print(f"  BN:   {C_bn:>12,}")
print(f"  Total:{C_total:>12,} cycles")

print()
print(f"At 100 MHz:")
print(f"  Scenario A: {A_total / 100e6 * 1e3:.2f} ms / inference")
print(f"  Scenario B: {B_total / 100e6 * 1e6:.2f} µs / inference")
print(f"  Scenario C: {C_total / 100e6 * 1e9:.0f} ns / inference")
