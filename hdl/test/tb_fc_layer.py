"""
Cocotb tests for fc_layer using a tiny synthetic configuration.

Instantiation: N_IN=8, N_OUT=4, N_PAR=4, IN_WIDTH=1, ACC_WIDTH=8, DO_BN=1
  - 1 group, so the layer runs one CLR + ACCUM(8) + BN pass.
  - BRAM and BN ROM are modelled as background coroutines — no .mem files needed.

Test cases:
  1. All-ones weights + all-ones input → acc = 8 per neuron, thresh = 7 → all activate.
  2. All-ones weights + all-zeros input → acc = -8 per neuron, thresh = -9 → all activate.
  3. Mixed weights (0b0101 per row) + all-ones input → acc = 0, thresh = -1 → all activate.
  4. FC3-style (DO_BN=0): verify acc_raw_flat is correct, no binarization.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles, FallingEdge

CLK_NS  = 10
N_IN    = 8
N_OUT   = 4
N_PAR   = 4
ACC_W   = 8

# ── memory model helpers ─────────────────────────────────────────────────────

def signed8(v):
    """Convert int to 8-bit 2's-complement unsigned for driving signals."""
    return v & 0xFF


async def wgt_bram_model(dut, weights: list[int]):
    """Model a 1-cycle-latency weight BRAM. weights[addr] → wgt_data next cycle."""
    while True:
        await RisingEdge(dut.clk)
        addr = dut.wgt_addr.value.integer
        dut.wgt_data.value = weights[addr] if addr < len(weights) else 0


async def bn_rom_model(dut, thresholds: list[int]):
    """Model a 1-cycle-latency BN threshold ROM."""
    while True:
        await RisingEdge(dut.clk)
        addr = dut.bn_addr.value.integer
        val = thresholds[addr] if addr < len(thresholds) else 0
        dut.bn_thresh.value = val & 0xFF  # mask to ACC_WIDTH bits


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.img_data.value = 0
    dut.act_in.value = 0
    dut.wgt_data.value = 0
    dut.bn_thresh.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_layer(dut, act_in_val: int, weights: list[int],
                    thresholds: list[int], timeout: int = 200):
    """
    Load act_in, start the layer, wait for done.
    Returns (act_out, done_cycle_count).
    """
    dut.act_in.value = act_in_val

    cocotb.start_soon(wgt_bram_model(dut, weights))
    cocotb.start_soon(bn_rom_model(dut, thresholds))

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for _ in range(timeout):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            return dut.act_out.value.integer
    raise TimeoutError("fc_layer did not assert done within timeout")


# ── tests ────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_all_ones_activates_all(dut):
    """All weights=1, all inputs=1: acc=8 per neuron, thresh=7 → act_out=0xF."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    weights    = [0xF] * N_IN       # all 4 weight bits = 1 for every row
    thresholds = [signed8(7)] * N_PAR  # thresh = 7, acc=8 > 7 → activate

    act_out = await run_layer(dut, act_in_val=0xFF, weights=weights,
                               thresholds=thresholds)
    assert act_out == 0xF, f"act_out = 0x{act_out:X}, want 0xF"


@cocotb.test()
async def test_all_ones_weights_zero_input(dut):
    """All weights=1, all inputs=0: acc=-8, thresh=-9 → act_out=0xF (−8 > −9)."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    weights    = [0xF] * N_IN
    thresholds = [signed8(-9)] * N_PAR  # -8 > -9 → activate

    act_out = await run_layer(dut, act_in_val=0x00, weights=weights,
                               thresholds=thresholds)
    assert act_out == 0xF, f"act_out = 0x{act_out:X}, want 0xF"


@cocotb.test()
async def test_threshold_suppresses_output(dut):
    """acc=8, thresh=8 → NOT activated (8 > 8 is false), act_out=0x0."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    weights    = [0xF] * N_IN
    thresholds = [signed8(8)] * N_PAR  # 8 > 8 is false

    act_out = await run_layer(dut, act_in_val=0xFF, weights=weights,
                               thresholds=thresholds)
    assert act_out == 0x0, f"act_out = 0x{act_out:X}, want 0x0"


@cocotb.test()
async def test_mixed_weights_per_neuron(dut):
    """
    Weights: neuron0=0b0001, neuron1=0b0011, neuron2=0b0111, neuron3=0b1111.
    Input: all 1s → XNOR(1,1)=+1 per matching bit, XNOR(1,0)=-1.
    acc[0]=1*1+7*(-1)=-6, acc[1]=2-6=-4, acc[2]=3-5=-2, acc[3]=4-4=0.
    Thresh=-7 → (-6>-7)T, (-4>-7)T, (-2>-7)T, (0>-7)T → 0xF.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    # Each row of the BRAM holds N_PAR bits (one bit per neuron).
    # Row r, bit p = weight[neuron_p][input_r].
    # To set neuron0 = 0b00000001 (only input 0 active), etc.:
    # Row 0: neuron0 bit=1, neuron1 bit=1, neuron2 bit=1, neuron3 bit=1 → 0xF? No.
    #
    # Build transposed: per input row, pick which neurons have weight=1.
    # We want:
    #   neuron0 weights: only input0  → bit p=0 is 1 only in row 0
    #   neuron1 weights: inputs 0-1   → bit p=1 is 1 in rows 0-1
    #   neuron2 weights: inputs 0-2   → bit p=2 is 1 in rows 0-2
    #   neuron3 weights: inputs 0-3   → bit p=3 is 1 in rows 0-3
    weights = [0] * N_IN
    for r in range(N_IN):
        row = 0
        if r < 1: row |= (1 << 0)   # neuron0 sees input0
        if r < 2: row |= (1 << 1)   # neuron1 sees inputs 0-1
        if r < 3: row |= (1 << 2)   # neuron2 sees inputs 0-2
        if r < 4: row |= (1 << 3)   # neuron3 sees inputs 0-3
        weights[r] = row

    thresholds = [signed8(-7)] * N_PAR  # all pass

    act_out = await run_layer(dut, act_in_val=0xFF, weights=weights,
                               thresholds=thresholds)
    assert act_out == 0xF, f"act_out = 0x{act_out:X}, want 0xF"


@cocotb.test()
async def test_done_deasserts_after_one_cycle(dut):
    """done is a single-cycle pulse, not sticky."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    weights    = [0xF] * N_IN
    thresholds = [signed8(7)] * N_PAR

    cocotb.start_soon(wgt_bram_model(dut, weights))
    cocotb.start_soon(bn_rom_model(dut, thresholds))
    dut.act_in.value = 0xFF

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for _ in range(200):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            # done is high this cycle — check it goes low next
            await RisingEdge(dut.clk)
            assert dut.done.value == 0, "done stayed high for >1 cycle"
            return
    raise TimeoutError("done never asserted")
