"""
Cocotb unit tests for acc_bank.
Built with N_PAR=4, ACC_WIDTH=8 so expected values are easy to compute.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles

CLK_NS = 10
N_PAR = 4
ACC_WIDTH = 8


def get_acc(dut, idx):
    """Extract signed accumulator value at index idx from acc_flat."""
    raw = dut.acc_flat.value.integer
    mask = (1 << ACC_WIDTH) - 1
    val = (raw >> (idx * ACC_WIDTH)) & mask
    if val >= (1 << (ACC_WIDTH - 1)):
        val -= (1 << ACC_WIDTH)
    return val


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.clr.value = 0
    dut.update.value = 0
    dut.inp_val.value = 0
    dut.inp_binary.value = 0
    dut.wgt.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_reset_zeros(dut):
    """All accumulators start at 0 after reset."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    for i in range(N_PAR):
        assert get_acc(dut, i) == 0, f"acc[{i}] = {get_acc(dut, i)}, want 0"


@cocotb.test()
async def test_clr_zeros(dut):
    """clr resets all accumulators even after updates."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 0
    dut.inp_val.value = 10
    dut.wgt.value = 0xF  # all weights = 1
    dut.update.value = 1
    await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    dut.clr.value = 1
    await RisingEdge(dut.clk)
    dut.clr.value = 0
    await RisingEdge(dut.clk)
    for i in range(N_PAR):
        assert get_acc(dut, i) == 0, f"acc[{i}] = {get_acc(dut, i)}, want 0 after clr"


@cocotb.test()
async def test_clr_overrides_update(dut):
    """clr takes priority over update in the same cycle."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 0
    dut.inp_val.value = 5
    dut.wgt.value = 0xF
    dut.clr.value = 1
    dut.update.value = 1
    await RisingEdge(dut.clk)
    dut.clr.value = 0
    dut.update.value = 0
    await RisingEdge(dut.clk)
    for i in range(N_PAR):
        assert get_acc(dut, i) == 0, f"acc[{i}] = {get_acc(dut, i)}, want 0 (clr wins)"


@cocotb.test()
async def test_fc1_mixed_weights(dut):
    """FC1 mode: wgt=1 → +inp_val, wgt=0 → -inp_val."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 0
    dut.inp_val.value = 5
    dut.wgt.value = 0b1010   # bit0=0, bit1=1, bit2=0, bit3=1
    dut.update.value = 1
    await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    assert get_acc(dut, 0) == -5
    assert get_acc(dut, 1) ==  5
    assert get_acc(dut, 2) == -5
    assert get_acc(dut, 3) ==  5


@cocotb.test()
async def test_fc1_accumulate(dut):
    """Multiple FC1 updates accumulate correctly."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 0
    dut.wgt.value = 0xF   # all weights = 1
    dut.update.value = 1
    for v in [3, 7, 2]:
        dut.inp_val.value = v
        await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    for i in range(N_PAR):
        assert get_acc(dut, i) == 12, f"acc[{i}] = {get_acc(dut, i)}, want 12"


@cocotb.test()
async def test_fc2_xnor_inp1(dut):
    """FC2/FC3 mode: XNOR(1, wgt) with mixed weights."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 1
    dut.inp_val.value = 1    # inp_bit = 1
    dut.wgt.value = 0b1100   # bit0=0, bit1=0, bit2=1, bit3=1
    # XNOR(1,0)=0→-1, XNOR(1,0)=0→-1, XNOR(1,1)=1→+1, XNOR(1,1)=1→+1
    dut.update.value = 1
    await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    assert get_acc(dut, 0) == -1
    assert get_acc(dut, 1) == -1
    assert get_acc(dut, 2) ==  1
    assert get_acc(dut, 3) ==  1


@cocotb.test()
async def test_fc2_xnor_inp0(dut):
    """FC2/FC3 mode: XNOR(0, wgt) flips the signs."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 1
    dut.inp_val.value = 0    # inp_bit = 0
    dut.wgt.value = 0b1100
    # XNOR(0,0)=1→+1, XNOR(0,0)=1→+1, XNOR(0,1)=0→-1, XNOR(0,1)=0→-1
    dut.update.value = 1
    await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    assert get_acc(dut, 0) ==  1
    assert get_acc(dut, 1) ==  1
    assert get_acc(dut, 2) == -1
    assert get_acc(dut, 3) == -1


@cocotb.test()
async def test_fc2_sequence(dut):
    """FC2 mode sequence: alternating 0/1 inputs, all weights=1."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)
    dut.inp_binary.value = 1
    dut.wgt.value = 0xF   # all weights = 1
    dut.update.value = 1
    # 3 ones (each → +1), 1 zero (→ -1): expected acc = 3-1 = 2
    for bit in [1, 1, 1, 0]:
        dut.inp_val.value = bit
        await RisingEdge(dut.clk)
    dut.update.value = 0
    await RisingEdge(dut.clk)
    for i in range(N_PAR):
        assert get_acc(dut, i) == 2, f"acc[{i}] = {get_acc(dut, i)}, want 2"
