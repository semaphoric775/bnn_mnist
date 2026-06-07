"""
Cocotb integration test for bnn_top against golden reference vectors.

For each digit 0-9:
  - Load image pixels via img_wr_* interface
  - Assert start; wait for done
  - Compare logit[0..9] to golden logit_i.hex
  - Verify pred_class matches pred_i.txt

All golden files are in hdl/test/golden/ relative to the project root.

Timing note: done is combinatorial ((top_state==TS_FC3) && fc3_done).
fc3_done and acc_raw_flat are updated at the same clock edge (S_BN of FC3).
After that edge cocotb sees done=1 and logits are valid.
pred_class is registered one cycle later (bnn_top FSM sees fc3_done=1 and
latches argmax). We therefore wait one extra cycle after done before sampling.
"""

from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles

CLK_NS   = 10
GOLDEN   = Path(__file__).resolve().parent / "golden"
N_DIGITS = 10
# Worst-case cycle budget: 20*(786+2) + 20*(322+2) + 1*(322+2) + overhead
TIMEOUT  = 28000


def read_image(digit: int) -> list[int]:
    """Return 784 uint8 pixel values."""
    lines = (GOLDEN / f"img_{digit}.hex").read_text().splitlines()
    return [int(x, 16) for x in lines]


def read_act(digit: int, layer: int) -> int:
    """Return 320-bit integer from act{layer}_{digit}.hex (LSB = bit 0)."""
    return int((GOLDEN / f"act{layer}_{digit}.hex").read_text().strip(), 16)


def read_logits(digit: int) -> list[int]:
    """Return 10 signed 18-bit logits."""
    lines = (GOLDEN / f"logit_{digit}.hex").read_text().splitlines()
    vals = []
    for line in lines:
        v = int(line, 16)
        if v >= (1 << 17):   # sign-extend 18-bit
            v -= (1 << 18)
        vals.append(v)
    return vals


def read_pred(digit: int) -> int:
    return int((GOLDEN / f"pred_{digit}.txt").read_text().strip())


def get_logit(dut, idx: int) -> int:
    """Read signed 18-bit logit from DUT output bus."""
    sig = getattr(dut, f"logit_{idx}")
    v = sig.value.to_unsigned()
    if v >= (1 << 17):
        v -= (1 << 18)
    return v


async def load_image(dut, pixels: list[int]):
    """Write 784 pixels into img_buf via the write interface."""
    for addr, px in enumerate(pixels):
        dut.img_wr_en.value   = 1
        dut.img_wr_addr.value = addr
        dut.img_wr_data.value = px
        await RisingEdge(dut.clk)
    dut.img_wr_en.value = 0


async def run_inference(dut) -> int:
    """Pulse start, wait for done, then wait one extra cycle for pred_class."""
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for cyc in range(TIMEOUT):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            # done fires when acc_raw_flat (logits) are valid.
            # pred_class is registered one cycle later.
            await RisingEdge(dut.clk)
            return cyc + 1
    raise TimeoutError(f"bnn_top did not assert done within {TIMEOUT} cycles")


async def reset_dut(dut):
    dut.rst_n.value       = 0
    dut.img_wr_en.value   = 0
    dut.img_wr_addr.value = 0
    dut.img_wr_data.value = 0
    dut.start.value       = 0
    await ClockCycles(dut.clk, 4)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)


@cocotb.test()
async def test_inference_all_digits(dut):
    """Run all 10 golden images through bnn_top; check logits and pred_class."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    failures = []

    for digit in range(N_DIGITS):
        pixels      = read_image(digit)
        gold_logits = read_logits(digit)
        gold_pred   = read_pred(digit)
        gold_act1   = read_act(digit, 1)
        gold_act2   = read_act(digit, 2)

        await load_image(dut, pixels)
        cyc = await run_inference(dut)

        # After run_inference: pred_class is valid (one cycle after done).
        # Logits (acc_raw_flat) are also still valid.
        hw_pred   = dut.pred_class.value.to_unsigned()
        hw_logits = [get_logit(dut, i) for i in range(10)]
        hw_act1   = dut.act1.value.to_unsigned()
        hw_act2   = dut.act2.value.to_unsigned()

        # Check intermediate activations first to help isolate failures.
        if hw_act1 != gold_act1:
            failures.append(
                f"digit {digit} act1: hw=0x{hw_act1:080x} != golden=0x{gold_act1:080x}"
            )
        if hw_act2 != gold_act2:
            failures.append(
                f"digit {digit} act2: hw=0x{hw_act2:080x} != golden=0x{gold_act2:080x}"
            )
        if hw_pred != gold_pred:
            failures.append(
                f"digit {digit}: pred {hw_pred} != golden {gold_pred}"
            )
        for i, (hw, gld) in enumerate(zip(hw_logits, gold_logits)):
            if hw != gld:
                failures.append(
                    f"digit {digit} logit[{i}]: hw={hw} != golden={gld}"
                )

        cocotb.log.info(
            f"digit {digit}: pred={hw_pred} (golden={gold_pred}), "
            f"done in {cyc} cycles, "
            f"act1_ok={hw_act1 == gold_act1}, act2_ok={hw_act2 == gold_act2}"
        )

        # Return to idle before next image
        await ClockCycles(dut.clk, 4)

    assert not failures, "Golden mismatches:\n" + "\n".join(failures)


@cocotb.test()
async def test_done_is_single_pulse(dut):
    """done is deasserted the cycle after it fires."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    pixels = read_image(0)
    await load_image(dut, pixels)

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for _ in range(TIMEOUT):
        await RisingEdge(dut.clk)
        if dut.done.value == 1:
            await RisingEdge(dut.clk)
            assert dut.done.value == 0, "done stayed high for >1 cycle"
            return
    raise TimeoutError("done never asserted")


@cocotb.test()
async def test_restart_after_done(dut):
    """Second inference on same image gives same prediction."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
    await reset_dut(dut)

    pixels    = read_image(0)
    gold_pred = read_pred(0)

    await load_image(dut, pixels)
    await run_inference(dut)
    pred1 = dut.pred_class.value.to_unsigned()

    await ClockCycles(dut.clk, 4)

    await run_inference(dut)
    pred2 = dut.pred_class.value.to_unsigned()

    assert pred1 == gold_pred, f"first run: pred {pred1} != {gold_pred}"
    assert pred2 == gold_pred, f"second run: pred {pred2} != {gold_pred}"
