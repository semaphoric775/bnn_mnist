"""
Pytest runners for the BNN-MNIST HDL testbenches.
Run from the project root:
    uv run pytest hdl/test/test_sim.py -v

Simulator: icarus (override with SIM=verilator etc).
work_dir / build_dir kept separate so mem file relative paths resolve from ROOT.
"""

import os
from pathlib import Path
from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parents[2]
SRC  = ROOT / "hdl" / "src"
TB   = ROOT / "hdl" / "test"


def _runner(build_subdir: str, sources: list, toplevel: str,
            parameters: dict | None = None):
    build_dir = ROOT / "sim_build" / build_subdir
    sim = os.environ.get("SIM", "verilator")
    runner = get_runner(sim)
    runner.build(
        sources=sources,
        hdl_toplevel=toplevel,
        parameters=parameters or {},
        build_dir=build_dir,
        timescale=("1ns", "1ps"),
        always=True,
    )
    return runner, build_dir


# ── acc_bank ──────────────────────────────────────────────────────────────────

def test_acc_bank():
    runner, build_dir = _runner(
        build_subdir="acc_bank",
        sources=[SRC / "acc_bank.v"],
        toplevel="acc_bank",
        parameters={"N_PAR": 4, "ACC_WIDTH": 8},
    )
    runner.test(
        hdl_toplevel="acc_bank",
        test_module="tb_acc_bank",
        build_dir=build_dir,
        test_dir=TB,
    )


# ── fc_layer (tiny synthetic: N_IN=8, N_OUT=4, N_PAR=4) ──────────────────────

def test_fc_layer():
    runner, build_dir = _runner(
        build_subdir="fc_layer",
        sources=[SRC / "acc_bank.v", SRC / "fc_layer.v"],
        toplevel="fc_layer",
        parameters={
            "N_IN":      8,
            "N_OUT":     4,
            "N_PAR":     4,
            "IN_WIDTH":  1,
            "ACC_WIDTH": 8,
            "BN_OFFSET": 0,
            "DO_BN":     1,
        },
    )
    runner.test(
        hdl_toplevel="fc_layer",
        test_module="tb_fc_layer",
        build_dir=build_dir,
        test_dir=TB,
    )


# ── bnn_top debug (FC2 internals) ────────────────────────────────────────────

def test_bnn_debug():
    runner, build_dir = _runner(
        build_subdir="bnn_top",
        sources=[
            SRC / "acc_bank.v",
            SRC / "weight_bram.v",
            SRC / "img_buf.v",
            SRC / "bn_thresh_rom.v",
            SRC / "fc_layer.v",
            SRC / "bnn_top.v",
        ],
        toplevel="bnn_top",
    )
    runner.test(
        hdl_toplevel="bnn_top",
        test_module="tb_bnn_debug",
        build_dir=build_dir,
        test_dir=ROOT,
        extra_env={"PYTHONPATH": str(TB)},
    )


# ── bnn_top (full integration, golden data) ───────────────────────────────────

def test_bnn_top():
    runner, build_dir = _runner(
        build_subdir="bnn_top",
        sources=[
            SRC / "acc_bank.v",
            SRC / "weight_bram.v",
            SRC / "img_buf.v",
            SRC / "bn_thresh_rom.v",
            SRC / "fc_layer.v",
            SRC / "bnn_top.v",
        ],
        toplevel="bnn_top",
    )
    runner.test(
        hdl_toplevel="bnn_top",
        test_module="tb_bnn_top",
        build_dir=build_dir,
        # Run from project root so $readmemh paths (hdl/src/mem/…) resolve correctly.
        # Add TB to PYTHONPATH so cocotb can import tb_bnn_top.
        test_dir=ROOT,
        extra_env={"PYTHONPATH": str(TB)},
    )
