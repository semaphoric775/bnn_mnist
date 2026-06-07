"""
Debug testbench for bnn_top FC2 investigation.

Runs digit 0 and compares intermediate state against Python golden model:
  - act1 bit-by-bit
  - FC2 BN thresholds at S_BN (via internal DUT signals)
  - FC2 accumulator at S_BN for each group
  - act2 bit-by-bit with per-neuron detail on mismatches
"""

from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles

CLK_NS   = 10
GOLDEN   = Path("hdl/test/golden")
MEM_DIR  = Path("hdl/src/mem")
N_PAR    = 16
N_OUT    = 320
ACC_BITS = 18

S_CLR   = 1
S_ACCUM = 2
S_BN    = 3


# ── Python model helpers ───────────────────────────────────────────────────────

def read_image(digit):
    return [int(x, 16) for x in (GOLDEN / f"img_{digit}.hex").read_text().splitlines()]


def read_act_bits(digit, layer):
    val = int((GOLDEN / f"act{layer}_{digit}.hex").read_text().strip(), 16)
    return [(val >> i) & 1 for i in range(N_OUT)]


def load_mem_weights(prefix, n_groups, n_in, n_par):
    """Return w[n_out][n_in] binary."""
    groups = []
    for g in range(n_groups):
        lines = (MEM_DIR / f"{prefix}_g{g}.mem").read_text().splitlines()
        rows = [[(int(l, 16) >> j) & 1 for j in range(n_par)] for l in lines]
        groups.append(rows)
    w = []
    for g in range(n_groups):
        for j in range(n_par):
            w.append([groups[g][i][j] for i in range(n_in)])
    return w


def load_bn_thresh():
    lines = (MEM_DIR / "bn_thresh.mem").read_text().splitlines()
    out = []
    for l in lines:
        v = int(l, 16)
        if v >= (1 << (ACC_BITS - 1)):
            v -= (1 << ACC_BITS)
        out.append(v)
    return out


def signed18(v):
    if v >= (1 << 17):
        return v - (1 << 18)
    return v


def compute_fc2(act1_bits, w2, thresh2):
    acc = []
    for n in range(N_OUT):
        s = sum((act1_bits[i] * 2 - 1) * (w2[n][i] * 2 - 1) for i in range(N_OUT))
        acc.append(s)
    act2 = [1 if acc[n] > thresh2[n] else 0 for n in range(N_OUT)]
    return acc, act2


# ── DUT signal discovery ───────────────────────────────────────────────────────

def list_dut_attrs(obj, prefix="", depth=2):
    """Recursively list DUT attribute names for discovery."""
    if depth == 0:
        return []
    names = []
    try:
        for name in dir(obj):
            if name.startswith("_"):
                continue
            names.append(f"{prefix}.{name}" if prefix else name)
            if depth > 1:
                try:
                    child = getattr(obj, name)
                    names.extend(list_dut_attrs(child, f"{prefix}.{name}" if prefix else name, depth - 1))
                except Exception:
                    pass
    except Exception:
        pass
    return names


def safe_int(sig, default=None):
    """Read a DUT signal as an integer, handling X/Z gracefully."""
    try:
        v = sig.value
        # cocotb 2.x: LogicArray for multi-bit, Logic for 1-bit
        if hasattr(v, 'integer'):
            return v.integer
        elif hasattr(v, 'to_unsigned'):
            return v.to_unsigned()
        else:
            return int(v)
    except Exception:
        return default


def try_read_signal(obj, *names):
    """Try reading a signal by several candidate names; return (name, value) or None."""
    for name in names:
        try:
            sig = obj
            for part in name.split("."):
                sig = getattr(sig, part)
            v = safe_int(sig)
            if v is not None:
                return name, signed18(v)
        except Exception:
            pass
    return None


# ── testbench ─────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_fc2_debug(dut):
    """Detailed FC2 debug for digit 0."""
    cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())

    dut.rst_n.value = 0
    dut.img_wr_en.value = 0
    dut.img_wr_addr.value = 0
    dut.img_wr_data.value = 0
    dut.start.value = 0
    await ClockCycles(dut.clk, 4)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)

    digit = 0
    pixels    = read_image(digit)
    gold_act1 = read_act_bits(digit, 1)
    gold_act2 = read_act_bits(digit, 2)
    w2        = load_mem_weights("fc2", 20, N_OUT, N_PAR)
    bn_thresh = load_bn_thresh()
    thresh2   = bn_thresh[320:]

    exp_acc2, exp_act2 = compute_fc2(gold_act1, w2, thresh2)
    assert exp_act2 == gold_act2, "Golden sanity check failed"

    # ── load image ────────────────────────────────────────────────────────────
    for addr, px in enumerate(pixels):
        dut.img_wr_en.value   = 1
        dut.img_wr_addr.value = addr
        dut.img_wr_data.value = px
        await RisingEdge(dut.clk)
    dut.img_wr_en.value = 0

    # ── discover DUT FC2 signal names (first pass, before start) ─────────────
    cocotb.log.info("Discovering u_fc2 sub-signals...")
    fc2 = dut.u_fc2
    fc2_attrs = []
    try:
        fc2_attrs = [a for a in dir(fc2) if not a.startswith("_")]
        cocotb.log.info(f"u_fc2 attrs: {fc2_attrs[:40]}")
    except Exception as e:
        cocotb.log.warning(f"Cannot list u_fc2 attrs: {e}")

    # ── start inference; monitor FC2 S_BN ────────────────────────────────────
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    fc2_bn_data     = {}   # group → {acc: [...], thresh: [...]}
    fc2_accum_log   = {}   # group → [(inp_cnt, act_bit_r, exp_bit, wgt_lsb), ...]
    done_seen       = False
    last_fc2_state  = -1

    for cyc in range(32000):
        await RisingEdge(dut.clk)

        cur_state = safe_int(dut.u_fc2.state, -1)
        cur_grp   = safe_int(dut.u_fc2.grp, -1)

        # Capture ALL ACCUM cycles for group 0 only (to find first divergence)
        if cur_state == S_ACCUM and cur_grp == 0:
            cur_inp   = safe_int(dut.u_fc2.inp_cnt, -1)
            if cur_inp is not None and 0 <= cur_inp < N_OUT:
                bit_r    = safe_int(dut.u_fc2.act_bit_r)
                exp_bit  = gold_act1[cur_inp] if cur_inp < N_OUT else None
                wgt_addr = safe_int(dut.u_fc2.wgt_addr)
                wgt_data = safe_int(dut.u_fc2.wgt_data)
                if 0 not in fc2_accum_log:
                    fc2_accum_log[0] = []
                fc2_accum_log[0].append((cur_inp, bit_r, exp_bit, wgt_addr, wgt_data))

        # Capture only first 4 cycles for other groups
        elif cur_state == S_ACCUM and cur_grp > 0:
            cur_inp = safe_int(dut.u_fc2.inp_cnt, -1)
            if cur_inp is not None and 0 <= cur_inp < 4:
                bit_r    = safe_int(dut.u_fc2.act_bit_r)
                exp_bit  = gold_act1[cur_inp] if cur_inp < N_OUT else None
                wgt_addr = safe_int(dut.u_fc2.wgt_addr)
                wgt_data = safe_int(dut.u_fc2.wgt_data)
                if cur_grp not in fc2_accum_log:
                    fc2_accum_log[cur_grp] = []
                fc2_accum_log[cur_grp].append((cur_inp, bit_r, exp_bit, wgt_addr, wgt_data))

        # At S_BN entry: capture ab_acc_flat and thresh_r
        if cur_state == S_BN and last_fc2_state != S_BN:
            g = cur_grp

            acc_flat_raw = safe_int(dut.u_fc2.ab_acc_flat, 0)
            hw_accs = []
            for p in range(N_PAR):
                raw = (acc_flat_raw >> (p * ACC_BITS)) & ((1 << ACC_BITS) - 1)
                hw_accs.append(signed18(raw))

            # Read thresh_r as a packed array or individual elements
            hw_thresh = []
            thresh_raw = safe_int(dut.u_fc2.thresh_r, None)
            if thresh_raw is not None:
                # packed: thresh_r[0] in LSBs
                for p in range(N_PAR):
                    raw = (thresh_raw >> (p * ACC_BITS)) & ((1 << ACC_BITS) - 1)
                    hw_thresh.append(signed18(raw))
            else:
                hw_thresh = [None] * N_PAR

            fc2_bn_data[g] = {"acc": hw_accs, "thresh": hw_thresh}

            exp_base = g * N_PAR
            acc_errs = sum(1 for p in range(N_PAR) if hw_accs[p] != exp_acc2[exp_base + p])
            thresh_errs = sum(1 for p in range(N_PAR)
                              if hw_thresh[p] is not None and hw_thresh[p] != thresh2[exp_base + p])
            cocotb.log.info(
                f"FC2 S_BN group {g}:"
                f" acc_errs={acc_errs}/16  thresh_errs={thresh_errs}/16"
                f"\n  acc[0..7]   hw={hw_accs[:8]}"
                f"\n              exp={exp_acc2[exp_base:exp_base+8]}"
                f"\n  thresh[0..3] hw={hw_thresh[:4]}  exp={thresh2[exp_base:exp_base+4]}"
            )

        last_fc2_state = cur_state

        if dut.done.value == 1:
            await RisingEdge(dut.clk)
            done_seen = True
            break

    assert done_seen, "Timed out"

    # ── compare act1 ──────────────────────────────────────────────────────────
    act1_int  = dut.act1.value.to_unsigned()
    hw_act1   = [(act1_int >> i) & 1 for i in range(N_OUT)]
    act1_diffs = [i for i in range(N_OUT) if hw_act1[i] != gold_act1[i]]
    cocotb.log.info(f"act1: {len(act1_diffs)} bit errors (should be 0)")

    # ── compare act2 ──────────────────────────────────────────────────────────
    act2_int   = dut.act2.value.to_unsigned()
    hw_act2    = [(act2_int >> i) & 1 for i in range(N_OUT)]
    act2_diffs = [n for n in range(N_OUT) if hw_act2[n] != gold_act2[n]]
    cocotb.log.info(f"act2: {len(act2_diffs)} bit errors")

    # Group by FC2 group
    by_group = {g: [] for g in range(20)}
    for n in act2_diffs:
        by_group[n // N_PAR].append(n)
    for g in range(20):
        errs = by_group[g]
        cocotb.log.info(f"  group {g}: {len(errs)}/16 wrong  {errs[:8]}")

    # Per-neuron detail for first 8 wrong neurons
    cocotb.log.info("First 8 wrong neurons (acc/thresh diagnostic):")
    for n in act2_diffs[:8]:
        ea = exp_acc2[n]
        et = thresh2[n]
        cocotb.log.info(
            f"  n={n:3d} grp={n//N_PAR} p={n%N_PAR:2d}:"
            f" hw={hw_act2[n]} golden={gold_act2[n]}"
            f"  exp_acc={ea:5d} thresh={et:4d}"
            f" exp_out={1 if ea>et else 0}"
        )

    # ── act_bit_r vs expected act1 bits, and wgt_data vs expected weights ────────
    # w2[n][k] = weight for output neuron n, input k.
    # At S_ACCUM[k] (inp_cnt=k post-NBA), the BRAM should present mem[k],
    # i.e. wgt_data bit p = w2[g*N_PAR + p][k].
    cocotb.log.info("FC2 ACCUM alignment — group 0 (all 320 cycles):")
    g0 = fc2_accum_log.get(0, [])
    act_errors  = [(inp, bit_r, exp) for inp, bit_r, exp, wa, wd in g0 if bit_r != exp]
    # At inp_cnt k (post-NBA), wgt_data should be the row for inp index k
    wgt_errors  = []
    for inp, bit_r, exp, wa, wd in g0:
        if wd is None:
            continue
        exp_row = sum(w2[0 * N_PAR + p][inp] << p for p in range(N_PAR))
        if wd != exp_row:
            wgt_errors.append((inp, wa, wd, exp_row))
    cocotb.log.info(
        f"  act_bit_r errors: {len(act_errors)}/{len(g0)}"
        f"  wgt_data errors: {len(wgt_errors)}/{len(g0)}"
    )
    if act_errors:
        cocotb.log.info(f"  First act_bit_r error: inp_cnt={act_errors[0][0]} hw={act_errors[0][1]} exp={act_errors[0][2]}")
    if wgt_errors:
        first = wgt_errors[0]
        cocotb.log.info(
            f"  First wgt_data error: inp_cnt={first[0]} wgt_addr={first[1]}"
            f" hw=0x{first[2]:016x} exp=0x{first[3]:016x}"
        )
        # Show first 8 wgt errors
        for inp, wa, wd, ew in wgt_errors[:8]:
            cocotb.log.info(f"    inp={inp} addr={wa} hw=0x{wd:016x} exp=0x{ew:016x}")
    # Show first 4 cycles raw for sanity
    cocotb.log.info("  First 4 cycles (inp_cnt, act_bit_r, exp_bit, wgt_addr, wgt_data):")
    for inp, bit_r, exp, wa, wd in g0[:4]:
        wdh = f"0x{wd:016x}" if wd is not None else "None"
        exp_row = sum(w2[p][inp] << p for p in range(N_PAR))
        cocotb.log.info(f"    inp={inp} bit_r={bit_r}(exp={exp}) wgt_addr={wa} wgt_data={wdh}(exp=0x{exp_row:016x})")

    cocotb.log.info("FC2 ACCUM alignment — groups 1-4 (first 4 cycles):")
    for g in range(1, 20):
        samples = fc2_accum_log.get(g, [])
        cocotb.log.info(f"  group {g}: {len(samples)} samples")
        for inp, bit_r, exp, wa, wd in samples[:4]:
            wdh = f"0x{wd:016x}" if wd is not None else "None"
            cocotb.log.info(f"    inp={inp} bit_r={bit_r}(exp={exp}) wgt_addr={wa} wgt_data={wdh}")

    # ── if thresh/acc accessible: compare per-group ───────────────────────────
    if any(fc2_bn_data.get(g, {}).get("thresh", [None])[0] is not None for g in range(20)):
        for g in range(20):
            if g not in fc2_bn_data:
                continue
            hw_t = fc2_bn_data[g]["thresh"]
            hw_a = fc2_bn_data[g]["acc"]
            exp_t = thresh2[g * N_PAR : (g + 1) * N_PAR]
            exp_a = exp_acc2[g * N_PAR : (g + 1) * N_PAR]

            thresh_errs = [p for p in range(N_PAR) if hw_t[p] != exp_t[p]]
            acc_errs    = [p for p in range(N_PAR) if hw_a[p] != exp_a[p]]
            cocotb.log.info(
                f"  FC2 grp {g}: thresh_errs={len(thresh_errs)}/16  acc_errs={len(acc_errs)}/16"
            )
            for p in thresh_errs[:4]:
                cocotb.log.info(f"    thresh[{p}]: hw={hw_t[p]} exp={exp_t[p]}")
            for p in acc_errs[:4]:
                cocotb.log.info(f"    acc[{p}]: hw={hw_a[p]} exp={exp_a[p]}")
    else:
        cocotb.log.info("(thresh/acc DUT signals not accessible — trying direct signal dump)")
        # Dump all u_fc2 attributes to find the right names
        try:
            attrs = [a for a in dir(dut.u_fc2) if "thresh" in a.lower() or "acc" in a.lower()]
            cocotb.log.info(f"u_fc2 thresh/acc-related attrs: {attrs}")
        except Exception as e:
            cocotb.log.warning(f"Could not enumerate u_fc2 attrs: {e}")

    assert len(act2_diffs) == 0, f"act2 has {len(act2_diffs)} wrong bits"
