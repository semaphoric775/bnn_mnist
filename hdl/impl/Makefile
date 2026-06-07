# Synthesis + PnR flow for Tang Nano 9K (GW1NR-9 C6/I5)
# Run from project root: make -f hdl/impl/Makefile
#
# Targets:
#   syn   – Yosys synthesis → JSON netlist
#   pnr   – nextpnr-himbaechel place-and-route → packed JSON
#   pack  – gowin_pack → bitstream (.fs)
#   all   – syn + pnr + pack
#   prog  – flash bitstream via openFPGALoader
#   clean – remove build outputs

SHELL    := /bin/bash
OSS_CAD  := $(HOME)/Documents/projects/oss-cad-suite
TOOLS    := source $(OSS_CAD)/environment &&

DEVICE   := GW1NR-LV9QN88PC6/I5
CHIPDB   := $(OSS_CAD)/share/nextpnr/himbaechel/gowin/chipdb-GW1N-9C.bin
HIMBAECHEL_OPTS := -o family=GW1N-9C
TOP      := tang_nano_9k_top
OUTDIR   := hdl/impl/build

SRCS     := hdl/impl/pll.v \
            hdl/impl/tang_nano_9k_top.v \
            hdl/src/bnn_top.v \
            hdl/src/fc_layer.v \
            hdl/src/acc_bank.v \
            hdl/src/bn_thresh_rom.v \
            hdl/src/img_buf.v \
            hdl/src/weight_bram.v

.PHONY: all syn pnr pack prog clean

all: pack

$(OUTDIR):
	mkdir -p $(OUTDIR)

# ── Synthesis ────────────────────────────────────────────────────────────────
syn: $(OUTDIR)/$(TOP).json

$(OUTDIR)/$(TOP).json: $(SRCS) | $(OUTDIR)
	$(TOOLS) yosys -p " \
	  read_verilog $(SRCS); \
	  synth_gowin -top $(TOP) -json $@ \
	" 2>&1 | tee $(OUTDIR)/syn.log

# ── Place and Route ───────────────────────────────────────────────────────────
pnr: $(OUTDIR)/$(TOP)_routed.json

$(OUTDIR)/$(TOP)_routed.json: $(OUTDIR)/$(TOP).json hdl/impl/tang_nano_9k.cst
	$(TOOLS) nextpnr-himbaechel \
	  --device "$(DEVICE)" \
	  --chipdb $(CHIPDB) \
	  --json $(OUTDIR)/$(TOP).json \
	  --write $@ \
	  --freq 67 \
	  $(HIMBAECHEL_OPTS) \
	  -o cst=hdl/impl/tang_nano_9k.cst \
	  2>&1 | tee $(OUTDIR)/pnr.log

# ── Pack Bitstream ────────────────────────────────────────────────────────────
pack: $(OUTDIR)/$(TOP).fs

$(OUTDIR)/$(TOP).fs: $(OUTDIR)/$(TOP)_routed.json
	$(TOOLS) gowin_pack \
	  -d "$(DEVICE)" \
	  -o $@ \
	  $(OUTDIR)/$(TOP)_routed.json \
	  2>&1 | tee $(OUTDIR)/pack.log

# ── Program ───────────────────────────────────────────────────────────────────
prog: $(OUTDIR)/$(TOP).fs
	$(TOOLS) openFPGALoader -b tangnano9k $<

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	rm -rf $(OUTDIR)
