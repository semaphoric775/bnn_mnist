// FC layer engine: sequences one complete fully-connected layer.
//
// Outer loop: neuron groups (0..N_GROUPS-1, N_GROUPS = N_OUT/N_PAR).
// Inner loop: input indices (0..N_IN-1).
//
// Per-group timeline (N_IN+2 cycles):
//   S_CLR  (1 cycle):  clear accumulators; present first weight/image addresses.
//   S_ACCUM (N_IN cycles): stream inputs; update accumulators; load BN thresholds
//                           (if DO_BN=1) into thresh_r during first N_PAR cycles.
//   S_BN   (1 cycle):  compare acc_r[p] > thresh_r[p] → write act_out slice (DO_BN=1)
//                       OR latch acc_raw_flat (DO_BN=0, FC3 only).
//
// After last group: assert done for one cycle then return to IDLE.
//
// BRAM read latency: 1 cycle. S_CLR presents address 0; data arrives at the first
// S_ACCUM cycle when the first accumulate update fires.
//
// ab_clr / ab_update / ab_inp_val are combinatorial wires driven by the current
// state so that clearing occurs in S_CLR itself (not shifted by one cycle) and
// accumulation begins at the very first S_ACCUM cycle with correct input/weight
// alignment.
//
// For FC2/FC3 (IN_WIDTH=1): act_in[k] is pre-registered into act_bit_r one cycle
// early (either in S_CLR for k=0 or in S_ACCUM cycle k-1 for k≥1) so it aligns
// with wgt_data which has 1-cycle BRAM latency from the same address.

module fc_layer #(
    parameter                N_IN      = 784,
    parameter                N_OUT     = 320,
    parameter                N_PAR     = 32,
    parameter                IN_WIDTH  = 8,     // 8 = FC1 pixel, 1 = FC2/FC3 binary
    parameter                ACC_WIDTH = 18,
    parameter                BN_OFFSET = 0,     // base address in bn_thresh_rom
    parameter                DO_BN     = 1      // 0 for FC3 (skip binarization)
) (
    input                              clk,
    input                              rst_n,
    input                              start,
    output reg                         done,

    // Image buffer read port (FC1 only; tie img_data=0 for FC2/FC3)
    output reg [9:0]                   img_addr,
    input  [7:0]                       img_data,

    // Packed binary activation input (FC2/FC3; ignored when IN_WIDTH=8)
    input  [N_IN-1:0]                  act_in,

    // Weight BRAM interface (muxed externally by grp_sel)
    output reg [$clog2(N_IN)-1:0]      wgt_addr,
    output reg [4:0]                   grp_sel,  // up to 32 groups
    input  [N_PAR-1:0]                 wgt_data,

    // BN threshold ROM (used when DO_BN=1)
    output reg [9:0]                   bn_addr,
    input  [ACC_WIDTH-1:0]             bn_thresh,

    // Binary activation output (DO_BN=1)
    output reg [N_OUT-1:0]             act_out,

    // Raw accumulator output (DO_BN=0, FC3)
    output reg [N_PAR*ACC_WIDTH-1:0]   acc_raw_flat
);
    // ---------- derived constants ----------
    localparam N_GROUPS = N_OUT / N_PAR;
    localparam CNT_BITS = 16;   // wide enough for any N_IN

    // Explicit-width localparams for comparisons (avoids implicit 32-bit promotion
    // warnings). Values guaranteed to fit: N_GROUPS <= 20, N_PAR <= 16.
    /* verilator lint_off WIDTHTRUNC */
    localparam [4:0]  N_GRP_W  = N_GROUPS;
    localparam [6:0]  N_PAR_W  = N_PAR;
    localparam [9:0]  N_PAR_10 = N_PAR;   // 10-bit copy for BN address arithmetic
    /* verilator lint_on WIDTHTRUNC */

    // ---------- FSM states ----------
    localparam S_IDLE  = 2'd0;
    localparam S_CLR   = 2'd1;
    localparam S_ACCUM = 2'd2;
    localparam S_BN    = 2'd3;

    reg [1:0]          state;
    reg [CNT_BITS-1:0] inp_cnt;
    reg [4:0]          grp;
    reg [9:0]          grp_bn_base;  // BN_OFFSET + grp * N_PAR, incremented per group

    // ---------- acc_bank combinatorial control ----------
    // Combinatorial wires avoid a 1-cycle pipeline shift: clearing happens in
    // S_CLR itself, accumulation starts at the very first S_ACCUM cycle.
    wire       ab_clr    = (state == S_CLR);
    wire       ab_update = (state == S_ACCUM);
    wire [7:0] ab_inp_val = (IN_WIDTH == 1) ? {7'b0, act_bit_r} : img_data;

    wire [N_PAR*ACC_WIDTH-1:0] ab_acc_flat;

    acc_bank #(.N_PAR(N_PAR), .ACC_WIDTH(ACC_WIDTH)) u_acc (
        .clk        (clk),
        .rst_n      (rst_n),
        .clr        (ab_clr),
        .update     (ab_update),
        .inp_val    (ab_inp_val),
        .inp_binary (IN_WIDTH == 1 ? 1'b1 : 1'b0),
        .wgt        (wgt_data),
        .acc_flat   (ab_acc_flat)
    );

    // ---------- BN threshold registers ----------
    // Loaded from bn_thresh_rom during the first N_PAR cycles of S_ACCUM.
    reg [ACC_WIDTH-1:0] thresh_r [0:N_PAR-1];
    reg [6:0]           thresh_cnt;  // 7 bits covers N_PAR up to 64

    // ---------- activation bit register (FC2/FC3 alignment) ----------
    // act_bit_r holds act_in[k] one cycle before it is consumed by ab_inp_val,
    // matching the 1-cycle BRAM latency of wgt_data.  S_CLR pre-registers
    // act_in[0]; each S_ACCUM cycle pre-registers the next index.
    reg act_bit_r;

    // ---------- loop variables ----------
    integer i;
    integer act_base_i;  // 32-bit for safe act_out indexing in S_BN

    // ---------- main FSM ----------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            grp        <= 5'b0;
            inp_cnt    <= {CNT_BITS{1'b0}};
            thresh_cnt  <= 7'b0;
            grp_sel     <= 5'b0;
            wgt_addr    <= 0;
            img_addr    <= 10'b0;
            bn_addr     <= 10'b0;
            grp_bn_base <= BN_OFFSET[9:0];
            act_bit_r   <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)

                S_IDLE: begin
                    if (start) begin
                        grp         <= 5'b0;
                        inp_cnt     <= {CNT_BITS{1'b0}};
                        thresh_cnt  <= 7'b0;
                        grp_sel     <= 5'b0;
                        grp_bn_base <= BN_OFFSET[9:0];
                        bn_addr     <= BN_OFFSET[9:0];
                        state       <= S_CLR;
                    end
                end

                S_CLR: begin
                    // ab_clr wire is 1 here: acc_bank clears this cycle.
                    // S_BN pre-loaded addr=0; the BRAM captures it at the S_CLR posedge
                    // and presents mem[0] at S_ACCUM[0].  Advancing to 1 here means the
                    // BRAM sees addr=1 at the S_ACCUM[0] posedge, so mem[1] arrives one
                    // cycle later at S_ACCUM[1], keeping wgt_data aligned for all k.
                    wgt_addr   <= 1;
                    img_addr   <= 10'd1;
                    inp_cnt    <= {CNT_BITS{1'b0}};
                    thresh_cnt <= 7'b0;

                    if (DO_BN)
                        bn_addr <= grp_bn_base + 10'b1;

                    if (IN_WIDTH == 1)
                        act_bit_r <= act_in[0];

                    state <= S_ACCUM;
                end

                S_ACCUM: begin
                    // ab_update wire is 1 here: acc_bank accumulates this cycle.
                    // ab_inp_val wire reads act_bit_r (pre-registered from previous
                    // cycle) or img_data (1-cycle BRAM latency) — both correct.
                    wgt_addr <= wgt_addr + 1'b1;
                    img_addr <= img_addr + 10'b1;
                    inp_cnt  <= inp_cnt  + {{(CNT_BITS-1){1'b0}}, 1'b1};

                    // Capture incoming BN threshold (data is 1 cycle behind bn_addr).
                    // bn_addr is pre-advanced: S_CLR presents grp_bn_base+1 so that
                    // thresh[grp_bn_base+0] arrives at ACCUM[0], thresh[grp_bn_base+1]
                    // at ACCUM[1], etc. Each ACCUM[k] advances bn_addr to grp_bn_base+k+2,
                    // except the last (k=N_PAR_W-1) which must leave bn_addr at
                    // grp_bn_base+N_PAR (=grp_bn_base of the next group) for the
                    // coincidence that makes thresh_r[0] correct across groups.
                    if (DO_BN && thresh_cnt < N_PAR_W) begin
                        /* verilator lint_off WIDTHTRUNC */
                        thresh_r[thresh_cnt] <= bn_thresh;
                        /* verilator lint_on WIDTHTRUNC */
                        thresh_cnt <= thresh_cnt + 7'b1;
                        if (thresh_cnt < N_PAR_W - 7'b1)
                            bn_addr <= grp_bn_base + {3'b0, thresh_cnt} + 10'd2;
                    end

                    // Pre-register act_in[k+1] so it's ready when inp_cnt=k+1.
                    /* verilator lint_off WIDTHEXPAND */
                    if (IN_WIDTH == 1 && (inp_cnt + 1) < N_IN) begin
                        /* verilator lint_off WIDTHTRUNC */
                        act_bit_r <= act_in[inp_cnt + 1];
                        /* verilator lint_on WIDTHTRUNC */
                    end

                    if (inp_cnt == N_IN - 1)
                    /* verilator lint_on WIDTHEXPAND */
                        state <= S_BN;
                end

                S_BN: begin
                    // Integer blocking assignment is intentional: act_base_i is a
                    // local temporary for loop indexing, not a register.
                    /* verilator lint_off BLKSEQ */
                    act_base_i = grp * N_PAR;
                    /* verilator lint_on BLKSEQ */
                    // Pre-load address 0 so the BRAM captures it at the S_CLR posedge,
                    // making mem[0] available for the first S_ACCUM cycle of the next group
                    // (or the next inference if this is the last group).
                    wgt_addr <= 0;
                    img_addr <= 10'b0;

                    if (DO_BN) begin
                        for (i = 0; i < N_PAR; i = i + 1)
                            /* verilator lint_off WIDTHTRUNC */
                            act_out[act_base_i + i] <=
                                $signed(ab_acc_flat[i*ACC_WIDTH +: ACC_WIDTH])
                                > $signed(thresh_r[i]);
                            /* verilator lint_on WIDTHTRUNC */
                    end else begin
                        acc_raw_flat <= ab_acc_flat;
                    end

                    if (grp == N_GRP_W - 5'b1) begin
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end else begin
                        grp         <= grp + 5'b1;
                        grp_sel     <= grp_sel + 5'b1;
                        grp_bn_base <= grp_bn_base + N_PAR_10;
                        state       <= S_CLR;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
