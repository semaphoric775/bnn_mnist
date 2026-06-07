// Top-level BNN inference engine.
// Sequences FC1 → FC2 → FC3 using a 3-phase FSM.
// All weight BRAMs and the BN threshold ROM are instantiated here.
// The weight BRAM mux (grp_sel → wgt_data) lives here for each layer.
//
// Image loading: write pixels via img_wr_* before asserting start.
// Results: pred_class is valid one cycle after done is asserted.
//
// Note: pll_cfg (27→100 MHz) is instantiated in the board-level top, not here,
// so bnn_top expects a 100 MHz clk in simulation and in the final netlist wrapper.

module bnn_top (
    input         clk,       // 100 MHz
    input         rst_n,
    // Image load interface
    input         img_wr_en,
    input  [9:0]  img_wr_addr,
    input  [7:0]  img_wr_data,
    // Inference control
    input         start,
    output        done,
    // Results
    output reg [3:0]  pred_class,
    output [17:0]     logit_0,  logit_1,  logit_2,  logit_3,  logit_4,
    output [17:0]     logit_5,  logit_6,  logit_7,  logit_8,  logit_9
);
    // ---------- parameters ----------
    localparam N_PAR      = 16;
    localparam ACC_WIDTH  = 18;
    localparam FC1_N_IN   = 784;
    localparam FC1_N_OUT  = 320;
    localparam FC2_N_IN   = 320;
    localparam FC2_N_OUT  = 320;
    localparam FC3_N_IN   = 320;
    localparam FC3_N_OUT  = 10;
    localparam FC3_N_PAR  = 10;

    // ---------- top-level FSM ----------
    localparam TS_IDLE = 2'd0;
    localparam TS_FC1  = 2'd1;
    localparam TS_FC2  = 2'd2;
    localparam TS_FC3  = 2'd3;

    reg [1:0] top_state;

    // ---------- intermediate activations ----------
    reg [FC1_N_OUT-1:0] act1;  // binary outputs of FC1 (fed into FC2)
    reg [FC2_N_OUT-1:0] act2;  // binary outputs of FC2 (fed into FC3)

    // ---------- layer start/done ----------
    reg  fc1_start, fc2_start, fc3_start;
    wire fc1_done,  fc2_done,  fc3_done;
    assign done = (top_state == TS_FC3) && fc3_done;

    // ---------- image buffer ----------
    wire [9:0] fc1_img_addr;
    wire [7:0] fc1_img_data;

    img_buf u_img_buf (
        .clk      (clk),
        .wr_en    (img_wr_en),
        .wr_addr  (img_wr_addr),
        .wr_data  (img_wr_data),
        .rd_addr  (fc1_img_addr),
        .rd_data  (fc1_img_data)
    );

    // ---------- BN threshold ROM (shared) ----------
    wire [9:0]           bn_addr_fc1, bn_addr_fc2;
    wire [ACC_WIDTH-1:0] bn_thresh_fc1, bn_thresh_fc2;
    wire [9:0]           bn_addr_mux = (top_state == TS_FC1) ? bn_addr_fc1 : bn_addr_fc2;
    wire [ACC_WIDTH-1:0] bn_thresh_mux;

    bn_thresh_rom u_bn_thresh (
        .clk     (clk),
        .rd_addr (bn_addr_mux),
        .rd_data (bn_thresh_mux)
    );

    assign bn_thresh_fc1 = bn_thresh_mux;
    assign bn_thresh_fc2 = bn_thresh_mux;

    // ---------- FC1 weight BRAMs (10 groups × 32-bit × 784-deep) ----------
    wire [$clog2(FC1_N_IN)-1:0] fc1_wgt_addr;
    wire [4:0]                   fc1_grp_sel;
    wire [N_PAR-1:0]             fc1_wgt_data;

    wire [N_PAR-1:0] fc1_wgt_rd [0:19];

    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g0.mem")) u_fc1_g0 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[0]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g1.mem")) u_fc1_g1 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[1]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g2.mem")) u_fc1_g2 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[2]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g3.mem")) u_fc1_g3 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[3]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g4.mem")) u_fc1_g4 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[4]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g5.mem")) u_fc1_g5 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[5]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g6.mem")) u_fc1_g6 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[6]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g7.mem")) u_fc1_g7 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[7]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g8.mem")) u_fc1_g8 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[8]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g9.mem")) u_fc1_g9 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[9]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g10.mem")) u_fc1_g10 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[10]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g11.mem")) u_fc1_g11 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[11]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g12.mem")) u_fc1_g12 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[12]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g13.mem")) u_fc1_g13 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[13]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g14.mem")) u_fc1_g14 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[14]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g15.mem")) u_fc1_g15 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[15]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g16.mem")) u_fc1_g16 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[16]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g17.mem")) u_fc1_g17 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[17]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g18.mem")) u_fc1_g18 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[18]));
    weight_bram #(.N_IN(FC1_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc1_g19.mem")) u_fc1_g19 (.clk(clk), .rd_addr(fc1_wgt_addr), .rd_data(fc1_wgt_rd[19]));

    assign fc1_wgt_data = fc1_wgt_rd[fc1_grp_sel];

    // ---------- FC2 weight BRAMs (10 groups × 32-bit × 320-deep) ----------
    wire [$clog2(FC2_N_IN)-1:0] fc2_wgt_addr;
    wire [4:0]                   fc2_grp_sel;
    wire [N_PAR-1:0]             fc2_wgt_data;

    wire [N_PAR-1:0] fc2_wgt_rd [0:19];

    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g0.mem")) u_fc2_g0 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[0]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g1.mem")) u_fc2_g1 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[1]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g2.mem")) u_fc2_g2 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[2]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g3.mem")) u_fc2_g3 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[3]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g4.mem")) u_fc2_g4 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[4]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g5.mem")) u_fc2_g5 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[5]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g6.mem")) u_fc2_g6 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[6]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g7.mem")) u_fc2_g7 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[7]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g8.mem")) u_fc2_g8 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[8]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g9.mem")) u_fc2_g9 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[9]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g10.mem")) u_fc2_g10 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[10]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g11.mem")) u_fc2_g11 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[11]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g12.mem")) u_fc2_g12 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[12]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g13.mem")) u_fc2_g13 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[13]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g14.mem")) u_fc2_g14 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[14]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g15.mem")) u_fc2_g15 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[15]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g16.mem")) u_fc2_g16 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[16]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g17.mem")) u_fc2_g17 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[17]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g18.mem")) u_fc2_g18 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[18]));
    weight_bram #(.N_IN(FC2_N_IN), .N_PAR(N_PAR), .MEM_FILE("hdl/src/mem/fc2_g19.mem")) u_fc2_g19 (.clk(clk), .rd_addr(fc2_wgt_addr), .rd_data(fc2_wgt_rd[19]));

    assign fc2_wgt_data = fc2_wgt_rd[fc2_grp_sel];

    // ---------- FC3 weight BRAM (1 group × 10-bit × 320-deep) ----------
    wire [$clog2(FC3_N_IN)-1:0] fc3_wgt_addr;
    wire [FC3_N_PAR-1:0]         fc3_wgt_data;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [4:0]                   fc3_grp_sel_nc;  // always 0; FC3 has one group
    /* verilator lint_on UNUSEDSIGNAL */

    weight_bram #(.N_IN(FC3_N_IN), .N_PAR(FC3_N_PAR), .MEM_FILE("hdl/src/mem/fc3_g0.mem")) u_fc3_g0 (.clk(clk), .rd_addr(fc3_wgt_addr), .rd_data(fc3_wgt_data));

    // ---------- FC1 layer ----------
    wire [FC1_N_OUT-1:0] fc1_act_out;
    /* verilator lint_off PINCONNECTEMPTY */
    fc_layer #(
        .N_IN(FC1_N_IN), .N_OUT(FC1_N_OUT), .N_PAR(N_PAR),
        .IN_WIDTH(8), .ACC_WIDTH(ACC_WIDTH),
        .BN_OFFSET(0), .DO_BN(1)
    ) u_fc1 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc1_start),
        .done         (fc1_done),
        .img_addr     (fc1_img_addr),
        .img_data     (fc1_img_data),
        .act_in       ({FC1_N_IN{1'b0}}),
        .wgt_addr     (fc1_wgt_addr),
        .grp_sel      (fc1_grp_sel),
        .wgt_data     (fc1_wgt_data),
        .bn_addr      (bn_addr_fc1),
        .bn_thresh    (bn_thresh_fc1),
        .act_out      (fc1_act_out),
        .acc_raw_flat ()
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------- FC2 layer ----------
    wire [FC2_N_OUT-1:0] fc2_act_out;
    /* verilator lint_off PINCONNECTEMPTY */
    fc_layer #(
        .N_IN(FC2_N_IN), .N_OUT(FC2_N_OUT), .N_PAR(N_PAR),
        .IN_WIDTH(1), .ACC_WIDTH(ACC_WIDTH),
        .BN_OFFSET(320), .DO_BN(1)
    ) u_fc2 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc2_start),
        .done         (fc2_done),
        .img_addr     (),
        .img_data     (8'b0),
        .act_in       (act1),
        .wgt_addr     (fc2_wgt_addr),
        .grp_sel      (fc2_grp_sel),
        .wgt_data     (fc2_wgt_data),
        .bn_addr      (bn_addr_fc2),
        .bn_thresh    (bn_thresh_fc2),
        .act_out      (fc2_act_out),
        .acc_raw_flat ()
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------- FC3 layer ----------
    wire [FC3_N_PAR*ACC_WIDTH-1:0] fc3_acc_raw;
    /* verilator lint_off PINCONNECTEMPTY */
    fc_layer #(
        .N_IN(FC3_N_IN), .N_OUT(FC3_N_OUT), .N_PAR(FC3_N_PAR),
        .IN_WIDTH(1), .ACC_WIDTH(ACC_WIDTH),
        .BN_OFFSET(0), .DO_BN(0)
    ) u_fc3 (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (fc3_start),
        .done         (fc3_done),
        .img_addr     (),
        .img_data     (8'b0),
        .act_in       (act2),
        .wgt_addr     (fc3_wgt_addr),
        .grp_sel      (fc3_grp_sel_nc),
        .wgt_data     (fc3_wgt_data),
        .bn_addr      (),
        .bn_thresh    ({ACC_WIDTH{1'b0}}),
        .act_out      (),
        .acc_raw_flat (fc3_acc_raw)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // ---------- top-level FSM ----------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top_state  <= TS_IDLE;
            fc1_start  <= 1'b0;
            fc2_start  <= 1'b0;
            fc3_start  <= 1'b0;
            act1       <= 0;
            act2       <= 0;
            pred_class <= 0;
        end else begin
            fc1_start <= 1'b0;
            fc2_start <= 1'b0;
            fc3_start <= 1'b0;

            case (top_state)
                TS_IDLE: begin
                    if (start) begin
                        fc1_start <= 1'b1;
                        top_state <= TS_FC1;
                    end
                end

                TS_FC1: begin
                    if (fc1_done) begin
                        act1      <= fc1_act_out;
                        fc2_start <= 1'b1;
                        top_state <= TS_FC2;
                    end
                end

                TS_FC2: begin
                    if (fc2_done) begin
                        act2      <= fc2_act_out;
                        fc3_start <= 1'b1;
                        top_state <= TS_FC3;
                    end
                end

                TS_FC3: begin
                    if (fc3_done) begin
                        pred_class <= argmax10(fc3_acc_raw);
                        top_state  <= TS_IDLE;
                    end
                end
            endcase
        end
    end

    // ---------- logit outputs ----------
    assign logit_0 = fc3_acc_raw[0*ACC_WIDTH +: ACC_WIDTH];
    assign logit_1 = fc3_acc_raw[1*ACC_WIDTH +: ACC_WIDTH];
    assign logit_2 = fc3_acc_raw[2*ACC_WIDTH +: ACC_WIDTH];
    assign logit_3 = fc3_acc_raw[3*ACC_WIDTH +: ACC_WIDTH];
    assign logit_4 = fc3_acc_raw[4*ACC_WIDTH +: ACC_WIDTH];
    assign logit_5 = fc3_acc_raw[5*ACC_WIDTH +: ACC_WIDTH];
    assign logit_6 = fc3_acc_raw[6*ACC_WIDTH +: ACC_WIDTH];
    assign logit_7 = fc3_acc_raw[7*ACC_WIDTH +: ACC_WIDTH];
    assign logit_8 = fc3_acc_raw[8*ACC_WIDTH +: ACC_WIDTH];
    assign logit_9 = fc3_acc_raw[9*ACC_WIDTH +: ACC_WIDTH];

    // ---------- argmax function ----------
    function [3:0] argmax10;
        input [FC3_N_PAR*ACC_WIDTH-1:0] v;
        reg signed [ACC_WIDTH-1:0] best_val;
        reg [3:0] best_idx;
        integer k;
        begin
            best_val = $signed(v[0*ACC_WIDTH +: ACC_WIDTH]);
            best_idx = 0;
            for (k = 1; k < FC3_N_PAR; k = k + 1) begin
                if ($signed(v[k*ACC_WIDTH +: ACC_WIDTH]) > best_val) begin
                    best_val = $signed(v[k*ACC_WIDTH +: ACC_WIDTH]);
                    best_idx = k[3:0];
                end
            end
            argmax10 = best_idx;
        end
    endfunction
endmodule
