// BN threshold ROM: 640 × 18-bit signed thresholds.
// Address layout: 0..319 = FC1 thresholds, 320..639 = FC2 thresholds.
// FC3 has no binarization step so no entries are needed for it.
// Read latency: 1 clock cycle.
module bn_thresh_rom #(
    parameter MEM_FILE = "hdl/src/mem/bn_thresh.mem"
) (
    input             clk,
    input      [9:0]  rd_addr,   // 0..639
    output reg [17:0] rd_data    // signed 18-bit 2's-complement threshold
);
    reg [17:0] mem [0:639];

    initial $readmemh(MEM_FILE, mem);

    always @(posedge clk)
        rd_data <= mem[rd_addr];
endmodule
