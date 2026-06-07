// Image buffer: 784 × 8-bit single-port BRAM.
// Write and read can happen in the same cycle to different addresses.
// Read latency: 1 clock cycle.
module img_buf (
    input        clk,
    // Write port (image load)
    input        wr_en,
    input  [9:0] wr_addr,  // 0..783
    input  [7:0] wr_data,
    // Read port (fc_layer during inference)
    input  [9:0] rd_addr,
    output reg [7:0] rd_data
);
    reg [7:0] mem [0:783];

    always @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
        rd_data <= mem[rd_addr];
    end
endmodule
