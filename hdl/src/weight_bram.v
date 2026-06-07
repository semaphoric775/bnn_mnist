// Weight BRAM: read-only, initialized from a .mem file at synthesis/elaboration.
// MEM_FILE path is relative to the project root (pytest is always invoked from there).
// For synthesis on Gowin: a 64-bit wide memory requires 2 BSRAMs (max 36-bit width
// per block). The synthesizer should infer these automatically; if not, replace with
// `ifdef SYNTHESIS explicit Gowin SP/SDP primitive instantiations.
// Read latency: 1 clock cycle.
module weight_bram #(
    parameter                N_IN     = 784,
    parameter                N_PAR    = 64,
    parameter                MEM_FILE = "hdl/src/mem/fc1_g0.mem"
) (
    input                        clk,
    input  [$clog2(N_IN)-1:0]    rd_addr,
    output reg [N_PAR-1:0]       rd_data
);
    reg [N_PAR-1:0] mem [0:N_IN-1];

    initial $readmemh(MEM_FILE, mem);

    always @(posedge clk)
        rd_data <= mem[rd_addr];
endmodule
