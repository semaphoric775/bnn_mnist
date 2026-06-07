// Accumulator bank: N_PAR signed accumulators updated in parallel each cycle.
//
// FC1 mode (inp_binary=0): acc[p] += wgt[p] ? +inp_val : -inp_val
//   inp_val is an unsigned 8-bit pixel. Sign-extended to ACC_WIDTH for arithmetic.
//
// FC2/FC3 mode (inp_binary=1): acc[p] += XNOR(inp_val[0], wgt[p]) ? +1 : -1
//   inp_val[0] is the current binary activation bit.
//
// clr overrides update and zeroes all accumulators synchronously.
// acc_flat is a packed output: acc_flat[p*ACC_WIDTH +: ACC_WIDTH] = acc[p].
module acc_bank #(
    parameter N_PAR     = 64,
    parameter ACC_WIDTH = 18
) (
    input                            clk,
    input                            rst_n,
    input                            clr,
    input                            update,
    input  [7:0]                     inp_val,
    input                            inp_binary,
    input  [N_PAR-1:0]               wgt,
    output [N_PAR*ACC_WIDTH-1:0]     acc_flat
);
    reg signed [ACC_WIDTH-1:0] acc_r [0:N_PAR-1];

    genvar p;
    generate
        for (p = 0; p < N_PAR; p = p + 1) begin : acc_gen
            // Explicit ACC_WIDTH sign extension avoids implicit-width warnings.
            wire signed [ACC_WIDTH-1:0] pos_val = {{(ACC_WIDTH-8){1'b0}}, inp_val};
            wire signed [ACC_WIDTH-1:0] delta_fc1 = wgt[p] ? pos_val : -pos_val;
            wire signed [ACC_WIDTH-1:0] delta_fc2 =
                (inp_val[0] ~^ wgt[p]) ? {{(ACC_WIDTH-1){1'b0}}, 1'b1}
                                       : {ACC_WIDTH{1'b1}};  // -1 in 2's complement

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    acc_r[p] <= 0;
                else if (clr)
                    acc_r[p] <= 0;
                else if (update)
                    acc_r[p] <= acc_r[p] + (inp_binary ? delta_fc2 : delta_fc1);
            end

            assign acc_flat[p*ACC_WIDTH +: ACC_WIDTH] = acc_r[p];
        end
    endgenerate
endmodule
