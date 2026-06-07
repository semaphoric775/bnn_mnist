// 27 MHz -> ~66.857 MHz for GW1NR-9 C6/I5 (timing-limited design)
module pll (
    input  clock_in,
    output clock_out,
    output locked
);
    rPLL #(
        .FCLKIN("27.0"),
        .IDIV_SEL(6),   // PFD = 3.857 MHz
        .FBDIV_SEL(25), // VCO = 401.143 MHz
        .ODIV_SEL(6)    // CLKOUT = 66.857 MHz
    ) u_rpll (
        .CLKIN(clock_in),
        .CLKOUT(clock_out),
        .LOCK(locked),
        .CLKOUTP(), .CLKOUTD(), .CLKOUTD3(),
        .RESET(1'b0), .RESET_P(1'b0), .CLKFB(1'b0),
        .FBDSEL(6'b0), .IDSEL(6'b0), .ODSEL(6'b0),
        .PSDA(4'b0), .DUTYDA(4'b0), .FDLY(4'b0)
    );
endmodule
