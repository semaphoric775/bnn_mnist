// Tang Nano 9K board top: 27 MHz PLL → 100 MHz, wraps bnn_top.
// Image loading is not yet wired; start button triggers inference on the
// zeroed image buffer (useful for verifying basic liveness on hardware).
//
// LEDs are active-low:
//   led_n[3:0]  = ~pred_class
//   led_n[4]    = ~done (brief flash when inference completes)
//   led_n[5]    = ~locked (PLL lock indicator)
module tang_nano_9k_top (
    input        clk_27mhz,
    input        rst_n,        // S1 button, active low
    input        start_btn_n,  // S2 button, active low, triggers inference
    output [5:0] led_n         // active-low RGB+user LEDs
);
    // ---------- PLL ----------
    wire clk_100, locked;
    pll u_pll (
        .clock_in  (clk_27mhz),
        .clock_out (clk_100),
        .locked    (locked)
    );

    wire sys_rst_n = rst_n & locked;

    // ---------- start edge detect ----------
    // Debounce is omitted for now; the inference takes ~58 µs so a re-trigger
    // while running is harmless (bnn_top ignores start when not in IDLE).
    reg [1:0] btn_sync;
    always @(posedge clk_100 or negedge sys_rst_n)
        if (!sys_rst_n) btn_sync <= 2'b11;
        else            btn_sync <= {btn_sync[0], start_btn_n};

    wire start_pulse = (btn_sync == 2'b10);  // falling edge of active-low button

    // ---------- bnn_top ----------
    wire        done;
    wire [3:0]  pred_class;

    bnn_top u_bnn (
        .clk         (clk_100),
        .rst_n       (sys_rst_n),
        // image load port: not connected
        .img_wr_en   (1'b0),
        .img_wr_addr (10'b0),
        .img_wr_data (8'b0),
        // inference control
        .start       (start_pulse),
        .done        (done),
        // results
        .pred_class  (pred_class),
        .logit_0(), .logit_1(), .logit_2(), .logit_3(), .logit_4(),
        .logit_5(), .logit_6(), .logit_7(), .logit_8(), .logit_9()
    );

    // ---------- LED output (active low) ----------
    // Latch pred_class so LEDs hold until next inference.
    reg [3:0] pred_latch;
    reg       done_latch;
    always @(posedge clk_100 or negedge sys_rst_n) begin
        if (!sys_rst_n) begin
            pred_latch <= 4'b0;
            done_latch <= 1'b0;
        end else if (done) begin
            pred_latch <= pred_class;
            done_latch <= 1'b1;
        end
    end

    assign led_n = ~{locked, done_latch, pred_latch};
endmodule
