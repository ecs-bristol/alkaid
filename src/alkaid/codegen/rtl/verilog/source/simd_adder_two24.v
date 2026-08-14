`timescale 1ns / 1ps

(* use_dsp = "simd" *) module simd_adder_two24 #(
    parameter IS_SUB = 0
) (
    input [23:0] a0, b0, a1, b1,
    output [23:0] p0, p1
);

  generate
    if (IS_SUB) begin : subtract
      assign p0 = a0 - b0;
      assign p1 = a1 - b1;
    end else begin : add
      assign p0 = a0 + b0;
      assign p1 = a1 + b1;
    end
  endgenerate

endmodule
