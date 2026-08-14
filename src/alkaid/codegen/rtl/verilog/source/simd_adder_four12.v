`timescale 1ns / 1ps

(* use_dsp = "simd" *) module simd_adder_four12 #(
    parameter IS_SUB = 0
) (
    input [11:0] a0, b0, a1, b1, a2, b2, a3, b3,
    output [11:0] p0, p1, p2, p3
);

  generate
    if (IS_SUB) begin : subtract
      assign p0 = a0 - b0;
      assign p1 = a1 - b1;
      assign p2 = a2 - b2;
      assign p3 = a3 - b3;
    end else begin : add
      assign p0 = a0 + b0;
      assign p1 = a1 + b1;
      assign p2 = a2 + b2;
      assign p3 = a3 + b3;
    end
  endgenerate

endmodule
