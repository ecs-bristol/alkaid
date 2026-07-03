`timescale 1ns / 1ps

module lookup_table_bram #(
    parameter BW_IN = 9,
    parameter BW_OUT = 8,
    parameter MEM_FILE = "table.mem"
)(
    input clk,
    input [BW_IN-1:0] in,
    output reg [BW_OUT-1:0] out
);

(* rom_style = "block" *)
reg [BW_OUT-1:0] lut_rom [0:(1 << BW_IN)-1];

initial begin
    $readmemh(MEM_FILE, lut_rom);
end

always @(posedge clk) begin
    out <= lut_rom[in];
end

endmodule
