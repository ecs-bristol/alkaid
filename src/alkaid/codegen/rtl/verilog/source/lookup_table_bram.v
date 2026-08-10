`timescale 1ns / 1ps

module lookup_table_bram #(
    parameter BW_IN = 9,
    parameter BW_OUT = 8,
    parameter MEM_FILE = "table.mem",
    parameter DELAY = 0  // extra output stages
)(
    input clk,
    input [BW_IN-1:0] in,
    output [BW_OUT-1:0] out
);

(* rom_style = "block" *)
reg [BW_OUT-1:0] lut_rom [0:(1 << BW_IN)-1];

initial begin
    $readmemh(MEM_FILE, lut_rom);
end

reg [BW_OUT-1:0] rdata;
always @(posedge clk) begin
    rdata <= lut_rom[in];
end

generate
if (DELAY > 0) begin : g_delay
    (* shreg_extract = "no" *) reg [BW_OUT-1:0] pipe [0:DELAY-1];
    integer t;
    always @(posedge clk) begin
        pipe[0] <= rdata;
        for (t = 1; t < DELAY; t = t + 1) pipe[t] <= pipe[t-1];
    end
    assign out = pipe[DELAY-1];
end else begin : g_nodelay
    assign out = rdata;
end
endgenerate

endmodule
