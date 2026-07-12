`timescale 1ns / 1ps

// Two independent read ports sharing ONE block-RAM primitive (true dual-port ROM).
// Layout is set by the generator:
//   stacked pair : DEPTH = 2**BW_IN_A + 2**BW_IN_B, OFFSET_B = 2**BW_IN_A
//                  (unit A in rows [0, 2**BW_IN_A), unit B above it)
//   shared pair  : DEPTH = 2**BW_IN_A, OFFSET_B = 0
//                  (identical contents stored once, read by both ports)
// Simulation (Verilator) uses the behavioral model; synthesis instantiates the
// Xilinx XPM dual-port ROM, since Vivado replicates behavioral dual-read ROMs
// into two primitives instead of using both ports of one.
module lookup_table_bram_tdp #(
    parameter BW_IN_A = 9,
    parameter BW_IN_B = 9,
    parameter BW_OUT  = 18,
    parameter DEPTH    = (1 << BW_IN_A) + (1 << BW_IN_B),
    parameter OFFSET_B = (1 << BW_IN_A),
    parameter MEM_FILE = "table.mem"
)(
    input clk,
    input  [BW_IN_A-1:0] addr_a,
    input  [BW_IN_B-1:0] addr_b,
    output [BW_OUT-1:0] out_a,
    output [BW_OUT-1:0] out_b
);

`ifdef VERILATOR

(* rom_style = "block" *)
reg [BW_OUT-1:0] mem [0:DEPTH-1];
initial $readmemh(MEM_FILE, mem);
reg [BW_OUT-1:0] out_a_r;
reg [BW_OUT-1:0] out_b_r;
// Indices are always in range (addr_a < DEPTH; OFFSET_B + addr_b < DEPTH).
/* verilator lint_off WIDTHEXPAND */
/* verilator lint_off WIDTHTRUNC */
always @(posedge clk) begin
    out_a_r <= mem[addr_a];
    out_b_r <= mem[OFFSET_B + addr_b];
end
/* verilator lint_on WIDTHTRUNC */
/* verilator lint_on WIDTHEXPAND */
assign out_a = out_a_r;
assign out_b = out_b_r;

`else

localparam AW = $clog2(DEPTH);

wire [AW-1:0] xaddr_a = addr_a;
wire [AW-1:0] xaddr_b = OFFSET_B + addr_b;

xpm_memory_dprom #(
    .MEMORY_SIZE(DEPTH * BW_OUT),
    .MEMORY_PRIMITIVE("block"),
    .CLOCKING_MODE("common_clock"),
    .MEMORY_INIT_FILE(MEM_FILE),
    .READ_DATA_WIDTH_A(BW_OUT),
    .ADDR_WIDTH_A(AW),
    .READ_LATENCY_A(1),
    .READ_DATA_WIDTH_B(BW_OUT),
    .ADDR_WIDTH_B(AW),
    .READ_LATENCY_B(1)
) rom (
    .sleep(1'b0),
    .clka(clk), .rsta(1'b0), .ena(1'b1), .regcea(1'b1),
    .addra(xaddr_a), .douta(out_a),
    .injectsbiterra(1'b0), .injectdbiterra(1'b0),
    .clkb(clk), .rstb(1'b0), .enb(1'b1), .regceb(1'b1),
    .addrb(xaddr_b), .doutb(out_b),
    .injectsbiterrb(1'b0), .injectdbiterrb(1'b0)
);

`endif

endmodule
