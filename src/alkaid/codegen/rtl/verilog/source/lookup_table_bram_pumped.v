`timescale 1ns / 1ps

// Four logical read ports share one dual-port BRAM clocked at 2x.
// Words 0..3 are stacked in depth:
//   word k in rows [OFFSET_k, OFFSET_k + 2**BW_IN_k)
//
// clk2x must be phase-aligned with clk, with rising edges coincident once
// per fabric cycle. Reads 0/1 and 2/3 are issued on alternate clk2x edges;
// their outputs are aligned before returning to the fabric clock domain.
module lookup_table_bram_pumped #(
    parameter BW_IN_0 = 9,
    parameter BW_IN_1 = 9,
    parameter BW_IN_2 = 9,
    parameter BW_IN_3 = 9,
    parameter BW_OUT  = 18,
    parameter DEPTH    = (1 << BW_IN_0) + (1 << BW_IN_1) + (1 << BW_IN_2) + (1 << BW_IN_3),
    parameter OFFSET_1 = (1 << BW_IN_0),
    parameter OFFSET_2 = (1 << BW_IN_0) + (1 << BW_IN_1),
    parameter OFFSET_3 = (1 << BW_IN_0) + (1 << BW_IN_1) + (1 << BW_IN_2),
    parameter MEM_FILE = "table.mem"
)(
    input clk,
    input clk2x,
    input  [BW_IN_0-1:0] addr_0,
    input  [BW_IN_1-1:0] addr_1,
    input  [BW_IN_2-1:0] addr_2,
    input  [BW_IN_3-1:0] addr_3,
    output reg [BW_OUT-1:0] out_0,
    output reg [BW_OUT-1:0] out_1,
    output reg [BW_OUT-1:0] out_2,
    output reg [BW_OUT-1:0] out_3
);

localparam AW = $clog2(DEPTH);

// Distinguish coincident and mid-cycle clk2x edges.
reg clk_s;
initial clk_s = 1'b0;
always @(negedge clk2x) clk_s <= clk;
wire at_coincident = ~clk_s;

// Capture and offset addresses in the fabric clock domain.
/* verilator lint_off WIDTHEXPAND */
/* verilator lint_off WIDTHTRUNC */
reg [AW-1:0] a0_r, a1_r, a2_r, a3_r;
always @(posedge clk) begin
    a0_r <= addr_0;
    a1_r <= OFFSET_1 + addr_1;
    a2_r <= OFFSET_2 + addr_2;
    a3_r <= OFFSET_3 + addr_3;
end
/* verilator lint_on WIDTHTRUNC */
/* verilator lint_on WIDTHEXPAND */

reg [AW-1:0] addra, addrb;
reg [BW_OUT-1:0] c0, c1, c2, c3, c0_d, c1_d;

`ifdef VERILATOR

(* rom_style = "block" *)
reg [BW_OUT-1:0] mem [0:DEPTH-1];
initial $readmemh(MEM_FILE, mem);
reg [BW_OUT-1:0] douta_r, doutb_r;
always @(posedge clk2x) begin
    douta_r <= mem[addra];
    doutb_r <= mem[addrb];
end
wire [BW_OUT-1:0] douta = douta_r, doutb = doutb_r;

`else

wire [BW_OUT-1:0] douta, doutb;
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
    .clka(clk2x), .rsta(1'b0), .ena(1'b1), .regcea(1'b1),
    .addra(addra), .douta(douta),
    .injectsbiterra(1'b0), .injectdbiterra(1'b0),
    .clkb(clk2x), .rstb(1'b0), .enb(1'b1), .regceb(1'b1),
    .addrb(addrb), .doutb(doutb),
    .injectsbiterrb(1'b0), .injectdbiterrb(1'b0)
);

`endif

// Alternate between the two read-port pairs.
always @(posedge clk2x) begin
    if (at_coincident) begin
        addra <= a2_r;      // issue words 2/3
        addrb <= a3_r;
        c2 <= douta;        // capture words 2/3 (issued 2 fast edges ago)
        c3 <= doutb;
        c0_d <= c0;         // realign words 0/1 with words 2/3
        c1_d <= c1;
    end else begin
        addra <= a0_r;      // issue words 0/1
        addrb <= a1_r;
        c0 <= douta;        // capture words 0/1 (issued 2 fast edges ago)
        c1 <= doutb;
    end
end

// Present aligned outputs in the fabric clock domain.
always @(posedge clk) begin
    out_0 <= c0_d;
    out_1 <= c1_d;
    out_2 <= c2;
    out_3 <= c3;
end

endmodule
