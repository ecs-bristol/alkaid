import numpy as np

from ....types import Pipeline
from .comb import _stage_bram_usage, comb_logic_gen


_BRAM_TCO_NS = 1.5
_TRACE_DEPTH_NS = 0.35


def absorption_depth_budget(clock_ns: float) -> float:
    return (clock_ns - _BRAM_TCO_NS) / _TRACE_DEPTH_NS


def _stage_depth(sol) -> float:
    output_latency = float(np.max(sol.out_latency))
    input_latency = float(np.max(sol.inp_latency)) if np.size(sol.inp_latency) else 0.0
    return output_latency - input_latency


def absorption_plan(
    csol: Pipeline,
    clock_ns: float,
    usage: list[tuple[bool, bool]] | None = None,
    max_carry8: int | None = None,
):
    usage = usage or [_stage_bram_usage(stage) for stage in csol.solutions]
    absorb = [False] * len(usage)
    depth_budget = absorption_depth_budget(clock_ns)
    for i in range(1, len(usage)):
        has_bram, has_pump = usage[i - 1]
        if not has_bram or has_pump:
            continue
        if _stage_depth(csol.solutions[i]) > depth_budget:
            continue
        if max_carry8 is not None:
            from ....trace.pipeline import _carry8_depth

            dsp_ops = frozenset(csol.dsp_ops[i]) if csol.dsp_ops else frozenset()
            if _carry8_depth(csol.solutions[i], registered_ops=dsp_ops) > max_carry8:
                continue
        absorb[i] = True
    return usage, absorb


def pipeline_logic_gen(
    csol: Pipeline,
    name: str,
    print_latency=False,
    timescale: str | None = '`timescale 1 ns / 1 ps',
    comb_logic_gen_fn=None,
    no_shreg: bool = False,
    bram_plan: tuple[list[tuple[bool, bool]], list[bool]] | None = None,
):
    comb_logic_gen_fn = comb_logic_gen_fn or comb_logic_gen
    N = len(csol.solutions)
    inp_bits = [sol.inp_kifs.sum() for sol in csol.solutions]
    out_bits = inp_bits[1:] + [csol.out_kifs.sum()]

    if bram_plan is None:
        bram_usage = [_stage_bram_usage(stage) for stage in csol.solutions]
        absorb = [False] * len(bram_usage)
    else:
        bram_usage, absorb = bram_plan
    any_pump = any(has_pump for _, has_pump in bram_usage)

    reg_attr = '(* shreg_extract = "no" *) ' if no_shreg else ''
    registers = [
        f'wire [{width - 1}:0] stage{i}_inp;'
        if absorb[i]
        else f'{reg_attr}reg [{width - 1}:0] stage{i}_inp;'
        for i, width in enumerate(inp_bits)
    ]
    wires = [f'wire [{width - 1}:0] stage{i}_out;' for i, width in enumerate(out_bits)]

    comb_logic = []
    for i, (has_bram, has_pump) in enumerate(bram_usage):
        clk_bind = '.clk(clk), ' if has_bram else ''
        if has_pump:
            clk_bind += '.clk2x(clk2x), '
        comb_logic.append(f'{name}_stage{i} stage{i} ({clk_bind}.model_inp(stage{i}_inp), .model_out(stage{i}_out));')
    comb_logic += [
        f'assign stage{i}_inp = stage{i - 1}_out;'
        for i in range(1, N)
        if absorb[i]
    ]

    serial_logic = ['stage0_inp <= model_inp;']
    serial_logic += [
        f'stage{i}_inp <= stage{i - 1}_out;'
        for i in range(1, N)
        if not absorb[i]
    ]

    serial_logic += [f'model_out <= stage{N - 1}_out;']

    sep0 = '\n    '
    sep1 = '\n        '

    clk2x_port = '\n    input clk2x,' if any_pump else ''
    module = f"""module {name} (
    input clk,{clk2x_port}
    input [{inp_bits[0] - 1}:0] model_inp,
    {reg_attr}output reg [{out_bits[-1] - 1}:0] model_out
);

    {sep0.join(registers)}
    {sep0.join(wires)}

    {sep0.join(comb_logic)}

    always @(posedge clk) begin
        {sep1.join(serial_logic)}
    end
endmodule
"""

    if timescale:
        module = f'{timescale}\n\n{module}'

    ret: dict[str, str] = {}
    for i, s in enumerate(csol.solutions):
        stage_name = f'{name}_stage{i}'
        options = {}
        if csol.dsp_ops:
            options['dsp_ops'] = frozenset(csol.dsp_ops[i])
        ret[stage_name] = comb_logic_gen_fn(
            s,
            stage_name,
            print_latency=print_latency,
            timescale=timescale,
            **options,
        )
    ret[name] = module
    return ret
