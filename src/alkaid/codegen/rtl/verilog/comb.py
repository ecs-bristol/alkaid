from hashlib import sha256
from math import ceil, log2
from uuid import UUID

import numpy as np

from ....types import CombLogic, Op

# Min address bits to use BRAM instead of LUT
BRAM_MIN_ADDRESS_BITS = 7
# Maximum width of packed BRAM
BRAM_PACK_MAX_WIDTH = 36


def _uses_bram(bw_in: int) -> bool:
    return bw_in >= BRAM_MIN_ADDRESS_BITS


def _is_bram_lookup_op(ops: list[Op], widths: list[int], idx: int) -> bool:
    op = ops[idx]
    return op.opcode == 8 and op.id0 >= 0 and _uses_bram(widths[op.id0])


def _has_bram_lookup(sol: CombLogic) -> bool:
    widths = [sum(op.qint.kif) for op in sol.ops]
    ref_count = sol.ref_count
    return any(_is_bram_lookup_op(sol.ops, widths, i) for i in range(len(sol.ops)) if ref_count[i] > 0)


def gen_memfile(sol: CombLogic, op: Op) -> str:
    assert op.opcode == 8
    assert sol.lookup_tables is not None
    table = sol.lookup_tables[op.data]
    width = sum(table.spec.out_kif)
    ndigits = ceil(width / 4)
    data = table.padded_table(sol.ops[op.id0].qint)
    mem_lines = []
    for v in data:
        if np.isnan(v):
            line = 'X' * ndigits
        else:
            line = f'{hex(int(v) & ((1 << width) - 1))[2:].upper().zfill(ndigits)}'
        mem_lines.append(line)
    return '\n'.join(mem_lines)


def get_table_name_memfile(sol: CombLogic, op: Op) -> tuple[str, str]:
    memfile = gen_memfile(sol, op)
    hash_obj = sha256(memfile.encode('utf-8'))
    _int = int(hash_obj.hexdigest()[:32], 16)
    uuid = UUID(int=_int, version=4)
    return f'table_{str(uuid)}.mem', memfile


def _bram_pack_groups(sol: CombLogic, widths: list[int], ref_count) -> list[list[int]]:
    groups: dict[tuple, list[int]] = {}
    for i, op in enumerate(sol.ops):
        if op.opcode != 8 or ref_count[i] == 0:
            continue
        bw_in = widths[op.id0]
        if not _uses_bram(bw_in):
            continue

        pack_key = None
        if sol.lookup_tables is not None:
            pack_key = getattr(sol.lookup_tables[op.data], 'pack_key', None)

        # Prefer explicit HGQ pack metadata; otherwise fall back to shared SSA
        # address so the optimization works with no metadata at all.
        if pack_key is None:
            key = ('addr', op.id0, bw_in, sol.ops[op.id0].qint)
        else:
            key = ('pack', pack_key, bw_in, sol.ops[op.id0].qint)
        groups.setdefault(key, []).append(i)

    packed_groups: list[list[int]] = []
    for group in groups.values():
        group = sorted(group, key=lambda idx: widths[sol.ops[idx].id0], reverse=True)
        chunk: list[int] = []
        chunk_width = 0
        for idx in group:
            width = widths[idx]
            if chunk and chunk_width + width > BRAM_PACK_MAX_WIDTH:
                if len(chunk) > 1:
                    packed_groups.append(chunk)
                chunk = []
                chunk_width = 0
            if width <= BRAM_PACK_MAX_WIDTH:
                chunk.append(idx)
                chunk_width += width
        if len(chunk) > 1:
            packed_groups.append(chunk)
    return packed_groups


def gen_packed_memfile(sol: CombLogic, group: list[int], widths: list[int]) -> str:
    assert sol.lookup_tables is not None
    total_width = sum(widths[idx] for idx in group)
    ndigits = ceil(total_width / 4)
    data = []
    for idx in group:
        op = sol.ops[idx]
        assert op.opcode == 8
        table = sol.lookup_tables[op.data]
        data.append(table.padded_table(sol.ops[op.id0].qint))

    assert len({len(values) for values in data}) == 1

    mem_lines = []
    for row in zip(*data):
        if any(np.isnan(vv) for vv in row):
            line = 'X' * ndigits
        else:
            packed_value = 0
            offset = 0
            for idx, value in zip(group, row):
                width = widths[idx]
                packed_value |= (int(value) & ((1 << width) - 1)) << offset
                offset += width
            line = f'{hex(packed_value)[2:].upper().zfill(ndigits)}'
        mem_lines.append(line)
    return '\n'.join(mem_lines)


def get_packed_table_name_memfile(sol: CombLogic, group: list[int], widths: list[int]) -> tuple[str, str]:
    memfile = gen_packed_memfile(sol, group, widths)
    hash_obj = sha256(memfile.encode('utf-8'))
    _int = int(hash_obj.hexdigest()[:32], 16)
    uuid = UUID(int=_int, version=4)
    return f'packed_table_{str(uuid)}.mem', memfile


def ssa_gen(sol: CombLogic, neg_repo: dict[int, tuple[int, str]], print_latency: bool = False, bram: bool = True) -> list[str]:
    ops = sol.ops
    kifs = [op.qint.kif for op in ops]
    widths = list(map(sum, kifs))
    inp_widths = sol.inp_kifs.sum(axis=0)
    _inp_widths = np.concat([[0], np.cumsum(inp_widths)])
    inp_idxs = np.stack([_inp_widths[1:] - 1, _inp_widths[:-1]], axis=1)

    lines: list[str] = []
    ref_count = sol.ref_count

    # Pack address-sharing tables into one BRAM: owner=group[0] emits it, members are skipped.
    packed_groups = _bram_pack_groups(sol, widths, ref_count) if bram else []
    packed_owner = {group[0]: group for group in packed_groups}                   # owner -> group
    packed_members = {idx: group[0] for group in packed_groups for idx in group}  # member -> owner

    for i, op in enumerate(ops):
        if ref_count[i] == 0:
            continue

        bw = widths[i]
        v = f'v{i}[{bw - 1}:0]'
        _def = f'wire [{bw - 1}:0] v{i};'
        if bw == 0:
            continue

        match op.opcode:
            case -2:  # Negation
                bw0, v0 = widths[op.id0], f'v{op.id0}'
                is_signed = int(ops[op.id0].qint.min < 0)
                line = f'{_def} negative #({bw0}, {bw}, {is_signed}) op_{i} ({v0}, {v});'

            case -1:  # Input marker
                i0, i1 = inp_idxs[op.id0]
                line = f'{_def} assign {v} = model_inp[{i0}:{i1}];'

            case 0 | 1:  # Common a+/-b<<shift oprs
                p0, p1 = kifs[op.id0], kifs[op.id1]  # precision -> keep_neg, integers (no sign), fractional

                bw0, bw1 = widths[op.id0], widths[op.id1]  # width
                s0, f0, s1, f1 = int(p0[0]), p0[2], int(p1[0]), p1[2]
                shift = op.data + f0 - f1
                v0, v1 = f'v{op.id0}[{bw0 - 1}:0]', f'v{op.id1}[{bw1 - 1}:0]'
                dlsbs = max(f0, f1 - op.data) - kifs[i][2]

                line = f'{_def} shift_adder #({bw0},{bw1},{s0},{s1},{bw},{dlsbs},{shift},{op.opcode}) op_{i} ({v0},{v1},{v});'

            case 2:  # ReLU
                lsb_bias = kifs[op.id0][2] - kifs[i][2]
                i0, i1 = bw + lsb_bias - 1, lsb_bias

                v0_name = f'v{op.id0}'
                bw0 = widths[op.id0]

                if ops[op.id0].qint.min < 0:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}] & {{{bw}{{~{v0_name}[{bw0 - 1}]}}}};'
                else:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}];'

            case 3:  # Explicit quantization
                lsb_bias = kifs[op.id0][2] - kifs[i][2]
                i0, i1 = bw + lsb_bias - 1, lsb_bias
                v0_name = f'v{op.id0}'
                bw0 = widths[op.id0]

                if i0 >= bw0:
                    assert ops[op.id0].qint.min < 0, f'{i}, {op.id0}'

                    if i1 >= bw0:
                        v0_name = f'{{{i0 - i1 + 1}{{{v0_name}[{bw0 - 1}]}}}}'
                    else:
                        v0_name = f'{{{{{i0 - bw0 + 1}{{{v0_name}[{bw0 - 1}]}}}}, {v0_name}[{bw0 - 1}:{i1}]}}'
                    line = f'{_def} assign {v} = {v0_name};'
                else:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}];'

            case 4:  # constant addition
                val = ((op.data & 0xFFFFFFFF) + 0x80000000) % 0x100000000 - 0x80000000
                f1 = (((op.data >> 32) & 0xFFFFFFFF) + 0x80000000) % 0x100000000 - 0x80000000
                bw0, bw1 = widths[op.id0], ceil(log2(abs(val) + 1))
                s0, _, f0 = kifs[op.id0]
                s0, s1 = int(s0), int(val < 0)
                shift = f0 - f1
                v0 = f'v{op.id0}[{bw0 - 1}:0]'
                v1 = f"{bw1}'{bin(abs(val))[1:]}"
                dlsbs = max(f0, f1) - kifs[i][2]

                line = f'{_def} shift_adder #({bw0},{bw1},{s0},0,{bw},{dlsbs},{shift},{s1}) op_{i} ({v0},{v1},{v});'

            case 5:  # constant
                num = op.data
                if num < 0:
                    num = 2**bw + num
                line = f"{_def} assign {v} = '{bin(num)[1:]};"

            case 6:  # MSB Muxing
                k, a, b = op.data & 0xFFFFFFFF, op.id0, op.id1
                p0, p1 = kifs[a], kifs[b]
                inv = '0'
                bwk, bw0, bw1 = widths[k], widths[a], widths[b]
                s0, f0, s1, f1 = int(p0[0]), p0[2], int(p1[0]), p1[2]
                fo = kifs[i][2]
                _shift = (op.data >> 32) & 0xFFFFFFFF
                _shift = _shift if _shift < 0x80000000 else _shift - 0x100000000
                shift1 = fo - f1 + _shift
                shift0 = fo - f0
                assert shift0 == 0 or shift1 == 0, f'{i}, {op}, shift0={shift0}, shift1={shift1}'
                shift = shift1 * (shift1 > 0) - shift0 * (shift0 > 0)
                vk, v0, v1 = f'v{k}[{bwk - 1}]', f'v{a}[{bw0 - 1}:0]', f'v{b}[{bw1 - 1}:0]'
                if bw0 == 0:
                    v0, bw0 = "1'b0", 1
                if bw1 == 0:
                    v1, bw1 = "1'b0", 1

                line = f'{_def} mux #({bw0},{bw1},{s0},{s1},{bw},{shift},{inv}) op_{i} ({vk},{v0},{v1},{v});'

            case 7:  # Multiplication
                bw0, bw1 = widths[op.id0], widths[op.id1]  # width
                s0, s1 = int(kifs[op.id0][0]), int(kifs[op.id1][0])
                v0, v1 = f'v{op.id0}[{bw0 - 1}:0]', f'v{op.id1}[{bw1 - 1}:0]'

                line = f'{_def} multiplier #({bw0},{bw1},{s0},{s1},{bw}) op_{i} ({v0},{v1},{v});'

            case 8:  # Lookup Table
                if i in packed_members and packed_members[i] != i:
                    continue

                bw0_actual = widths[op.id0]

                if i in packed_owner:
                    group = packed_owner[i]
                    owner_op = sol.ops[group[0]]
                    bw0 = widths[owner_op.id0]
                    addr = f'v{owner_op.id0}'
                    name = get_packed_table_name_memfile(sol, group, widths)[0]
                    total_bw = sum(widths[idx] for idx in group)
                    packed_v = f'packed_lut_{i}'

                    for idx in group:
                        lines.append(f'wire [{widths[idx] - 1}:0] v{idx};')
                    lines.append(f'wire [{total_bw - 1}:0] {packed_v};')
                    lines.append(f'lookup_table_bram #({bw0},{total_bw},"{name}") op_packed_{i} (clk, {addr}, {packed_v});')
                    offset = 0
                    for idx in group:
                        bw_idx = widths[idx]
                        lines.append(f'assign v{idx}[{bw_idx - 1}:0] = {packed_v}[{offset + bw_idx - 1}:{offset}];')
                        offset += bw_idx
                    continue

                if bram and _uses_bram(bw0_actual):
                    name = get_table_name_memfile(sol, op)[0]
                    line = f'{_def} lookup_table_bram #({bw0_actual},{bw},"{name}") op_{i} (clk, v{op.id0}, {v});'
                else:
                    name = get_table_name_memfile(sol, op)[0]
                    line = f'{_def} lookup_table #({bw0_actual},{bw},"{name}") op_{i} (v{op.id0}, {v});'

            case 9:  # Bitwise Unary
                v0_name = f'v{op.id0}'
                match op.data:
                    case 0:  # NOT
                        line = f'{_def} assign {v} = ~{v0_name};'
                    case 1:  # OR with self (reduction)
                        line = f'{_def} assign {v} = |{v0_name};'
                    case 2:  # AND with self (reduction)
                        line = f'{_def} assign {v} = &{v0_name};'
                    case _:
                        raise ValueError(f'Unknown bitwise operation {op.data} for operation {i} ({op})')

            case 10:  # Bitwise Binary
                # data: {subopcode[63:56], reserved[55:32], shift[31:0]}
                data = op.data
                subop, _shift = (data >> 56) & 0xFF, data & 0xFFFFFFFF
                shift = (_shift + 0x80000000) % 0x100000000 - 0x80000000 + kifs[op.id0][2] - kifs[op.id1][2]

                bw0, v0_name = widths[op.id0], f'v{op.id0}'
                s0 = ops[op.id0].qint.min < 0

                bw1, v1_name = widths[op.id1], f'v{op.id1}'
                s1 = ops[op.id1].qint.min < 0

                s0, s1 = int(s0), int(s1)

                line = f'{_def} binop #({bw0},{bw1},{s0},{s1},{bw},{shift},{subop}) op_{i} ({v0_name}, {v1_name}, {v});'

            case _:
                raise ValueError(f'Unknown opcode {op.opcode} for operation {i} ({op})')

        if print_latency:
            line += f' // {op.latency}'
        lines.append(line)
    return lines


def output_gen(sol: CombLogic, neg_repo: dict[int, tuple[int, str]], register_non_bram_outputs: bool = False) -> list[str]:
    lines = []
    op_widths = [sum(op.qint.kif) for op in sol.ops]
    widths = sol.out_kifs.sum(axis=0).tolist()

    _widths = np.cumsum([0] + widths)
    out_idxs = np.stack([_widths[1:] - 1, _widths[:-1]], axis=1)
    for i, idx in enumerate(sol.out_idxs):
        if idx < 0:
            continue
        i0, i1 = out_idxs[i]
        if i0 == i1 - 1:
            continue
        bw = widths[i]
        assert not sol.out_negs[i]
        source = f'v{idx}[{bw - 1}:0]'
        if register_non_bram_outputs and not _is_bram_lookup_op(sol.ops, op_widths, idx):
            reg_name = f'model_out_delay_{i}'
            lines.append(f'reg [{bw - 1}:0] {reg_name};')
            lines.append(f'assign model_out[{i0}:{i1}] = {reg_name};')
            lines.append(f'always @(posedge clk) begin {reg_name} <= {source}; end')
        else:
            lines.append(f'assign model_out[{i0}:{i1}] = {source};')
    return lines


def comb_logic_gen(sol: CombLogic, fn_name: str, print_latency: bool = False, timescale: str | None = None, bram: bool = True):
    inp_bits = sol.inp_kifs.sum()
    out_bits = sol.out_kifs.sum()

    has_bram = bram and _has_bram_lookup(sol)

    clk_port = ['    input clk,'] if has_bram else []
    fn_signature = [
        '// verilator lint_off UNUSEDSIGNAL',
        f'module {fn_name} (',
        *clk_port,
        f'    input [{inp_bits - 1}:0] model_inp,',
        f'    output [{out_bits - 1}:0] model_out',
        ');',
        '// verilator lint_on UNUSEDSIGNAL',
    ]

    neg_repo: dict[int, tuple[int, str]] = {}
    ssa_lines = ssa_gen(sol, neg_repo=neg_repo, print_latency=print_latency, bram=bram)
    output_lines = output_gen(sol, neg_repo, register_non_bram_outputs=has_bram)

    indent = '    '
    base_indent = '\n'
    body_indent = base_indent + indent
    code = f"""{base_indent[1:]}{base_indent.join(fn_signature)}

    // verilator lint_off UNUSEDSIGNAL
    // Explicit quantization operation will drop bits if exists

    {body_indent.join(ssa_lines)}

    // verilator lint_on UNUSEDSIGNAL

    {body_indent.join(output_lines)}

endmodule
"""
    if timescale is not None:
        code = f'{timescale}\n\n{code}'
    return code


def table_mem_gen(sol: CombLogic, bram: bool = True) -> dict[str, str]:
    if not sol.lookup_tables:
        return {}
    widths = [sum(op.qint.kif) for op in sol.ops]
    packed_groups = _bram_pack_groups(sol, widths, sol.ref_count) if bram else []
    packed_owner = {group[0]: group for group in packed_groups}
    packed_members = {idx: group[0] for group in packed_groups for idx in group}

    mem_files = {}
    for i, op in enumerate(sol.ops):
        if not op.opcode == 8:
            continue
        if i in packed_members and packed_members[i] != i:
            continue  # emitted with the owner's packed memfile
        if i in packed_owner:
            group = packed_owner[i]
            name, memfile = get_packed_table_name_memfile(sol, group, widths)
            mem_files[name] = memfile
            continue
        name, memfile = get_table_name_memfile(sol, op)
        mem_files[name] = memfile
    return mem_files
