import heapq
from math import ceil

import numpy as np

from alkaid.types import CombLogic, Op, Pipeline

from .passes import canonical_sort
from .passes.dce import dead_code_elimin_with_map

_BRAM_STAGE_DELAY = 1
_DSP_ACCUMULATOR_DELAY = 1.25
_DSP_ACCUMULATOR_MIN_WIDTH = 8
_DSP_ACCUMULATOR_MAX_WIDTH = 48


def _adder_width(comb: CombLogic, idx: int) -> int:
    op = comb.ops[idx]
    p0 = comb.ops[op.id0].qint
    p1 = comb.ops[op.id1].qint
    k0, _, f0 = p0.kif
    k1, _, f1 = p1.kif
    shift = int(op.data) + f0 - f1
    in0_need = sum(p0.kif) - shift if shift < 0 else sum(p0.kif)
    in1_need = sum(p1.kif) + shift if shift > 0 else sum(p1.kif)
    extra = int(k0 != k1) * (int(op.opcode == 1) + 1)
    extra += int(op.opcode == 1 and k0 == k1)
    return max(in0_need, in1_need) + extra + 1


def _carry8_depth(
    comb: CombLogic,
    start: int = 0,
    end: int | None = None,
    registered_ops: frozenset[int] = frozenset(),
) -> int:
    end = len(comb.ops) if end is None else end
    depth = [0] * len(comb.ops)
    for i in range(start, end):
        op = comb.ops[i]
        depth[i] = max(
            (depth[parent] for parent in op.input_ids if start <= parent < i),
            default=0,
        )
        if i in registered_ops:
            depth[i] = 0
        elif op.opcode in (0, 1):
            depth[i] += ceil(_adder_width(comb, i) / 8)
    return max(depth[start:end], default=0)


def _carry8_interval_depths(
    comb: CombLogic,
    boundaries: list[int],
) -> dict[tuple[int, int], int]:
    boundary_set = set(boundaries)
    blocks = [
        ceil(_adder_width(comb, i) / 8) if op.opcode in (0, 1) else 0
        for i, op in enumerate(comb.ops)
    ]
    result = {}
    for start in boundaries[:-1]:
        depth = [0] * len(comb.ops)
        maximum = 0
        for i in range(start, len(comb.ops)):
            depth[i] = max(
                (depth[parent] for parent in comb.ops[i].input_ids if start <= parent < i),
                default=0,
            ) + blocks[i]
            maximum = max(maximum, depth[i])
            if i + 1 in boundary_set:
                result[start, i + 1] = maximum
    return result


def _dsp_accumulator_ops(comb: CombLogic) -> frozenset[int]:
    """Find add/sub nodes reducing lookup results from the same layer."""
    lookup_terms = [0] * len(comb.ops)
    layers: list[frozenset[str | None]] = [frozenset() for _ in comb.ops]
    selected = set()
    for i, op in enumerate(comb.ops):
        if op.opcode == 8:
            lookup_terms[i] = 1
            pack_key = (
                comb.lookup_tables[op.data].pack_key
                if comb.lookup_tables is not None else None
            )
            layer = pack_key.split(':', 1)[0] if pack_key else None
            layers[i] = frozenset((layer,))
            continue
        if op.opcode in (-2, 2, 3, 4):
            if op.id0 >= 0:
                lookup_terms[i] = lookup_terms[op.id0]
                layers[i] = layers[op.id0]
            continue
        if op.opcode not in (0, 1):
            continue
        left = lookup_terms[op.id0]
        right = lookup_terms[op.id1]
        lookup_terms[i] = min(left + right, 2)
        layers[i] = layers[op.id0] | layers[op.id1]
        if (
            left
            and right
            and len(layers[i]) == 1
            and None not in layers[i]
            and _DSP_ACCUMULATOR_MIN_WIDTH <= _adder_width(comb, i) <= _DSP_ACCUMULATOR_MAX_WIDTH
        ):
            selected.add(i)
    return frozenset(selected)


def _selected_bram_ops(comb: CombLogic) -> frozenset[int]:
    from alkaid.codegen.rtl.verilog.comb import _eligible_bram_units

    widths = [sum(op.qint.kif) for op in comb.ops]
    units, _ = _eligible_bram_units(comb, widths, comb.ref_count)
    return frozenset(index for unit in units for index in unit['members'])


def _bram_aware_split_idxs(
    comb: CombLogic, natural_stage: np.ndarray, bram_ops: frozenset[int]
) -> list[int]:
    ops = comb.ops
    stage = np.zeros(len(ops), dtype=np.int64)
    avail = np.zeros(len(ops), dtype=np.int64)  # stage at which each op's result is usable
    running = 0
    for i, op in enumerate(ops):
        s = int(natural_stage[i])
        for p in op.input_ids:
            if p >= 0:
                s = max(s, int(avail[p]))
        s = max(s, running)  # keep stages non-decreasing so ranges stay contiguous
        running = s
        stage[i] = s
        avail[i] = s + _BRAM_STAGE_DELAY if i in bram_ops else s
    n_stages = int(stage[-1]) + 1 if len(stage) else 1
    split_idxs = np.searchsorted(stage, np.arange(n_stages + 1), side='left').tolist()
    split_idxs[-1] = len(ops)
    return split_idxs


def _boundary_data(comb: CombLogic):
    """Return live bits and the latest live value at each possible cut."""
    ops = comb.ops
    n = len(ops)
    widths = [sum(op.qint.kif) for op in ops]
    last_use = [-1] * n
    first_use = [n + 1] * n
    for consumer, op in enumerate(ops):
        for producer in op.input_ids:
            if producer >= 0:
                last_use[producer] = max(last_use[producer], consumer)
                first_use[producer] = min(first_use[producer], consumer)
    for producer in comb.out_idxs:
        if producer >= 0:
            last_use[producer] = n

    remove_at: list[list[int]] = [[] for _ in range(n + 2)]
    for producer, end in enumerate(last_use):
        if ops[producer].opcode != 5 and end >= producer + 1:
            remove_at[end + 1].append(producer)

    live_bits = [0] * (n + 1)
    level = [0.0] * (n + 1)
    active_bits = 0
    latest: list[tuple[float, int]] = []
    for cut in range(1, n + 1):
        for producer in remove_at[cut]:
            active_bits -= widths[producer]
        producer = cut - 1
        if ops[producer].opcode != 5 and last_use[producer] >= cut:
            active_bits += widths[producer]
            heapq.heappush(latest, (-float(ops[producer].latency), producer))
        while latest and last_use[latest[0][1]] < cut:
            heapq.heappop(latest)
        live_bits[cut] = active_bits
        level[cut] = -latest[0][0] if latest else 0.0
    return live_bits, level, first_use


def _bram_dp_split_idxs(
    comb: CombLogic,
    latency_cutoff: float,
    bram_ops: frozenset[int],
    absorb_depth_budget: float | None = None,
    absorb_max_carry8: int | None = None,
) -> list[int]:
    """Choose contiguous pipeline cuts with BRAM latency included."""
    ops = comb.ops
    n = len(ops)
    live_bits, level, first_use = _boundary_data(comb)
    latencies = np.asarray([float(op.latency) for op in ops])
    candidates = {0, n}
    candidates.update(
        i for i in range(1, n)
        if not np.isclose(latencies[i], latencies[i - 1])
    )
    candidates.update(first_use[i] for i in bram_ops if first_use[i] <= n)
    candidates = sorted(candidates)
    carry8_depths = (
        _carry8_interval_depths(comb, candidates)
        if absorb_max_carry8 is not None else {}
    )

    max_depth = latency_cutoff
    input_bits = int(sum(sum(q.kif) for q in comb.inp_qint))
    best: dict[
        tuple[int, bool],
        tuple[int, int, float, tuple[int, ...]],
    ] = {
        (0, False): (0, input_bits, 0.0, (0,))
    }

    for end_pos in range(1, len(candidates)):
        end = candidates[end_pos]
        winners = {}
        for start in candidates[:end_pos]:
            depth = max(level[end] - level[start], 0.0)
            if depth > max_depth + 1e-9:
                continue
            stage_brams = [i for i in bram_ops if start <= i < end]
            if any(first_use[i] < end for i in stage_brams):
                continue
            current_bram = bool(stage_brams)
            carry8_depth = carry8_depths.get((start, end), 0)
            for previous_bram in (False, True):
                previous = best.get((start, previous_bram))
                if previous is None:
                    continue
                cycles, state_bits, old_max, cuts = previous
                absorbed = (
                    previous_bram
                    and absorb_depth_budget is not None
                    and depth <= absorb_depth_budget + 1e-9
                    and (
                        absorb_max_carry8 is None
                        or carry8_depth <= absorb_max_carry8
                    )
                )
                candidate = (
                    cycles + 1 + int(previous_bram and not absorbed),
                    state_bits + (0 if start == 0 or absorbed else live_bits[start]),
                    max(old_max, depth),
                    cuts + (end,),
                )
                winner = winners.get(current_bram)
                if winner is None or candidate[:3] < winner[:3]:
                    winners[current_bram] = candidate
        for current_bram, winner in winners.items():
            best[end, current_bram] = winner

    finals = []
    for last_bram in (False, True):
        value = best.get((n, last_bram))
        if value is None:
            continue
        cycles, state_bits, old_max, cuts = value
        finals.append((
            cycles + int(last_bram),
            state_bits,
            old_max,
            cuts,
        ))
    if not finals:
        raise RuntimeError(
            f'no contiguous BRAM-aware partition fits depth {max_depth:.3f}'
        )
    result = min(finals, key=lambda value: value[:3])
    return list(result[3])


def _dependency_partition(
    comb: CombLogic,
    latency_cutoff: float,
    bram_ops: frozenset[int],
    dsp_ops: frozenset[int],
):
    delays = []
    for i, op in enumerate(comb.ops):
        if op.opcode in (-1, 5) or i in bram_ops:
            delays.append(0.0)
        elif i in dsp_ops:
            delays.append(_DSP_ACCUMULATOR_DELAY)
        else:
            parent_latency = max(
                (float(comb.ops[p].latency) for p in op.input_ids if p >= 0),
                default=0.0,
            )
            delays.append(max(float(op.latency) - parent_latency, 0.0))

    stages: list[int] = []
    arrivals: list[float] = []
    registered = bram_ops | dsp_ops
    for i, op in enumerate(comb.ops):
        parents = [p for p in op.input_ids if p >= 0]
        stage = max(
            (stages[p] + int(p in registered) for p in parents),
            default=0,
        )
        while True:
            arrival = max(
                (arrivals[p] for p in parents if stages[p] == stage),
                default=0.0,
            ) + delays[i]
            if arrival <= latency_cutoff + 1e-9 or delays[i] > latency_cutoff:
                break
            stage += 1
        stages.append(stage)
        arrivals.append(arrival)

    occupied = {stage: new for new, stage in enumerate(sorted(set(stages)))}
    stages = [occupied[stage] for stage in stages]
    order = sorted(range(len(comb.ops)), key=lambda i: (stages[i], i))
    index_map = {old: new for new, old in enumerate(order)}
    ops = [_index_remap(comb.ops[old], index_map) for old in order]
    reordered = CombLogic(
        comb.shape,
        comb.inp_shifts,
        [index_map[i] if i >= 0 else -1 for i in comb.out_idxs],
        comb.out_shifts,
        comb.out_negs,
        ops,
        comb.carry_size,
        comb.adder_size,
        comb.lookup_tables,
    )
    ordered_stages = [stages[i] for i in order]
    split_idxs = [0]
    split_idxs.extend(
        i for i in range(1, len(order))
        if ordered_stages[i] != ordered_stages[i - 1]
    )
    split_idxs.append(len(order))
    return (
        reordered,
        split_idxs,
        [arrivals[i] for i in order],
        frozenset(index_map[i] for i in bram_ops),
        frozenset(index_map[i] for i in dsp_ops),
    )


def _index_remap(op: Op, idx_map: dict[int, int]) -> Op:
    if op.opcode == -1:
        return op
    id0 = op.id0
    id1 = op.id1
    id0 = idx_map.get(id0, id0)
    id1 = idx_map.get(id1, id1)
    if op.opcode == 6:  # msb_mux
        id_c = op.data & 0xFFFFFFFF
        shift = (op.data >> 32) & 0xFFFFFFFF
        id_c = idx_map.get(id_c, id_c)
        data = id_c + (shift << 32)
    else:
        data = op.data
    return Op(id0, id1, op.opcode, data, op.qint, op.latency, op.cost)


def to_pipeline(
    comb: CombLogic,
    n_stages: int | None = None,
    latency_cutoff: float | None = None,
    verbose=True,
    bram_absorb_depth_budget: float | None = None,
    bram_absorb_max_carry8: int | None = None,
    dsp_accumulators: bool = False,
) -> Pipeline:
    """Split a `CombLogic` program into latency-balanced pipeline stages.

    Exactly one of `n_stages` and `latency_cutoff` must be specified. The
    resulting `Pipeline` is intended for RTL generation.

    Parameters
    ----------
    comb : CombLogic
        The combinational logic to be pipelined into multiple stages.
    n_stages : int | None
        Number of stages to create.
    latency_cutoff : float | None
        Maximum target latency per stage. The final stage count is derived
        from the total operation latency.
    verbose : bool
        Whether to print the latency cutoffs used for splitting.
    bram_absorb_depth_budget : float | None
        Maximum successor-stage depth that can share a cycle with a BRAM
        output register. If None, BRAM boundaries are not absorbed.
    bram_absorb_max_carry8 : int | None
        Maximum dependent CARRY8 blocks allowed in an absorbed successor
        stage. If None, carry depth does not restrict absorption.
    dsp_accumulators : bool
        Map lookup-reduction adders to DSPs and schedule their consumers in
        following stages.

    Returns
    -------
    Pipeline
        The cascaded solution with multiple stages.
    """

    assert (n_stages is not None) + (latency_cutoff is not None) == 1, (
        'Exactly one of n_stages and latency_cutoff must be specified.'
    )

    comb = canonical_sort(comb)
    latencies = [op.latency for op in comb.ops]
    _latency = latencies[-1]
    n_stages = n_stages if n_stages is not None else max(ceil(_latency / latency_cutoff), 1)  # type: ignore
    assert n_stages > 0, 'Number of stages must be greater than 0.'
    lat_cutoffs = np.linspace(0, _latency, n_stages + 1)[1:]
    bram_ops = _selected_bram_ops(comb)
    dsp_ops = _dsp_accumulator_ops(comb) if dsp_accumulators else frozenset()
    local_latencies = None
    if bram_ops or dsp_ops:
        from alkaid.codegen.rtl.verilog import comb as rtl_comb

    if dsp_ops:
        if getattr(rtl_comb, 'BRAM_PUMP_MODE', False):
            raise NotImplementedError('DSP scheduling does not support pumped BRAM stages')
        effective_cutoff = (
            latency_cutoff if latency_cutoff is not None else _latency / n_stages
        )
        comb, split_idxs, local_latencies, bram_ops, dsp_ops = _dependency_partition(
            comb, effective_cutoff, bram_ops, dsp_ops
        )
        n_stages = len(split_idxs) - 1
    elif (
        bram_ops
        and latency_cutoff is not None
        and not getattr(rtl_comb, 'BRAM_PUMP_MODE', False)
    ):
        split_idxs = _bram_dp_split_idxs(
            comb,
            latency_cutoff,
            bram_ops,
            absorb_depth_budget=bram_absorb_depth_budget,
            absorb_max_carry8=bram_absorb_max_carry8,
        )
        n_stages = len(split_idxs) - 1
    elif bram_ops:
        natural_stage = np.searchsorted(lat_cutoffs, latencies, side='left')
        split_idxs = _bram_aware_split_idxs(comb, natural_stage, bram_ops)
        n_stages = len(split_idxs) - 1
    else:
        split_idxs = [0] + np.searchsorted(latencies, lat_cutoffs, side='right').tolist()
    if verbose:
        print(f'Latency cutoffs for splitting: {lat_cutoffs.tolist()}')

    staged_ops = [comb.ops[i:j] for i, j in zip(split_idxs[:-1], split_idxs[1:])]

    ext_req_idx: list[list[int]] = []
    'all idxs required by this or later stages from earlier stages'
    last_req = set(comb.out_idxs) - {-1}
    for ii in range(len(staged_ops) - 1, -1, -1):
        _req = {i for op in staged_ops[ii] for i in op.input_ids}
        _all_req = last_req.union(_req)
        _ext_req = {i for i in _all_req if i < split_idxs[ii]}
        last_req = _ext_req
        ext_req_idx.append(sorted(_ext_req))
    ext_req_idx = ext_req_idx[::-1] + [comb.out_idxs]

    index_maps: list[dict[int, int]] = []
    staged_ops_remap: list[list[Op]] = []
    for ii, _ops in enumerate(staged_ops):
        index_map: dict[int, int] = {}
        'global idx -> local idx'
        ops: list[Op] = []
        inp_idx = 0
        for i, gi in enumerate(ext_req_idx[ii]):
            _op = comb.ops[gi]
            index_map[gi] = i
            if _op.opcode != 5:
                latency = 0.0 if local_latencies is not None else _op.latency
                ops.append(Op(inp_idx, -1, -1, 0, _op.qint, latency, 0))
                inp_idx += 1
            else:
                ops.append(_op)  # const copy
        index_maps.append(index_map)

        global_base_idx = split_idxs[ii]
        local_base_idx = len(ext_req_idx[ii])
        for i, op in enumerate(_ops):
            if local_latencies is not None:
                op = op._replace(latency=local_latencies[global_base_idx + i])
            ops.append(_index_remap(op, index_map))
            index_map[global_base_idx + i] = local_base_idx + i
        staged_ops_remap.append(ops)

    ext_req_idx = [[i for i in req if i < 0 or comb.ops[i].opcode != 5] for req in ext_req_idx]
    # const vars copied to individual stages

    combs: list[CombLogic] = []
    stage_dsp_ops: list[tuple[int, ...]] = []
    for ii, ops in enumerate(staged_ops_remap):
        if ii == 0:
            inp_shifts = comb.inp_shifts
            n_in = comb.shape[0]
        else:
            n_in = len(ext_req_idx[ii])
            inp_shifts = [0] * n_in
        index_map = index_maps[ii]
        if ii == n_stages - 1:
            out_idxs = [index_map[i] for i in comb.out_idxs]
            n_out = len(out_idxs)
            out_shifts = comb.out_shifts
            out_negs = comb.out_negs
        else:
            out_idxs = [index_map[i] for i in ext_req_idx[ii + 1]]
            n_out = len(out_idxs)
            out_shifts = [0] * n_out
            out_negs = [False] * n_out

        _comb = CombLogic(
            shape=(n_in, n_out),
            inp_shifts=inp_shifts,
            out_idxs=out_idxs,
            out_shifts=out_shifts,
            out_negs=out_negs,
            ops=ops,
            carry_size=comb.carry_size,
            adder_size=comb.adder_size,
            lookup_tables=comb.lookup_tables,
        )
        _comb, dce_map = dead_code_elimin_with_map(_comb)
        start, end = split_idxs[ii], split_idxs[ii + 1]
        local_dsp = tuple(
            dce_map[index_map[i]]
            for i in sorted(dsp_ops)
            if start <= i < end and index_map[i] in dce_map
        )
        combs.append(_comb)
        stage_dsp_ops.append(local_dsp)

    return Pipeline(tuple(combs), tuple(stage_dsp_ops) if dsp_ops else ())
