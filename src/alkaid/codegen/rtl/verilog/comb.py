from functools import lru_cache
from hashlib import sha256
from math import ceil, log2
from uuid import UUID

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from ....types import CombLogic, Op

# Min address bits to use BRAM instead of LUT
BRAM_MIN_ADDRESS_BITS = 7
# Maximum width of packed BRAM
BRAM_PACK_MAX_WIDTH = 36
# Minimum estimated LUT saving; 0 admits every address-eligible table
BRAM_MIN_LUT_SAVING = 16
# Explicit lookup keys replace threshold selection when set
BRAM_SELECTION: frozenset[str] | None = None
BRAM_PACKING_PLANNER = 'greedy'


def _uses_bram(bw_in: int) -> bool:
    return bw_in >= BRAM_MIN_ADDRESS_BITS


def _is_bram_lookup_op(ops: list[Op], widths: list[int], idx: int) -> bool:
    op = ops[idx]
    return op.opcode == 8 and op.id0 >= 0 and _uses_bram(widths[op.id0])


def _stage_bram_usage(sol: CombLogic) -> tuple[bool, bool]:
    return _stage_bram_plan(sol)[:2]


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


def selection_key(sol: CombLogic, idx: int) -> str | None:
    if sol.lookup_tables is None or sol.ops[idx].opcode != 8:
        return None
    table = sol.lookup_tables[sol.ops[idx].data]
    if table.pack_key is None:
        return None
    return f'{table.spec.hash}:{table.pack_key}'


def _selected(sol: CombLogic, idx: int) -> bool:
    if sol.lookup_tables is not None and sol.lookup_tables[sol.ops[idx].data].bram is False:
        return False
    if BRAM_SELECTION is None:
        return True
    key = selection_key(sol, idx)
    if key is None:
        raise RuntimeError(f'lookup at op {idx} has no BRAM selection key')
    return key in BRAM_SELECTION


def _pack_widths_dp(
    m: int,
    item_widths: tuple[int, ...],
    max_width: int = BRAM_PACK_MAX_WIDTH,
) -> tuple[int, ...]:
    subset_widths = [0] * (1 << len(item_widths))
    for mask in range(1, len(subset_widths)):
        bit = mask & -mask
        subset_widths[mask] = subset_widths[mask ^ bit] + item_widths[bit.bit_length() - 1]

    @lru_cache(maxsize=None)
    def solve(mask: int):
        if mask == 0:
            return 0, ()

        first = mask & -mask
        rest = mask ^ first
        best = None
        subset = rest
        while True:
            word = first | subset
            word_width = subset_widths[word]
            if word_width <= max_width:
                tail_cost, tail = solve(mask ^ word)
                words = (word,) + tail
                cost = round(2 * _tiles_single(m, word_width)) + tail_cost
                candidate = (cost, len(words))
                if best is None or candidate < best[:2]:
                    best = (*candidate, words)
            if subset == 0:
                break
            subset = (subset - 1) & rest

        return best[0], best[2]

    return solve((1 << len(item_widths)) - 1)[1]


def _bram_pack_key(sol: CombLogic, widths: list[int], idx: int) -> tuple:
    op = sol.ops[idx]
    pack_key = None
    if sol.lookup_tables is not None:
        pack_key = sol.lookup_tables[op.data].pack_key
    if pack_key is None:
        return 'addr', op.id0, widths[op.id0], sol.ops[op.id0].qint
    return 'pack', pack_key, widths[op.id0], sol.ops[op.id0].qint


def _bram_pack_groups(sol: CombLogic, widths: list[int], ref_count) -> list[list[int]]:
    if BRAM_PACKING_PLANNER not in ('greedy', 'dp', 'joint'):
        raise ValueError(f'unknown BRAM packing planner: {BRAM_PACKING_PLANNER}')

    groups: dict[tuple, list[int]] = {}
    for i, op in enumerate(sol.ops):
        if op.opcode != 8 or ref_count[i] == 0:
            continue
        bw_in = widths[op.id0]
        if not _uses_bram(bw_in):
            continue
        if not _selected(sol, i):
            continue

        groups.setdefault(_bram_pack_key(sol, widths, i), []).append(i)

    packed_groups: list[list[int]] = []
    for group in groups.values():
        if BRAM_PACKING_PLANNER in ('dp', 'joint'):
            members = tuple(i for i in group if widths[i] <= BRAM_PACK_MAX_WIDTH)
            if len(members) < 2:
                continue
            m = widths[sol.ops[members[0]].id0]
            for mask in _pack_widths_dp(m, tuple(widths[i] for i in members)):
                word = [members[i] for i in range(len(members)) if mask & (1 << i)]
                if len(word) > 1:
                    packed_groups.append(word)
            continue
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

# RAMB18: 1024x18
BRAM_TDP_PORT_WIDTH = 18      # base mode: bits per TDP port on a RAMB18 (1024x18)
BRAM_TDP_DEPTH = 1024
BRAM_ENABLE_TDP = True
BRAM_PAIRING_PLANNER = 'greedy'

BRAM_TDP_CONFIGS = (
    (1024, 18, 0.5), (2048, 9, 0.5),                    # RAMB18
    (1024, 36, 1.0), (2048, 18, 1.0), (4096, 9, 1.0),   # RAMB36
)

BRAM_SDP_CONFIGS = (
    (512, 36, 0.5), (1024, 18, 0.5), (2048, 9, 0.5), (4096, 4, 0.5),    # RAMB18
    (512, 72, 1.0), (1024, 36, 1.0), (2048, 18, 1.0), (4096, 9, 1.0),   # RAMB36
)
def _bram_units(sol: CombLogic, widths: list[int], ref_count) -> list[dict]:
    packed = _bram_pack_groups(sol, widths, ref_count)
    in_group = {i for g in packed for i in g}
    units: list[dict] = []
    for g in packed:
        units.append({'members': g, 'm': widths[sol.ops[g[0]].id0],
                      'W': sum(widths[i] for i in g)})
    for i, op in enumerate(sol.ops):
        if (op.opcode == 8 and op.id0 >= 0 and ref_count[i] > 0
                and _uses_bram(widths[op.id0]) and i not in in_group
                and _selected(sol, i)):
            units.append({'members': [i], 'm': widths[op.id0], 'W': widths[i]})
    return units


def _eligible_bram_units(sol: CombLogic, widths: list[int], ref_count) -> tuple[list[dict], set[int]]:
    units = _bram_units(sol, widths, ref_count)
    if BRAM_SELECTION is None and BRAM_MIN_LUT_SAVING > 0:
        units = [unit for unit in units
                 if (1 << max(unit['m'] - 6, 0)) * unit['W'] >= BRAM_MIN_LUT_SAVING]

    emitted = {idx for unit in units for idx in unit['members']}
    fabric = {
        i for i in range(len(sol.ops))
        if ref_count[i] > 0
        and _is_bram_lookup_op(sol.ops, widths, i)
        and i not in emitted
    }
    return units, fabric


def _tiles_single(m: int, W: int) -> float:
    """Estimated Block-RAM tiles a lone (SDP) unit costs, best shape from the
    SDP menu, cascading in depth and width when the unit exceeds one primitive."""
    rows = 1 << m
    return min(ceil(rows / d) * ceil(W / w) * t for d, w, t in BRAM_SDP_CONFIGS)


def packed_table_cost(address_bits: int, output_widths: tuple[int, ...]) -> tuple[int, float]:
    """Return stored words and BRAM tiles for tables sharing one address."""
    if BRAM_PACKING_PLANNER not in ('greedy', 'dp', 'joint'):
        raise ValueError(f'unknown BRAM packing planner: {BRAM_PACKING_PLANNER}')
    rows = 1 << address_bits
    if BRAM_PACKING_PLANNER == 'joint':
        width = sum(output_widths)
        return (rows if output_widths else 0), _tiles_single(address_bits, width)

    words = []
    if BRAM_PACKING_PLANNER == 'dp':
        packable = tuple(width for width in output_widths if width <= BRAM_PACK_MAX_WIDTH)
        words.extend(width for width in output_widths if width > BRAM_PACK_MAX_WIDTH)
        for mask in _pack_widths_dp(address_bits, packable):
            words.append(sum(width for i, width in enumerate(packable) if mask & (1 << i)))
    else:
        current = 0
        for width in output_widths:
            if current and current + width > BRAM_PACK_MAX_WIDTH:
                words.append(current)
                current = 0
            if width > BRAM_PACK_MAX_WIDTH:
                words.append(width)
            else:
                current += width
        if current:
            words.append(current)

    return rows * len(words), float(sum(_tiles_single(address_bits, width) for width in words))


def _pair_config(ua: dict, ub: dict) -> dict | None:
    """Cheapest TDP configuration that fits units a and b in one primitive.
    """
    shared_ok = (ua['sig'] == ub['sig'] and ua['m'] == ub['m'] and ua['W'] == ub['W'])
    best = None
    for rows, wp, tiles in BRAM_TDP_CONFIGS:
        if shared_ok and ua['W'] <= wp and (1 << ua['m']) <= rows:
            meta = {'kind': 'shared', 'depth': 1 << ua['m'], 'offset_b': 0,
                    'w_out': ua['W'], 'tiles': tiles}
        elif ua['W'] <= wp and ub['W'] <= wp and (1 << ua['m']) + (1 << ub['m']) <= rows:
            meta = {'kind': 'stack', 'depth': (1 << ua['m']) + (1 << ub['m']),
                    'offset_b': 1 << ua['m'], 'w_out': max(ua['W'], ub['W']), 'tiles': tiles}
        else:
            continue
        if best is None or meta['tiles'] < best['tiles']:
            best = meta
    return best


def _match_bram_configs(units: list[dict]) -> tuple[list[dict], list[dict]]:
    if not units:
        return [], []

    cands = []
    for a in range(len(units)):
        for b in range(a + 1, len(units)):
            meta = _pair_config(units[a], units[b])
            if meta is None:
                continue
            if meta['tiles'] < units[a]['tiles1'] + units[b]['tiles1'] - 1e-9:
                cands.append((a, b, meta))

    if BRAM_PAIRING_PLANNER == 'greedy':
        cands.sort(key=lambda c: (
            c[2]['tiles'] - units[c[0]]['tiles1'] - units[c[1]]['tiles1'],
            c[0], c[1],
        ))
        used = [False] * len(units)
        pairs = []
        for a, b, meta in cands:
            if used[a] or used[b]:
                continue
            used[a] = used[b] = True
            pairs.append({'a': units[a], 'b': units[b], **meta})
        return [unit for i, unit in enumerate(units) if not used[i]], pairs
    if BRAM_PAIRING_PLANNER != 'ilp':
        raise ValueError(f'unknown BRAM pairing planner: {BRAM_PAIRING_PLANNER}')

    n_units = len(units)
    n_variables = n_units + len(cands)
    rows = list(range(n_units))
    cols = list(range(n_units))
    data = [1.0] * n_units
    for pair_idx, (a, b, _) in enumerate(cands, start=n_units):
        rows.extend((a, b))
        cols.extend((pair_idx, pair_idx))
        data.extend((1.0, 1.0))

    objective = np.asarray(
        [unit['tiles1'] for unit in units] + [meta['tiles'] for _, _, meta in cands]
    )
    assignment = coo_array((data, (rows, cols)), shape=(n_units, n_variables))
    result = milp(
        objective,
        integrality=np.ones(n_variables),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(assignment, 1, 1),
    )
    if not result.success:
        raise RuntimeError(result.message)

    sdp = [unit for i, unit in enumerate(units) if result.x[i] > 0.5]
    pairs = [
        {'a': units[a], 'b': units[b], **meta}
        for selected, (a, b, meta) in zip(result.x[n_units:], cands)
        if selected > 0.5
    ]
    return sdp, pairs


def _prepare_bram_units(sol: CombLogic, units: list[dict], widths: list[int]) -> None:
    for unit in units:
        unit['sig'] = sha256(_unit_memfile(sol, unit, widths).encode('utf-8')).hexdigest()
        unit['tiles1'] = _tiles_single(unit['m'], unit['W'])


def _joint_bram_plan(sol: CombLogic, units: list[dict], widths: list[int]) -> tuple[list[dict], list[dict]]:
    """Choose among candidate word partitions and SDP/TDP assignments together."""
    members = sorted(member for unit in units for member in unit['members'])
    if not members:
        return [], []

    groups: dict[tuple, list[int]] = {}
    for member in members:
        groups.setdefault(_bram_pack_key(sol, widths, member), []).append(member)

    options: list[tuple[int, list[int]]] = []
    word_units: list[dict] = []
    word_groups: list[int] = []
    word_ids: dict[tuple[int, ...], int] = {}
    for group_id, group in enumerate(groups.values()):
        m = widths[sol.ops[group[0]].id0]
        partitions = [[group]]
        caps = {
            word_width
            for depth, word_width, _tiles in BRAM_SDP_CONFIGS + BRAM_TDP_CONFIGS
            if (1 << m) <= depth
        }
        for cap in sorted(caps):
            packable = [member for member in group if widths[member] <= cap]
            partition_words = [[member] for member in group if widths[member] > cap]
            if packable:
                masks = _pack_widths_dp(m, tuple(widths[member] for member in packable), cap)
                partition_words.extend([
                    [member for bit, member in enumerate(packable) if mask & (1 << bit)]
                    for mask in masks
                ])
            partitions.append(partition_words)

        seen = set()
        for partition in partitions:
            key = tuple(sorted(tuple(word) for word in partition))
            if key in seen:
                continue
            seen.add(key)
            option = []
            for word_members in partition:
                word_key = tuple(word_members)
                if word_key not in word_ids:
                    word_ids[word_key] = len(word_units)
                    word_units.append({
                        'members': word_members,
                        'm': m,
                        'W': sum(widths[member] for member in word_members),
                    })
                    word_groups.append(group_id)
                option.append(word_ids[word_key])
            options.append((group_id, option))

    _prepare_bram_units(sol, word_units, widths)

    # Any two shallow words from different address groups fit one 1024x18 TDP RAM.
    # Count those matches instead of adding every equivalent pair to the ILP.
    pooled_words = {
        word_id
        for word_id, word in enumerate(word_units)
        if (1 << word['m']) <= BRAM_TDP_DEPTH // 2 and word['W'] <= BRAM_TDP_PORT_WIDTH
    }
    pair_candidates = []
    for word_a, unit_a in enumerate(word_units):
        for word_b, unit_b in enumerate(word_units[word_a + 1:], word_a + 1):
            if word_groups[word_a] == word_groups[word_b]:
                continue
            if word_a in pooled_words and word_b in pooled_words:
                continue
            meta = _pair_config(unit_a, unit_b)
            if meta is None or meta['tiles'] >= unit_a['tiles1'] + unit_b['tiles1'] - 1e-9:
                continue
            pair_candidates.append((word_a, word_b, meta))

    n_groups = len(groups)
    n_options = len(options)
    n_words = len(word_units)
    n_pairs = len(pair_candidates)
    word_col = n_options
    pooled_col = n_options + n_words
    pooled_ids = {word_id: pos for pos, word_id in enumerate(sorted(pooled_words))}
    pair_col = pooled_col + len(pooled_ids)
    pool_count_col = pair_col + n_pairs
    n_variables = pool_count_col + int(bool(pooled_ids))
    rows = []
    cols = []
    data = []
    lower = [1.0] * n_groups + [0.0] * n_words
    upper = lower.copy()

    for option_id, (group_id, option_words) in enumerate(options):
        rows.append(group_id)
        cols.append(option_id)
        data.append(1.0)
        for word_id in option_words:
            rows.append(n_groups + word_id)
            cols.append(option_id)
            data.append(-1.0)

    for word_id in range(n_words):
        rows.append(n_groups + word_id)
        cols.append(word_col + word_id)
        data.append(1.0)
        if word_id in pooled_ids:
            rows.append(n_groups + word_id)
            cols.append(pooled_col + pooled_ids[word_id])
            data.append(1.0)

    for pair_id, (word_a, word_b, _meta) in enumerate(pair_candidates):
        rows.extend((n_groups + word_a, n_groups + word_b))
        cols.extend((pair_col + pair_id, pair_col + pair_id))
        data.extend((1.0, 1.0))

    if pooled_ids:
        pool_row = n_groups + n_words
        for word_id, pos in pooled_ids.items():
            rows.append(pool_row)
            cols.append(pooled_col + pos)
            data.append(1.0)
        rows.append(pool_row)
        cols.append(pool_count_col)
        data.append(-2.0)
        lower.append(0.0)
        upper.append(0.0)

        for group_id in sorted({word_groups[word_id] for word_id in pooled_ids}):
            group_row = len(lower)
            for word_id, pos in pooled_ids.items():
                if word_groups[word_id] == group_id:
                    rows.append(group_row)
                    cols.append(pooled_col + pos)
                    data.append(1.0)
            rows.append(group_row)
            cols.append(pool_count_col)
            data.append(-1.0)
            lower.append(-np.inf)
            upper.append(0.0)

    # Prefer fewer memory units when tile costs tie.
    scale = len(members) + 1
    objective = np.asarray(
        [0.0] * n_options
        + [round(2 * word['tiles1']) * scale + 1 for word in word_units]
        + [0.0] * len(pooled_ids)
        + [round(2 * meta['tiles']) * scale + 1 for _, _, meta in pair_candidates]
        + ([scale + 1] if pooled_ids else [])
    )
    assignment = coo_array(
        (data, (rows, cols)),
        shape=(len(lower), n_variables),
    )
    upper_bounds = np.ones(n_variables)
    if pooled_ids:
        upper_bounds[pool_count_col] = len(pooled_ids) // 2
    result = milp(
        objective,
        integrality=np.ones(len(objective)),
        bounds=Bounds(0, upper_bounds),
        constraints=LinearConstraint(assignment, lower, upper),
    )
    if not result.success:
        raise RuntimeError(result.message)

    sdp = [
        word
        for selected, word in zip(result.x[word_col:pooled_col], word_units)
        if selected > 0.5
    ]
    pairs = [
        {'a': word_units[a], 'b': word_units[b], **meta}
        for selected, (a, b, meta) in zip(result.x[pair_col:pool_count_col], pair_candidates)
        if selected > 0.5
    ]

    by_group: dict[int, list[int]] = {}
    for word_id, pos in pooled_ids.items():
        if result.x[pooled_col + pos] > 0.5:
            by_group.setdefault(word_groups[word_id], []).append(word_id)
    while by_group:
        group_a, group_b = sorted(by_group, key=lambda group: len(by_group[group]))[-2:]
        word_a = by_group[group_a].pop()
        word_b = by_group[group_b].pop()
        if not by_group[group_a]:
            del by_group[group_a]
        if not by_group[group_b]:
            del by_group[group_b]
        meta = _pair_config(word_units[word_a], word_units[word_b])
        assert meta is not None
        pairs.append({'a': word_units[word_a], 'b': word_units[word_b], **meta})
    return sdp, pairs


def plan_bram_configs(sol: CombLogic, units: list[dict], widths: list[int]) -> tuple[list[dict], list[dict]]:
    """Assign BRAM units to SDP or TDP primitives."""
    if BRAM_PACKING_PLANNER == 'joint':
        return _joint_bram_plan(sol, units, widths)
    _prepare_bram_units(sol, units, widths)
    return _match_bram_configs(units)


_BRAM_PUMP_READS = 4
BRAM_PUMP_MODE = False
_BRAM_PUMP_STAGE_DELAY = 4


def _fits_one_sdp(u: dict) -> bool:
    return any((1 << u['m']) <= d and u['W'] <= w for d, w, _ in BRAM_SDP_CONFIGS)


def _pump_cfg_tiles(depth: int, wmax: int) -> float | None:
    best = None
    for rows, wp, t in BRAM_TDP_CONFIGS:
        if depth <= rows and wmax <= wp and (best is None or t < best):
            best = t
    return best


def plan_pumped_quads(sdp: list[dict], pairs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Merge compatible BRAM items into pumped primitives."""
    items: list[dict] = []
    passthrough: list[dict] = []
    for p in pairs:
        items.append({'members': [('pair', p)], 'reads': 2, 'depth': p['depth'],
                      'wmax': p['w_out'], 'tiles': p['tiles']})
    for u in sdp:
        if _fits_one_sdp(u):
            items.append({'members': [('single', u)], 'reads': 1, 'depth': 1 << u['m'],
                          'wmax': u['W'], 'tiles': u['tiles1']})
        else:
            passthrough.append(u)
    merged = True
    while merged:
        merged = False
        best = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a['reads'] + b['reads'] > _BRAM_PUMP_READS:
                    continue
                t = _pump_cfg_tiles(a['depth'] + b['depth'], max(a['wmax'], b['wmax']))
                if t is None:
                    continue
                value = a['tiles'] + b['tiles'] - t
                if value > 1e-9 and (best is None or value > best[0]):
                    best = (value, i, j, t)
        if best is not None:
            _, i, j, t = best
            a, b = items[i], items[j]
            items = [it for k, it in enumerate(items) if k not in (i, j)]
            items.append({'members': a['members'] + b['members'],
                          'reads': a['reads'] + b['reads'],
                          'depth': a['depth'] + b['depth'],
                          'wmax': max(a['wmax'], b['wmax']), 'tiles': t})
            merged = True
    return items, passthrough


def _pump_slots(item: dict) -> tuple[list[tuple[dict, int]], list[tuple[dict, int]], int]:
    """Return the read slots, stored images, and depth for a pumped item."""
    slots: list[tuple[dict, int]] = []
    images: list[tuple[dict, int]] = []
    off = 0
    for mk, obj in item['members']:
        if mk == 'pair' and obj['kind'] == 'shared':
            slots.append((obj['a'], off))
            slots.append((obj['b'], off))
            images.append((obj['a'], off))
            off += obj['depth']
        elif mk == 'pair':
            a, b = obj['a'], obj['b']
            slots.append((a, off))
            slots.append((b, off + (1 << a['m'])))
            images.append((a, off))
            images.append((b, off + (1 << a['m'])))
            off += obj['depth']
        else:
            slots.append((obj, off))
            images.append((obj, off))
            off += 1 << obj['m']
    return slots, images, off


def gen_pump_memfile(sol: CombLogic, item: dict, widths: list[int]) -> str:
    """Build the memory image for a pumped primitive."""
    _, images, _ = _pump_slots(item)
    ndigits = ceil(item['wmax'] / 4)
    lines: list[str] = []
    for unit, _off in images:
        for line in _unit_memfile(sol, unit, widths).split('\n'):
            lines.append('X' * ndigits if set(line) == {'X'} else line.zfill(ndigits))
    return '\n'.join(lines)


def get_pump_table_name_memfile(sol: CombLogic, item: dict, widths: list[int]) -> tuple[str, str]:
    memfile = gen_pump_memfile(sol, item, widths)
    hash_obj = sha256(memfile.encode('utf-8'))
    uuid = UUID(int=int(hash_obj.hexdigest()[:32], 16), version=4)
    return f'pump_table_{str(uuid)}.mem', memfile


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


def _unit_memfile(sol: CombLogic, unit: dict, widths: list[int]) -> str:
    """The .mem contents of one BRAM unit (single table or packed group)."""
    members = unit['members']
    if len(members) == 1:
        return gen_memfile(sol, sol.ops[members[0]])
    return gen_packed_memfile(sol, members, widths)


def gen_tdp_memfile(sol: CombLogic, pair: dict, widths: list[int]) -> str:
    ndigits = ceil(pair['w_out'] / 4)

    def rows(unit: dict) -> list[str]:
        out = []
        for line in _unit_memfile(sol, unit, widths).split('\n'):
            out.append('X' * ndigits if set(line) == {'X'} else line.zfill(ndigits))
        return out

    if pair['kind'] == 'shared':
        return '\n'.join(rows(pair['a']))
    return '\n'.join(rows(pair['a']) + rows(pair['b']))


def get_tdp_table_name_memfile(sol: CombLogic, pair: dict, widths: list[int]) -> tuple[str, str]:
    memfile = gen_tdp_memfile(sol, pair, widths)
    hash_obj = sha256(memfile.encode('utf-8'))
    uuid = UUID(int=int(hash_obj.hexdigest()[:32], 16), version=4)
    return f'tdp_table_{str(uuid)}.mem', memfile


def _bram_configs(sol: CombLogic, widths: list[int], ref_count):
    units, fabric = _eligible_bram_units(sol, widths, ref_count)
    if BRAM_ENABLE_TDP:
        sdp, pairs = plan_bram_configs(sol, units, widths)
    else:
        sdp, pairs = units, []
    pumps = []
    if BRAM_PUMP_MODE and BRAM_ENABLE_TDP:
        items, passthrough = plan_pumped_quads(sdp, pairs)
        sdp, pairs = list(passthrough), []
        for it in items:
            members = it['members']
            if len(members) == 1:
                mk, obj = members[0]
                (pairs if mk == 'pair' else sdp).append(obj)
                continue
            if it['reads'] <= 2:
                # Two singles fit a standard TDP primitive.
                assert all(mk == 'single' for mk, _ in members), members
                a, b = members[0][1], members[1][1]
                pairs.append({'a': a, 'b': b, 'kind': 'stack',
                              'depth': (1 << a['m']) + (1 << b['m']),
                              'offset_b': 1 << a['m'],
                              'w_out': max(a['W'], b['W']), 'tiles': it['tiles']})
                continue
            pumps.append(it)
    return sdp, pairs, pumps, fabric


def _stage_bram_plan(sol: CombLogic) -> tuple[bool, bool, float]:
    widths = [sum(op.qint.kif) for op in sol.ops]
    sdp, pairs, pumps, _ = _bram_configs(sol, widths, sol.ref_count)
    tiles = float(
        sum(_tiles_single(unit['m'], unit['W']) for unit in sdp)
        + sum(pair['tiles'] for pair in pairs)
        + sum(pump['tiles'] for pump in pumps)
    )
    return bool(sdp or pairs or pumps), bool(pumps), tiles


def _bram_emit_maps(sol: CombLogic, widths: list[int], ref_count, bram: bool):
    if not bram:
        return {}, {}, {}, set(), {}, set(), set()
    sdp, pairs, pumps, fabric = _bram_configs(sol, widths, ref_count)
    pump_owner: dict[int, dict] = {}
    pump_skip: set[int] = set()
    for it in pumps:
        slots, _images, _depth = _pump_slots(it)
        owner = slots[0][0]['members'][0]
        pump_owner[owner] = it
        for unit, _off in slots:
            for mm in unit['members']:
                if mm != owner:
                    pump_skip.add(mm)
    packed_owner = {u['members'][0]: u['members'] for u in sdp if len(u['members']) > 1}
    packed_members = {m: u['members'][0] for u in sdp if len(u['members']) > 1 for m in u['members']}
    tdp_owner = {p['a']['members'][0]: p for p in pairs}
    tdp_skip = {m for p in pairs for m in (p['a']['members'] + p['b']['members'])
                if m != p['a']['members'][0]}
    return packed_owner, packed_members, tdp_owner, tdp_skip, pump_owner, pump_skip, fabric


def _shift_adder_params(sol: CombLogic, idx: int, widths: list[int], kifs):
    op = sol.ops[idx]
    p0, p1 = kifs[op.id0], kifs[op.id1]
    bw0, bw1 = widths[op.id0], widths[op.id1]
    s0, f0, s1, f1 = int(p0[0]), p0[2], int(p1[0]), p1[2]
    shift = int(op.data) + f0 - f1
    dlsbs = max(f0, f1 - int(op.data)) - kifs[idx][2]
    in0_need = bw0 - shift if shift < 0 else bw0
    in1_need = bw1 + shift if shift > 0 else bw1
    extra = int(s0 != s1) * (int(op.opcode == 1) + 1)
    extra += int(op.opcode == 1 and s0 == s1)
    add_width = max(in0_need, in1_need) + extra + 1
    return bw0, bw1, s0, s1, widths[idx], dlsbs, shift, add_width


def _dsp_simd_groups(sol: CombLogic, dsp_ops: frozenset[int]):
    kifs = [op.qint.kif for op in sol.ops]
    widths = list(map(sum, kifs))
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in sorted(dsp_ops):
        op = sol.ops[idx]
        if op.opcode not in (0, 1):
            continue
        add_width = _shift_adder_params(sol, idx, widths, kifs)[-1]
        lane_width = 12 if add_width <= 12 else 24 if add_width <= 24 else 0
        if lane_width:
            buckets.setdefault((lane_width, op.opcode), []).append(idx)

    groups = []
    for (lane_width, opcode), members in buckets.items():
        capacity = 48 // lane_width
        for start in range(0, len(members), capacity):
            group = tuple(members[start:start + capacity])
            if len(group) > 1:
                groups.append((lane_width, opcode, group))
    return groups


def _extend_simd_operand(name: str, width: int, signed: int,
                         right_pad: int, lane_width: int) -> str:
    left_pad = lane_width - width - right_pad
    if left_pad < 0:
        raise ValueError(f'{width}-bit operand does not fit {lane_width}-bit SIMD lane')
    parts = []
    if left_pad:
        parts.append(f'{{{left_pad}{{{name}[{width - 1}]}}}}'
                     if signed else f"{left_pad}'b0")
    parts.append(name)
    if right_pad:
        parts.append(f"{right_pad}'b0")
    return parts[0] if len(parts) == 1 else f'{{{", ".join(parts)}}}'


def _simd_group_lines(sol: CombLogic, group_id: int, lane_width: int,
                      opcode: int, members: tuple[int, ...], widths: list[int],
                      kifs, print_latency: bool) -> list[str]:
    capacity = 48 // lane_width
    module = 'simd_adder_four12' if lane_width == 12 else 'simd_adder_two24'
    prefix = f'simd_{group_id}'
    ports = []
    declarations = []
    assignments = []
    for lane in range(capacity):
        if lane >= len(members):
            out = f'{prefix}_unused{lane}'
            declarations.append(f'wire [{lane_width - 1}:0] {out};')
            ports.extend((f'.a{lane}({lane_width}\'b0)',
                          f'.b{lane}({lane_width}\'b0)', f'.p{lane}({out})'))
            continue
        idx = members[lane]
        op = sol.ops[idx]
        bw0, bw1, s0, s1, bw, dlsbs, shift, _ = \
            _shift_adder_params(sol, idx, widths, kifs)
        a = _extend_simd_operand(f'v{op.id0}', bw0, s0,
                                 -shift if shift < 0 else 0, lane_width)
        b = _extend_simd_operand(f'v{op.id1}', bw1, s1,
                                 shift if shift > 0 else 0, lane_width)
        out = f'{prefix}_p{lane}'
        declarations.append(f'wire [{bw - 1}:0] v{idx};')
        declarations.append(f'wire [{lane_width - 1}:0] {out};')
        ports.extend((f'.a{lane}({a})', f'.b{lane}({b})', f'.p{lane}({out})'))
        line = f'assign v{idx}[{bw - 1}:0] = {out}[{bw - 1 + dlsbs}:{dlsbs}];'
        if print_latency:
            line += f' // {op.latency}'
        assignments.append(line)
    instance = f'{module} #({opcode}) op_{prefix} ({", ".join(ports)});'
    return declarations + [instance] + assignments


def ssa_gen(
    sol: CombLogic,
    neg_repo: dict[int, tuple[int, str]],
    print_latency: bool = False,
    bram: bool = True,
    dsp_ops: frozenset[int] = frozenset(),
) -> list[str]:
    ops = sol.ops
    kifs = [op.qint.kif for op in ops]
    widths = list(map(sum, kifs))
    inp_widths = sol.inp_kifs.sum(axis=0)
    _inp_widths = np.concat([[0], np.cumsum(inp_widths)])
    inp_idxs = np.stack([_inp_widths[1:] - 1, _inp_widths[:-1]], axis=1)

    lines: list[str] = []
    ref_count = sol.ref_count

    simd_groups = _dsp_simd_groups(sol, dsp_ops)
    simd_members = {idx for _, _, members in simd_groups for idx in members}
    simd_emit = {members[-1]: (group_id, lane_width, opcode, members)
                 for group_id, (lane_width, opcode, members) in enumerate(simd_groups)}

    # BRAM emission plan: SDP packed groups and TDP pairs
    packed_owner, packed_members, tdp_owner, tdp_skip, pump_owner, pump_skip, fabric = \
        _bram_emit_maps(sol, widths, ref_count, bram)
    # Align unpumped outputs with pumped lookups in this stage.
    _dly = f',{_BRAM_PUMP_STAGE_DELAY - 1}' if (BRAM_PUMP_MODE and pump_owner) else ''

    for i, op in enumerate(ops):
        if ref_count[i] == 0:
            continue

        bw = widths[i]
        v = f'v{i}[{bw - 1}:0]'
        _def = f'wire [{bw - 1}:0] v{i};'
        if bw == 0:
            continue
        if i in simd_members:
            if i in simd_emit:
                lines.extend(_simd_group_lines(
                    sol, *simd_emit[i], widths, kifs, print_latency))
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
                bw0, bw1, s0, s1, bw, dlsbs, shift, _ = \
                    _shift_adder_params(sol, i, widths, kifs)
                v0, v1 = f'v{op.id0}[{bw0 - 1}:0]', f'v{op.id1}[{bw1 - 1}:0]'

                params = f'{bw0},{bw1},{s0},{s1},{bw},{dlsbs},{shift},{op.opcode}'
                if i in dsp_ops:
                    params += ',"yes"'
                line = f'{_def} shift_adder #({params}) op_{i} ({v0},{v1},{v});'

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
                if (i in packed_members and packed_members[i] != i) or i in tdp_skip or i in pump_skip:
                    continue

                bw0_actual = widths[op.id0]

                if i in pump_owner:
                    item = pump_owner[i]
                    slots, _images, depth = _pump_slots(item)
                    w_out = item['wmax']
                    name = get_pump_table_name_memfile(sol, item, widths)[0]
                    declared: set[int] = set()
                    for unit, _off in slots:
                        for idx in unit['members']:
                            if idx not in declared:
                                declared.add(idx)
                                lines.append(f'wire [{widths[idx] - 1}:0] v{idx};')
                    if not 0 < len(slots) <= _BRAM_PUMP_READS:
                        raise ValueError(f'invalid pumped BRAM slot count: {len(slots)}')
                    # Mirror slot 0 when not all read ports are used.
                    full = list(slots) + [slots[0]] * (_BRAM_PUMP_READS - len(slots))
                    outs = [f'pump_o{si}_{i}' for si in range(_BRAM_PUMP_READS)]
                    for o in outs:
                        lines.append(f'wire [{w_out - 1}:0] {o};')
                    bws = [widths[sol.ops[u['members'][0]].id0] for u, _ in full]
                    offs = [o for _, o in full]
                    addrs = [f'v{sol.ops[u["members"][0]].id0}' for u, _ in full]
                    module_parameters = [*bws, w_out, depth, *offs[1:], f'"{name}"']
                    module_ports = ['clk', 'clk2x', *addrs, *outs]
                    lines.append(
                        f'lookup_table_bram_pumped #({",".join(map(str, module_parameters))}) '
                        f'op_pump_{i} ({", ".join(module_ports)});')
                    sliced: set[int] = set()
                    for si, (unit, _off) in enumerate(slots):
                        offset = 0
                        for idx in unit['members']:
                            bw_idx = widths[idx]
                            if idx not in sliced:
                                sliced.add(idx)
                                lines.append(
                                    f'assign v{idx}[{bw_idx - 1}:0] = {outs[si]}[{offset + bw_idx - 1}:{offset}];')
                            offset += bw_idx
                    continue

                if i in tdp_owner:
                    pair = tdp_owner[i]
                    ua, ub = pair['a'], pair['b']
                    ga, gb = ua['members'], ub['members']
                    bw_a = widths[sol.ops[ga[0]].id0]
                    bw_b = widths[sol.ops[gb[0]].id0]
                    w_out = pair['w_out']
                    name = get_tdp_table_name_memfile(sol, pair, widths)[0]
                    out_a, out_b = f'tdp_a_{i}', f'tdp_b_{i}'
                    for idx in ga + gb:
                        lines.append(f'wire [{widths[idx] - 1}:0] v{idx};')
                    lines.append(f'wire [{w_out - 1}:0] {out_a};')
                    lines.append(f'wire [{w_out - 1}:0] {out_b};')
                    lines.append(
                        f'lookup_table_bram_tdp #({bw_a},{bw_b},{w_out},{pair["depth"]},{pair["offset_b"]},"{name}"{_dly}) '
                        f'op_tdp_{i} (clk, v{sol.ops[ga[0]].id0}, v{sol.ops[gb[0]].id0}, {out_a}, {out_b});')
                    for grp, src in ((ga, out_a), (gb, out_b)):
                        offset = 0
                        for idx in grp:
                            bw_idx = widths[idx]
                            lines.append(f'assign v{idx}[{bw_idx - 1}:0] = {src}[{offset + bw_idx - 1}:{offset}];')
                            offset += bw_idx
                    continue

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
                    lines.append(f'lookup_table_bram #({bw0},{total_bw},"{name}"{_dly}) op_packed_{i} (clk, {addr}, {packed_v});')
                    offset = 0
                    for idx in group:
                        bw_idx = widths[idx]
                        lines.append(f'assign v{idx}[{bw_idx - 1}:0] = {packed_v}[{offset + bw_idx - 1}:{offset}];')
                        offset += bw_idx
                    continue

                if bram and _uses_bram(bw0_actual) and i not in fabric:
                    name = get_table_name_memfile(sol, op)[0]
                    line = f'{_def} lookup_table_bram #({bw0_actual},{bw},"{name}"{_dly}) op_{i} (clk, v{op.id0}, {v});'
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


def output_gen(sol: CombLogic, neg_repo: dict[int, tuple[int, str]], register_non_bram_outputs: bool = False,
               fabric: set[int] | None = None, register_depth: int = 1) -> list[str]:
    fabric = fabric or set()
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
        if register_non_bram_outputs and (idx in fabric or not _is_bram_lookup_op(sol.ops, op_widths, idx)):
            n_regs = register_depth
            regs = [f'model_out_delay_{i}'] if n_regs == 1 else \
                [f'model_out_delay_{i}_{t}' for t in range(n_regs)]
            for r in regs:
                lines.append(f'(* shreg_extract = "no" *) reg [{bw - 1}:0] {r};')
            lines.append(f'assign model_out[{i0}:{i1}] = {regs[-1]};')
            chain = [f'{regs[0]} <= {source};'] + [f'{regs[t]} <= {regs[t - 1]};' for t in range(1, n_regs)]
            lines.append(f'always @(posedge clk) begin {" ".join(chain)} end')
        else:
            lines.append(f'assign model_out[{i0}:{i1}] = {source};')
    return lines


def comb_logic_gen(
    sol: CombLogic,
    fn_name: str,
    print_latency: bool = False,
    timescale: str | None = None,
    bram: bool = True,
    dsp_ops: frozenset[int] = frozenset(),
):
    inp_bits = sol.inp_kifs.sum()
    out_bits = sol.out_kifs.sum()

    has_bram, has_pump = _stage_bram_usage(sol) if bram else (False, False)

    clk_port = ['    input clk,'] if has_bram else []
    if has_pump:
        clk_port.append('    input clk2x,')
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
    ssa_lines = ssa_gen(
        sol,
        neg_repo=neg_repo,
        print_latency=print_latency,
        bram=bram,
        dsp_ops=dsp_ops,
    )
    _op_widths = [sum(op.qint.kif) for op in sol.ops]
    *_, _fabric = _bram_emit_maps(sol, _op_widths, sol.ref_count, bram)
    register_depth = _BRAM_PUMP_STAGE_DELAY if has_pump else 1
    output_lines = output_gen(sol, neg_repo, register_non_bram_outputs=has_bram,
                              fabric=_fabric, register_depth=register_depth)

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
    packed_owner, packed_members, tdp_owner, tdp_skip, pump_owner, pump_skip, _fabric = \
        _bram_emit_maps(sol, widths, sol.ref_count, bram)

    mem_files = {}
    for i, op in enumerate(sol.ops):
        if not op.opcode == 8:
            continue
        if i in pump_owner:
            name, memfile = get_pump_table_name_memfile(sol, pump_owner[i], widths)
            mem_files[name] = memfile
            continue
        if i in pump_skip:
            continue  # emitted with the pumped owner's combined memfile
        if i in tdp_owner:
            name, memfile = get_tdp_table_name_memfile(sol, tdp_owner[i], widths)
            mem_files[name] = memfile
            continue
        if i in tdp_skip:
            continue  # emitted with the TDP owner's combined memfile
        if i in packed_members and packed_members[i] != i:
            continue  # emitted with the owner's packed memfile
        if i in packed_owner:
            name, memfile = get_packed_table_name_memfile(sol, packed_owner[i], widths)
            mem_files[name] = memfile
            continue
        name, memfile = get_table_name_memfile(sol, op)
        mem_files[name] = memfile
    return mem_files
