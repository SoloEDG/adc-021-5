"""Acceptance scenario: logical-batch admission over independently arriving sides.

Seed 124, 4096 logical occurrences across ten logical batches, four real
encoding processes, at most two unsealed batches at any time, five rounds.
Covers left/right reverse-order arrival, a seal racing the last message of its
batch, conflicting revisions, an empty valid batch, a worker-process failure
with retry, an expired batch, and capacity rejection. The distributed outcome
is checked against a reference that assembles the legal set once at seal time;
three optimizer steps of parameters and optimizer state must agree within
1e-11. Peak retained message state must not exceed a reference that stores
every raw message of a batch and assembles uniformly at seal time.

Writes benchmarks/out/logical_batch_report.json plus a JSONL disposition log
and the final training-state checkpoint. Exits nonzero when any check fails.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contrastive.logbatch import (BatchCoordinator, SideMessage,
                                  ADMITTED, UPDATED, SUPERSEDED, DUPLICATE,
                                  CONFLICT_DISCARDED, EXPIRED, REJECTED_CAPACITY,
                                  SEALED, EXPIRED_BATCH, vector_bytes)
from contrastive.state import State
from contrastive.engine import reference
from contrastive.checkpoint import save as save_checkpoint

SEED = 124
LEFT_DIM, RIGHT_DIM, HIDDEN, OUTPUT = 8, 6, 32, 16
WORLD, CAPACITY, ROUNDS = 4, 2, 5
TOLERANCE = 1e-11
BATCHES = ['lb_%02d' % i for i in range(10)]
SIZES = [410] * 6 + [409] * 4
OUT = Path(__file__).resolve().parent / 'out'


# --------------------------------------------------------------------- events
def build_events(seed=SEED):
    rng = random.Random(seed)
    prng = np.random.default_rng(seed)
    occ_ranges = {}
    start = 0
    for b, n in zip(BATCHES, SIZES):
        occ_ranges[b] = ['occ_%06d' % i for i in range(start, start + n)]
        start += n
    assert start == 4096, 'scenario covers exactly 4096 logical occurrences'

    def draw(side):
        return tuple(prng.normal(size=LEFT_DIM if side == 'left' else RIGHT_DIM))

    def make(batch, occ, side, rev):
        entity = '%s_%s' % ('img' if side == 'left' else 'txt', occ)
        return SideMessage(batch, occ, side, rev, entity, draw(side))

    meta = {'occ_ranges': occ_ranges, 'late': [], 'overflow': [], 'conflicts': [],
            'corrections': [], 'duplicates': [], 'expired_tail': [],
            'shared': [('occ_000100', 'lb_00', 'lb_02'), ('occ_003500', 'lb_08', 'lb_09')],
            'held_back': None, 'empty_batch': 'lb_03', 'expired_batch': 'lb_07',
            'crash_batch': 'lb_04'}
    events = []

    def base_messages(batch):
        return {occ: {'left': make(batch, occ, 'left', 1), 'right': make(batch, occ, 'right', 1)}
                for occ in occ_ranges[batch]}

    def plan_batch(batch, force_single=(), protect=(), drop=(),
                   single_rate=0.08, correction_rate=0.10, duplicate_rate=0.05):
        msgs = base_messages(batch)
        for occ, side in drop:
            msgs[occ].pop(side, None)
        occs = list(msgs)
        singles = set(force_single)
        pool = [o for o in occs if o not in singles and o not in protect]
        singles |= set(rng.sample(pool, int(single_rate * len(occs))))
        for o in singles:
            msgs[o].pop('right' if int(o[-1]) % 2 == 0 else 'left')
        complete = [o for o in occs if o not in singles and o not in protect]
        extra = []
        for o in rng.sample(complete, int(correction_rate * len(complete))):
            side = 'left' if int(o[-2]) % 2 == 0 else 'right'
            m = make(batch, o, side, 2)
            extra.append(m)
            meta['corrections'].append(m)
        rest = [o for o in complete if o not in {m.occurrence for m in extra}]
        for o in rng.sample(rest, int(duplicate_rate * len(rest))):
            side = 'left' if int(o[-1]) % 3 == 0 else 'right'
            extra.append(msgs[o][side])  # exact retransmission of an admitted message
            meta['duplicates'].append(msgs[o][side])
        return [m for o in occs for m in msgs[o].values()] + extra

    for r in range(ROUNDS):
        A, B = BATCHES[2 * r], BATCHES[2 * r + 1]
        stream, tail, post_shuffle = [], [], []
        if A == 'lb_00':
            stream += plan_batch(A, force_single=('occ_000100',))
            meta['late_source'] = None
        elif A == 'lb_02':
            conflict_occs = ['occ_%06d' % (820 + 10 * k) for k in range(24)]
            stream += plan_batch(A, protect=conflict_occs, drop=[(o, 'left') for o in conflict_occs])
            for o in conflict_occs:
                original = make(A, o, 'left', 1)
                conflict = SideMessage(A, o, 'left', 1, original.entity, draw('left'))
                correction = make(A, o, 'left', 2)
                post_shuffle += [original, conflict, correction]
                meta['conflicts'].append((original, conflict, correction))
            stream.append(make(A, 'occ_000100', 'right', 1))  # stray half of a lb_00 occurrence
        elif A == 'lb_04':
            stream += plan_batch(A)
        elif A == 'lb_06':
            stream += plan_batch(A)
        elif A == 'lb_08':
            stream += plan_batch(A, force_single=('occ_003500',))
        if B == 'lb_01':
            stream += plan_batch(B)
        elif B == 'lb_03':
            msgs = base_messages(B)
            for i, o in enumerate(occ_ranges[B]):
                msgs[o].pop('right' if i % 2 == 0 else 'left')  # no occurrence ever pairs
            stream += [m for o in msgs for m in msgs[o].values()]
        elif B == 'lb_05':
            stream += plan_batch(B, protect=('occ_002450',))
            held = None
            for m in stream:
                if m.batch == B and m.occurrence == 'occ_002450' and m.side == 'right':
                    held = m
            stream.remove(held)
            meta['held_back'] = held
        elif B == 'lb_07':
            planned = plan_batch(B)
            cut = int(0.6 * len(planned))
            stream += planned[:cut]
            meta['expired_tail'] += planned[cut:]
        elif B == 'lb_09':
            stream += plan_batch(B)
            stream.append(make(B, 'occ_003500', 'right', 1))  # stray half of a lb_08 occurrence
        if r == 0:
            for k in range(2):
                m = make('lb_overflow', 'of_%d' % k, 'left', 1)
                stream.append(m)
                meta['overflow'].append(m)
        if r == 4:
            for k in range(3):
                m = make('lb_overflow', 'of_%d' % (k + 2), 'left', 1)
                stream.append(m)
                meta['overflow'].append(m)
        rng.shuffle(stream)
        stream += post_shuffle
        events += [('message', m) for m in stream]
        # ---- round tail: seals, deadlines, late arrivals, replayed seals
        if r == 0:
            events.append(('seal', A, None, None))
            resent = next(m for m in stream if m.batch == A)  # retransmission of an admitted lb_00 message
            late = [make(A, 'occ_000200', 'left', 2), make(A, 'occ_000100', 'right', 1),
                    resent, make(A, 'occ_000200', 'left', 3)]
            meta['late'] += late
            events += [('message', m) for m in late]
            events.append(('seal', A, None, None))  # re-sent seal request
            events.append(('seal', A, None, None))
            events.append(('seal', B, None, None))
        elif r == 1:
            events.append(('seal', A, None, None))
            events.append(('seal', B, None, None))
        elif r == 2:
            events.append(('seal', A, 1, 'confirm'))  # an encoding process dies mid-commit
            events.append(('seal', B, None, None))
            events.append(('message', meta['held_back']))  # races the seal, loses
        elif r == 3:
            events.append(('seal', A, None, None))
            events.append(('expire', B))
            events += [('message', m) for m in meta['expired_tail']]
            events.append(('seal', B, None, None))
            extra = [make(B, 'occ_003000', 'left', 1), make(B, 'occ_003001', 'right', 2),
                     make(B, 'occ_003002', 'left', 1)]
            meta['expired_tail'] += extra
            events += [('message', m) for m in extra]
        elif r == 4:
            events.append(('seal', A, None, None))
            events.append(('seal', B, None, None))
        events.append(('round_end',))
    # Resolve message identities to arrival sequences.
    sequences = {}
    count = 0
    for ev in events:
        if ev[0] == 'message':
            sequences[id(ev[1])] = count
            count += 1
    meta['message_count'] = count
    for key in ('late', 'overflow', 'expired_tail', 'corrections', 'duplicates'):
        meta[key + '_seqs'] = [sequences[id(m)] for m in meta[key]]
    meta['conflict_seqs'] = [[sequences[id(m)] for m in triple] for triple in meta['conflicts']]
    meta['held_back_seq'] = sequences[id(meta['held_back'])]
    return events, meta


# ------------------------------------------------------- store-all reference
class RawArchive:
    """Reference point: keep every raw side message of each unsealed batch and
    assemble the valid set uniformly at seal time. Also re-derives every
    disposition independently, as a cross-check of the streaming rules."""

    def __init__(self, capacity):
        self.capacity = capacity
        self._open = {}
        self._terminal = {}
        self.dispositions = []
        self.valid = {}
        self.held = 0
        self.inflight = 0
        self.peak = 0

    def _tick(self):
        self.peak = max(self.peak, self.held + self.inflight)

    def message(self, m):
        if m.batch in self._terminal:
            result = EXPIRED
        else:
            b = self._open.get(m.batch)
            if b is None:
                if len(self._open) >= self.capacity:
                    result = REJECTED_CAPACITY
                    b = None
                else:
                    b = {'raw': [], 'best': {}}
                    self._open[m.batch] = b
            if b is not None:
                b['raw'].append(m)
                self.held += vector_bytes(m.vector)
                key = (m.occurrence, m.side)
                cur = b['best'].get(key)
                if cur is None:
                    b['best'][key] = (m.revision, m.entity, m.vector)
                    result = ADMITTED
                elif m.revision > cur[0]:
                    b['best'][key] = (m.revision, m.entity, m.vector)
                    result = UPDATED
                elif m.revision < cur[0]:
                    result = SUPERSEDED
                elif cur[1] == m.entity and cur[2] == m.vector:
                    result = DUPLICATE
                else:
                    result = CONFLICT_DISCARDED
        self.dispositions.append(result)
        self._tick()

    def seal(self, batch):
        b = self._open.pop(batch, None)
        if b is None:
            return
        best = {}
        for m in b['raw']:  # highest revision per side; first wins on ties
            key = (m.occurrence, m.side)
            cur = best.get(key)
            if cur is None or m.revision > cur.revision:
                best[key] = m
        occs = {}
        for (occ, side), m in best.items():
            occs.setdefault(occ, {})[side] = m
        entries = [(h['left'], h['right']) for occ, h in sorted(occs.items())
                   if 'left' in h and 'right' in h]
        self.inflight = sum(vector_bytes(l.vector) + vector_bytes(r.vector) for l, r in entries)
        self._tick()
        self.held -= sum(vector_bytes(m.vector) for m in b['raw'])
        self.inflight = 0
        self.valid[batch] = entries
        self._terminal[batch] = 'sealed'
        self._tick()

    def expire(self, batch):
        b = self._open.pop(batch, None)
        if b is not None:
            self.held -= sum(vector_bytes(m.vector) for m in b['raw'])
        self._terminal.setdefault(batch, 'expired')
        self._tick()


# ---------------------------------------------------------------------- run
def main():
    events, meta = build_events()
    state0 = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, OUTPUT, seed=21)
    coord = BatchCoordinator(world=WORLD, capacity=CAPACITY, state=state0,
                             timeout=30., retries=2)
    baseline = RawArchive(CAPACITY)
    outcomes = {}
    snapshots = {}
    seal_order = []
    round_peaks = []
    max_open = 0
    expired_growth = 0
    try:
        for ev in events:
            kind = ev[0]
            if kind == 'message':
                terminal_before = ev[1].batch in coord._terminal
                before = coord.held_bytes
                coord.admit(ev[1])
                baseline.message(ev[1])
                if terminal_before:
                    # A batch that is already terminal must not accumulate copies.
                    expired_growth = max(expired_growth, coord.held_bytes - before)
            elif kind == 'seal':
                _, batch, crash_rank, crash_phase = ev
                out = coord.seal(batch, crash_rank=crash_rank, crash_phase=crash_phase)
                outcomes.setdefault(batch, []).append(out)
                baseline.seal(batch)
                if batch not in seal_order and out.status == SEALED:
                    seal_order.append(batch)
                    import copy
                    snapshots[batch] = copy.deepcopy(coord.state)
            elif kind == 'expire':
                coord.expire(ev[1])
                baseline.expire(ev[1])
            elif kind == 'round_end':
                round_peaks.append(coord.peak_bytes)
            max_open = max(max_open, len(coord._open))
        final_state = coord.state
        final_held = coord.held_bytes
        system_peak = coord.peak_bytes
        dispositions = list(coord.dispositions)
        training_log = list(coord.training_log)
    finally:
        coord.close()

    checks = {}

    def check(name, ok, detail=''):
        checks[name] = {'pass': bool(ok), 'detail': detail}
        return ok

    # ---- disposition correspondence with the actual input
    check('disposition_per_input_message',
          len(dispositions) == meta['message_count'] == len(baseline.dispositions)
          and [d.sequence for d in dispositions] == list(range(meta['message_count'])),
          '%d dispositions for %d input messages' % (len(dispositions), meta['message_count']))
    mismatches = [i for i, d in enumerate(dispositions) if d.result != baseline.dispositions[i]]
    check('dispositions_match_independent_rules', not mismatches,
          'first mismatch at %s' % mismatches[:1])

    # ---- valid pairing lists match the assemble-at-seal reference exactly
    valid_ok = True
    for batch, entries in baseline.valid.items():
        out = outcomes[batch][0]
        got = [(e.pair.occurrence, e.left_revision, e.right_revision,
                tuple(e.pair.left), tuple(e.pair.right)) for e in out.valid]
        want = [(l.occurrence, l.revision, r.revision, tuple(l.vector), tuple(r.vector))
                for l, r in entries]
        valid_ok = valid_ok and got == want
    check('valid_pairings_match_reference', valid_ok)

    # ---- training consistency against the assemble-once reference (1e-11)
    ref_state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, OUTPUT, seed=21)
    step_diffs = []
    for batch in seal_order:
        out = outcomes[batch][0]
        if out.skipped:
            continue
        pairs = [e.pair for e in out.valid]
        ref_state, rep = reference(ref_state, pairs)
        got = snapshots[batch]
        diff = max(
            max(float(np.max(np.abs(got.params[k] - ref_state.params[k]))) for k in got.params),
            max(float(np.max(np.abs(got.m[k] - ref_state.m[k]))) for k in got.m),
            max(float(np.max(np.abs(got.v[k] - ref_state.v[k]))) for k in got.v),
            abs(got.log_scale - ref_state.log_scale),
            abs(got.scale_m - ref_state.scale_m),
            abs(got.scale_v - ref_state.scale_v),
            abs(out.loss - rep['loss']),
            max(float(np.max(np.abs(out.gradients[k] - rep['gradients'][k]))) for k in out.gradients))
        step_diffs.append((batch, out.step, diff))
    check('three_step_state_within_1e-11',
          all(d <= TOLERANCE for _, s, d in step_diffs if s <= 3) and len(step_diffs) >= 3,
          '; '.join('%s step %d: %.3e' % t for t in step_diffs[:3]))
    check('all_steps_state_within_1e-11', all(d <= TOLERANCE for _, _, d in step_diffs),
          'worst %.3e' % max(d for _, _, d in step_diffs))

    # ---- idempotent re-seal: replays never advance Adam
    first, replays = outcomes['lb_00'][0], outcomes['lb_00'][1:]
    check('reseal_is_replay_without_adam',
          all(r.replayed and r.digest == first.digest and r.step == first.step for r in replays)
          and len(replays) == 2 and snapshots['lb_00'].step == 1)

    # ---- late and higher-revision messages after seal get an explicit expired result
    late_results = [dispositions[s].result for s in meta['late_seqs']]
    check('late_messages_expired', all(r == EXPIRED for r in late_results), str(late_results))

    # ---- seal racing the last message of its batch
    held = meta['held_back']
    check('seal_races_last_message',
          dispositions[meta['held_back_seq']].result == EXPIRED
          and all(e.pair.occurrence != held.occurrence for e in outcomes['lb_05'][0].valid),
          'occ_002450 excluded from lb_05')

    # ---- conflicting revisions: highest complete revision wins, correction not blocked
    conflict_ok = True
    for (original, conflict, correction), seqs in zip(meta['conflicts'], meta['conflict_seqs']):
        results = [dispositions[s].result for s in seqs]
        entry = [e for e in outcomes['lb_02'][0].valid if e.pair.occurrence == original.occurrence]
        conflict_ok = conflict_ok and results == [ADMITTED, CONFLICT_DISCARDED, UPDATED] \
            and len(entry) == 1 and entry[0].left_revision == 2
    check('conflict_resolution_allows_correction', conflict_ok,
          '%d conflict occurrences' % len(meta['conflicts']))

    # ---- corrections land in the valid set at their highest revision
    corrections_ok = all(
        (lambda e: e is None or (e.left_revision if m.side == 'left' else e.right_revision) == 2)(
            next((x for x in outcomes[m.batch][0].valid if x.pair.occurrence == m.occurrence), None))
        for m in meta['corrections'])
    check('highest_revision_in_valid_set', corrections_ok,
          '%d corrections' % len(meta['corrections']))

    # ---- empty valid batch: sealed without any optimizer update
    empty = outcomes[meta['empty_batch']][0]
    before_empty = snapshots['lb_02'].fingerprint()
    check('empty_valid_batch_no_update',
          empty.status == SEALED and empty.skipped and empty.valid == []
          and empty.step == snapshots['lb_02'].step
          and snapshots['lb_03'].fingerprint() == before_empty)

    # ---- expired batch: terminal, no copies accumulate, seal is a no-op
    tail_results = {dispositions[s].result for s in meta['expired_tail_seqs']}
    check('expired_batch_semantics',
          outcomes[meta['expired_batch']][0].status == EXPIRED_BATCH
          and tail_results == {EXPIRED} and expired_growth == 0,
          'tail results %s, growth %d' % (tail_results, expired_growth))

    # ---- no half record of an old batch is spliced onto a new batch's occurrence
    splice_ok = all(
        all(e.pair.occurrence != occ for e in outcomes[a][0].valid)
        and all(e.pair.occurrence != occ for e in outcomes[b][0].valid)
        for occ, a, b in meta['shared'])
    check('no_cross_batch_half_splicing', splice_ok)

    # ---- capacity: a third unsealed batch is rejected explicitly
    overflow_results = {dispositions[s].result for s in meta['overflow_seqs']}
    check('capacity_rejection', overflow_results == {REJECTED_CAPACITY} and max_open <= CAPACITY,
          'max concurrent unsealed batches %d' % max_open)

    # ---- worker failure retries and commits exactly once
    crashed = outcomes[meta['crash_batch']][0]
    check('worker_failure_retried_once',
          crashed.attempts == 2 and crashed.status == SEALED
          and len([t for t in training_log if t['batch'] == meta['crash_batch']]) == 1,
          'attempts %d' % crashed.attempts)
    pids = {p for o in outcomes.values() for out in o for p in out.worker_pids}
    check('four_real_encoding_processes',
          all(len(set(out.worker_pids)) == WORLD for outs in outcomes.values() for out in outs
              if out.worker_pids) and os.getpid() not in pids and len(pids) >= WORLD,
          '%d distinct worker pids' % len(pids))

    # ---- reverse-order arrivals still pair
    first_side = {}
    for ev in events:
        if ev[0] == 'message' and ev[1].batch in outcomes and outcomes[ev[1].batch][0].status == SEALED:
            first_side.setdefault((ev[1].batch, ev[1].occurrence), set()).add(ev[1].side)
    reverse = 0
    seen = {}
    for ev in events:
        if ev[0] != 'message':
            continue
        m = ev[1]
        key = (m.batch, m.occurrence)
        if key not in seen:
            seen[key] = m.side
        elif seen[key] != m.side and m.side == 'left':
            reverse += 1
    paired_reverse = sum(
        1 for (batch, occ), side in seen.items()
        if side == 'right' and batch in outcomes and outcomes[batch][0].status == SEALED
        and any(e.pair.occurrence == occ for e in outcomes[batch][0].valid))
    check('reverse_order_arrivals_paired', paired_reverse > 0,
          '%d occurrences arrived right-side-first and were paired' % paired_reverse)

    # ---- memory: streaming peak never exceeds the store-all reference
    check('peak_state_within_store_all_reference',
          system_peak <= baseline.peak,
          'system %d vs reference %d bytes' % (system_peak, baseline.peak))
    check('no_retention_after_terminal', final_held == 0 and baseline.held == 0,
          'final held %d / reference %d' % (final_held, baseline.held))

    # ---- occurrence census
    distinct = {o for occs in meta['occ_ranges'].values() for o in occs}
    check('occurrence_census', len(distinct) == 4096, '%d distinct occurrences' % len(distinct))

    # ------------------------------------------------------------------ report
    OUT.mkdir(exist_ok=True)
    disp_path = OUT / 'logical_batch_dispositions.jsonl'
    with disp_path.open('w') as f:
        for d in dispositions:
            f.write(json.dumps(d.__dict__) + '\n')
    by_result = {}
    for d in dispositions:
        by_result[d.result] = by_result.get(d.result, 0) + 1
    report = {
        'scenario': {'seed': SEED, 'occurrences': 4096, 'batches': BATCHES, 'rounds': ROUNDS,
                     'world': WORLD, 'capacity': CAPACITY, 'tolerance': TOLERANCE},
        'valid_pairings': {b: [{'occurrence': e.pair.occurrence, 'left_id': e.pair.left_id,
                                'right_id': e.pair.right_id, 'left_revision': e.left_revision,
                                'right_revision': e.right_revision} for e in outcomes[b][0].valid]
                           for b in seal_order},
        'batch_outcomes': {b: [{'status': o.status, 'digest': o.digest, 'loss': o.loss,
                                'step': o.step, 'attempts': o.attempts, 'replayed': o.replayed,
                                'skipped': o.skipped, 'worker_pids': list(o.worker_pids),
                                'state_fingerprint': o.state_fingerprint}
                               for o in outs] for b, outs in outcomes.items()},
        'dispositions': {'total': len(dispositions), 'by_result': by_result,
                         'path': str(disp_path)},
        'training': {'steps': training_log,
                     'final_step': final_state.step,
                     'final_state_fingerprint': final_state.fingerprint(),
                     'gradients': {str(t['step']): {k: v.tolist() for k, v in
                                   outcomes[t['batch']][0].gradients.items()}
                                   for t in training_log}},
        'step_differences': [{'batch': b, 'step': s, 'max_abs_diff': d} for b, s, d in step_diffs],
        'memory': {'system_peak_bytes': system_peak, 'baseline_peak_bytes': baseline.peak,
                   'round_peaks': round_peaks, 'final_held_bytes': final_held},
        'checks': checks,
    }
    save_checkpoint(str(OUT / 'logical_batch_final_state.json'), final_state)
    report_path = OUT / 'logical_batch_report.json'
    report_path.write_text(json.dumps(report, indent=1))
    passed = sum(1 for c in checks.values() if c['pass'])
    print(json.dumps({'checks_passed': '%d/%d' % (passed, len(checks)),
                      'messages': meta['message_count'],
                      'dispositions': by_result,
                      'steps': final_state.step,
                      'system_peak_bytes': system_peak,
                      'baseline_peak_bytes': baseline.peak,
                      'worst_step_diff': max(d for _, _, d in step_diffs),
                      'report': str(report_path)}, indent=1))
    for name, c in checks.items():
        if not c['pass']:
            print('FAIL %s: %s' % (name, c['detail']))
    return 0 if passed == len(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
