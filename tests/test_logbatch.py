import unittest
import zlib
import numpy as np
from contrastive.logbatch import (BatchCoordinator, SideMessage,
                                  ADMITTED, UPDATED, SUPERSEDED, DUPLICATE,
                                  CONFLICT_DISCARDED, EXPIRED, REJECTED_CAPACITY,
                                  REJECTED_INVALID, SEALED, EXPIRED_BATCH, UNKNOWN_BATCH,
                                  valid_entries)
from contrastive.state import State
from contrastive.engine import reference

LEFT_DIM, RIGHT_DIM = 3, 4


def msg(batch, occ, side, rev, vector, entity=None):
    return SideMessage(batch, occ, side, rev, entity or '%s_%s' % (side, occ), tuple(vector))


def side_vector(batch, occ, side, rev, salt=0):
    dim = LEFT_DIM if side == 'left' else RIGHT_DIM
    key = '|'.join([batch, occ, side, str(rev), str(salt)]).encode()
    rng = np.random.default_rng(zlib.crc32(key))
    return tuple(rng.normal(size=dim))


def pair_messages(batch, occ, rev=1, salt=0):
    return (msg(batch, occ, 'left', rev, side_vector(batch, occ, 'left', rev, salt)),
            msg(batch, occ, 'right', rev, side_vector(batch, occ, 'right', rev, salt)))


def fresh_state():
    return State.fresh(LEFT_DIM, RIGHT_DIM, 5, 2, seed=11)


def max_diff(a, b):
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in a)


class Admission(unittest.TestCase):
    def setUp(self):
        self.c = BatchCoordinator(world=2, capacity=2)

    def tearDown(self):
        self.c.close()

    def test_revision_lifecycle(self):
        c = self.c
        self.assertEqual(c.admit(msg('b', 'o', 'left', 1, (1., 2., 3.))).result, ADMITTED)
        self.assertEqual(c.admit(msg('b', 'o', 'left', 1, (1., 2., 3.))).result, DUPLICATE)
        self.assertEqual(c.admit(msg('b', 'o', 'left', 0, (9., 9., 9.))).result, SUPERSEDED)
        self.assertEqual(c.admit(msg('b', 'o', 'left', 1, (4., 5., 6.))).result, CONFLICT_DISCARDED)
        # A conflict leaves no half-pairing that blocks a normal correction.
        self.assertEqual(c.admit(msg('b', 'o', 'left', 2, (7., 8., 9.))).result, UPDATED)
        self.assertEqual(valid_entries(c._open['b']), [])  # right missing: whole pair excluded
        c.admit(msg('b', 'o', 'right', 1, (1., 2., 3., 4.)))
        entries = valid_entries(c._open['b'])
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].left_revision, 2)
        self.assertEqual(tuple(entries[0].pair.left), (7., 8., 9.))

    def test_reverse_order_arrival(self):
        c = self.c
        left, right = pair_messages('b', 'o')
        self.assertEqual(c.admit(right).result, ADMITTED)  # right side first
        self.assertEqual(c.admit(left).result, ADMITTED)
        entries = valid_entries(c._open['b'])
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].pair.occurrence, 'o')

    def test_capacity_and_reopen(self):
        c = self.c
        c.admit(msg('b1', 'o', 'left', 1, (1., 2., 3.)))
        c.admit(msg('b2', 'o', 'left', 1, (1., 2., 3.)))
        self.assertEqual(c.admit(msg('b3', 'o', 'left', 1, (1., 2., 3.))).result, REJECTED_CAPACITY)
        c.expire('b1')
        self.assertEqual(c.admit(msg('b3', 'o', 'left', 1, (1., 2., 3.))).result, ADMITTED)

    def test_cross_batch_isolation(self):
        c = self.c
        c.admit(msg('b1', 'shared', 'left', 1, (1., 2., 3.)))
        c.admit(msg('b2', 'shared', 'right', 1, (1., 2., 3., 4.)))
        # A half record of an old batch is never spliced onto the same-named
        # occurrence of a new batch.
        self.assertEqual(valid_entries(c._open['b1']), [])
        self.assertEqual(valid_entries(c._open['b2']), [])

    def test_invalid_messages(self):
        c = self.c
        self.assertEqual(c.admit(SideMessage('b', 'o', 'left', 1, 'e', (float('nan'), 1., 2.))).result,
                         REJECTED_INVALID)
        self.assertEqual(c.admit(SideMessage('b', 'o', 'middle', 1, 'e', (1.,))).result, REJECTED_INVALID)
        self.assertEqual(c.admit(SideMessage('b', 'o', 'left', -1, 'e', (1., 2., 3.))).result, REJECTED_INVALID)
        self.assertNotIn('b', c._open)
        self.assertEqual(c.admit(msg('b', 'o', 'left', 1, (1., 2., 3.))).result, ADMITTED)
        # Dimensions are fixed by the first well-formed message per side.
        self.assertEqual(c.admit(msg('b', 'o', 'left', 1, (1., 2., 3., 4.))).result, REJECTED_INVALID)

    def test_disposition_per_input(self):
        c = self.c
        inputs = [msg('b', 'o%d' % i, s, 1, (1., 2., 3.) if s == 'left' else (1., 2., 3., 4.))
                  for i in range(5) for s in ('left', 'right')]
        for m in inputs:
            c.admit(m)
        self.assertEqual(len(c.dispositions), len(inputs))
        self.assertEqual([d.sequence for d in c.dispositions], list(range(len(inputs))))
        self.assertTrue(all(d.result == ADMITTED for d in c.dispositions))

    def test_expire_is_terminal_and_stores_nothing(self):
        c = self.c
        c.admit(msg('b', 'o', 'left', 1, (1., 2., 3.)))
        self.assertGreater(c.held_bytes, 0)
        c.expire('b')
        self.assertEqual(c.held_bytes, 0)
        for rev in (1, 2, 3):
            self.assertEqual(c.admit(msg('b', 'o', 'right', rev, (1., 2., 3., 4.))).result, EXPIRED)
        self.assertEqual(c.held_bytes, 0)  # an expired batch accumulates no message copies
        self.assertEqual(c.seal('b').status, EXPIRED_BATCH)
        self.assertEqual(c.seal('missing').status, UNKNOWN_BATCH)


class Sealing(unittest.TestCase):
    def make_coordinator(self, **kw):
        kw.setdefault('timeout', 20.)
        c = BatchCoordinator(world=4, capacity=2, state=fresh_state(), **kw)
        self.addCleanup(c.close)
        return c

    def fill(self, c, batch, occs):
        for occ in occs:
            for m in pair_messages(batch, occ):
                c.admit(m)

    def test_seal_trains_once_and_replays(self):
        c = self.make_coordinator()
        self.fill(c, 'b', ['o1', 'o2', 'o3'])
        before = c.state.fingerprint()
        out = c.seal('b')
        self.assertEqual(out.status, SEALED)
        self.assertEqual(out.step, 1)
        self.assertEqual(len(set(out.worker_pids)), 4)
        self.assertNotEqual(c.state.fingerprint(), before)
        again = c.seal('b')
        self.assertTrue(again.replayed)
        self.assertEqual(again.digest, out.digest)
        self.assertEqual(c.state.step, 1)  # a re-sent seal never advances Adam

    def test_empty_valid_batch_skips_update(self):
        c = self.make_coordinator()
        c.admit(msg('b', 'o1', 'left', 1, (1., 2., 3.)))
        c.admit(msg('b', 'o2', 'right', 1, (1., 2., 3., 4.)))
        before = c.state.fingerprint()
        out = c.seal('b')
        self.assertEqual(out.status, SEALED)
        self.assertTrue(out.skipped)
        self.assertEqual(out.valid, [])
        self.assertEqual(c.state.fingerprint(), before)
        self.assertEqual(c.state.step, 0)

    def test_late_message_after_seal_is_expired(self):
        c = self.make_coordinator()
        self.fill(c, 'b', ['o1', 'o2'])
        out = c.seal('b')
        self.assertEqual(len(out.valid), 2)
        self.assertEqual(c.admit(msg('b', 'o3', 'left', 1, (1., 2., 3.))).result, EXPIRED)
        self.assertEqual(c.admit(msg('b', 'o1', 'left', 5, (9., 9., 9.))).result, EXPIRED)
        self.assertEqual(c.held_bytes, 0)

    def test_worker_crash_before_confirm_retries(self):
        c = self.make_coordinator()
        self.fill(c, 'b', ['o1', 'o2', 'o3', 'o4'])
        before = c.state.fingerprint()
        out = c.seal('b', crash_rank=1, crash_phase='confirm')
        self.assertEqual(out.status, SEALED)
        self.assertEqual(out.attempts, 2)
        self.assertEqual(c.state.step, 1)  # exactly one commit despite the failed attempt
        self.assertNotEqual(c.state.fingerprint(), before)

    def test_no_commit_without_unanimous_confirm(self):
        c = self.make_coordinator(retries=0)
        self.fill(c, 'b', ['o1', 'o2'])
        before = c.state.fingerprint()
        with self.assertRaises(RuntimeError):
            c.seal('b', crash_rank=2, crash_phase='confirm')
        # A single process that saw paired data must not advance the model.
        self.assertEqual(c.state.fingerprint(), before)
        self.assertEqual(c.state.step, 0)
        self.assertIn('b', c._open)  # the batch stays open for a normal retry
        out = c.seal('b')
        self.assertEqual(out.status, SEALED)
        self.assertEqual(c.state.step, 1)

    def test_three_steps_match_reference(self):
        c = self.make_coordinator()
        ref = fresh_state()
        for batch, occs in [('b1', ['a', 'b', 'c']), ('b2', ['d', 'e']), ('b3', ['f', 'g', 'h', 'i'])]:
            self.fill(c, batch, occs)
            # one single-sided occurrence: excluded from pairing and candidates
            c.admit(msg(batch, 'half', 'left', 1, side_vector(batch, 'half', 'left', 1)))
            out = c.seal(batch)
            pairs = [e.pair for e in out.valid]
            ref, rep = reference(ref, pairs)
            self.assertLessEqual(abs(out.loss - rep['loss']), 1e-11)
            self.assertLessEqual(max_diff(out.gradients, rep['gradients']), 1e-11)
            self.assertLessEqual(max_diff(c.state.params, ref.params), 1e-11)
            self.assertLessEqual(max_diff(c.state.m, ref.m), 1e-11)
            self.assertLessEqual(max_diff(c.state.v, ref.v), 1e-11)
            self.assertLessEqual(abs(c.state.log_scale - ref.log_scale), 1e-11)
            self.assertLessEqual(abs(c.state.scale_m - ref.scale_m), 1e-11)
            self.assertLessEqual(abs(c.state.scale_v - ref.scale_v), 1e-11)

    def test_valid_set_uses_highest_complete_revisions(self):
        c = self.make_coordinator()
        left, right = pair_messages('b', 'o1')
        c.admit(left)
        c.admit(right)
        c.admit(msg('b', 'o1', 'left', 1, side_vector('b', 'o1', 'left', 1, salt=9)))  # conflict
        c.admit(msg('b', 'o1', 'left', 2, side_vector('b', 'o1', 'left', 2)))          # correction
        c.admit(msg('b', 'o1', 'right', 3, side_vector('b', 'o1', 'right', 3)))        # correction
        out = c.seal('b')
        self.assertEqual(len(out.valid), 1)
        entry = out.valid[0]
        self.assertEqual((entry.left_revision, entry.right_revision), (2, 3))
        ref, rep = reference(fresh_state(), [entry.pair])
        self.assertLessEqual(abs(out.loss - rep['loss']), 1e-11)


if __name__ == '__main__':
    unittest.main()
