"""Logical-batch admission and sealed training for independently arriving sides.

Upstream delivers the left and right half of an occurrence independently. Every
side message carries the occurrence identity, the logical batch identity and a
revision number. At most ``capacity`` logical batches stay unsealed at any time.

Sealing freezes the valid set of a batch: an occurrence enters the forward
pairing and the global candidate set only when both sides are present, and each
side contributes its highest admitted revision; an occurrence missing either
side is excluded as a whole pair. The frozen set is confirmed by every encoding
process before any gradient is produced, and the optimizer commits exactly once
per sealed batch. Re-sent seal requests replay the published outcome without
advancing Adam. Messages that arrive after a batch turns terminal receive an
explicit expired result and are never stored, so expired batches accumulate no
message copies. A half record admitted under one batch is never spliced onto a
same-named occurrence of another batch: halves are scoped to their batch.
"""
from dataclasses import dataclass, replace
import hashlib
import multiprocessing as mp
import os
import struct
import numpy as np
from .pairs import Pair
from .schedule import shard, balanced
from .towers import encode, pullback
from .objective import anchor_loss
from .gradients import collect, owned, parameter_sum
from .state import commit
from .transport import Session

LEFT, RIGHT = 'left', 'right'
SIDES = (LEFT, RIGHT)

# Per-message admission results.
ADMITTED = 'admitted'                    # new half stored for an open batch
UPDATED = 'updated'                      # higher revision replaced the stored half
SUPERSEDED = 'superseded'                # lower revision than the stored half; dropped
DUPLICATE = 'duplicate'                  # identical revision and content; dropped
CONFLICT_DISCARDED = 'conflict_discarded'  # same revision, different content; stored half kept
EXPIRED = 'expired'                      # batch already terminal; never stored
REJECTED_CAPACITY = 'rejected_capacity'  # unknown batch while every slot is unsealed
REJECTED_INVALID = 'rejected_invalid'    # malformed message; never stored

SEALED = 'sealed'
EXPIRED_BATCH = 'expired'
UNKNOWN_BATCH = 'unknown'


@dataclass(frozen=True)
class SideMessage:
    """One independently delivered half of an occurrence."""
    batch: str
    occurrence: str
    side: str
    revision: int
    entity: str
    vector: tuple


@dataclass(frozen=True)
class Disposition:
    """Admission result for exactly one input message, in arrival order."""
    sequence: int
    batch: str
    occurrence: str
    side: str
    revision: int
    result: str


@dataclass(frozen=True)
class ValidEntry:
    """One sealed pair: both sides ready, each at its highest admitted revision."""
    pair: Pair
    left_revision: int
    right_revision: int


def vector_bytes(vector):
    return 8 * len(vector)


def entry_bytes(entry):
    return vector_bytes(entry.pair.left) + vector_bytes(entry.pair.right)


def shard_digest(entries):
    h = hashlib.sha256()
    h.update(struct.pack('<q', len(entries)))
    for e in entries:
        p = e.pair
        for text in (p.occurrence, p.left_id, p.right_id):
            h.update(text.encode())
            h.update(b'\0')
        h.update(struct.pack('<q', e.left_revision))
        h.update(struct.pack('<q', e.right_revision))
        h.update(np.asarray(p.left, dtype='<f8').tobytes())
        h.update(np.asarray(p.right, dtype='<f8').tobytes())
    return h.hexdigest()


def combine_digest(digests):
    h = hashlib.sha256()
    h.update(struct.pack('<q', len(digests)))
    for d in digests:
        h.update(d.encode())
    return h.hexdigest()


def batch_digest(batch, combined):
    h = hashlib.sha256()
    h.update(batch.encode())
    h.update(b'\0')
    h.update(combined.encode())
    return h.hexdigest()


def _well_formed(m):
    if not all(isinstance(x, str) and x for x in (m.batch, m.occurrence, m.entity)):
        return False
    if m.side not in SIDES:
        return False
    if not isinstance(m.revision, int) or isinstance(m.revision, bool) or m.revision < 0:
        return False
    if not isinstance(m.vector, (tuple, list)) or not m.vector:
        return False
    try:
        return bool(np.isfinite(np.asarray(m.vector, dtype=float)).all())
    except (TypeError, ValueError):
        return False


def _well_formed(m):
    if not all(isinstance(x, str) and x for x in (m.batch, m.occurrence, m.entity)):
        return False
    if m.side not in SIDES:
        return False
    if not isinstance(m.revision, int) or isinstance(m.revision, bool) or m.revision < 0:
        return False
    if not isinstance(m.vector, (tuple, list)) or not m.vector:
        return False
    try:
        return bool(np.isfinite(np.asarray(m.vector, dtype=float)).all())
    except (TypeError, ValueError):
        return False


class _Half:
    __slots__ = ('revision', 'entity', 'vector')

    def __init__(self, revision, entity, vector):
        self.revision = revision
        self.entity = entity
        self.vector = vector


class _Batch:
    """Halves admitted under one logical batch. Never shared across batches."""

    def __init__(self):
        self.halves = {}
        self.held = 0

    def admit(self, m):
        occ = self.halves.get(m.occurrence)
        if occ is None:
            occ = {}
            self.halves[m.occurrence] = occ
        cur = occ.get(m.side)
        if cur is None:
            occ[m.side] = _Half(m.revision, m.entity, m.vector)
            return ADMITTED, vector_bytes(m.vector)
        if m.revision > cur.revision:
            delta = vector_bytes(m.vector) - vector_bytes(cur.vector)
            occ[m.side] = _Half(m.revision, m.entity, m.vector)
            return UPDATED, delta
        if m.revision < cur.revision:
            return SUPERSEDED, 0
        if cur.entity == m.entity and tuple(cur.vector) == tuple(m.vector):
            return DUPLICATE, 0
        # Equal revision with different content: keep the admitted half and drop
        # the conflicting copy, so no half-pairing is left behind that could
        # block a normal correction; a later higher revision still replaces it.
        return CONFLICT_DISCARDED, 0


def valid_entries(batch):
    """Frozen valid set: both sides ready, highest admitted revision per side."""
    out = []
    for occurrence in sorted(batch.halves):
        halves = batch.halves[occurrence]
        if LEFT in halves and RIGHT in halves:
            left, right = halves[LEFT], halves[RIGHT]
            out.append(ValidEntry(
                Pair(occurrence, left.entity, right.entity, tuple(left.vector), tuple(right.vector)),
                left.revision, right.revision))
    return out


@dataclass
class SealOutcome:
    """Published result of sealing one logical batch."""
    batch: str
    status: str                 # SEALED | EXPIRED_BATCH | UNKNOWN_BATCH
    digest: str
    valid: list                 # list[ValidEntry], canonical occurrence order
    loss: float
    gradients: dict
    scale_gradient: float
    step: int                   # optimizer step count after this seal
    skipped: bool = False       # empty valid set: sealed without an update
    replayed: bool = False      # served from the published outcome, no new commit
    attempts: int = 0           # commit attempts including worker-failure retries
    worker_pids: tuple = ()
    state_fingerprint: str = ''

    def replay(self):
        return replace(self, replayed=True)

    def manifest(self):
        return [dict(occurrence=e.pair.occurrence, left_id=e.pair.left_id, right_id=e.pair.right_id,
                     left_revision=e.left_revision, right_revision=e.right_revision) for e in self.valid]


def _worker(conn):
    """Encoding process. Confirms the frozen set, never owns optimizer state."""
    cache = None
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                return
            token, phase, payload = msg
            if phase == 'prepare':
                entries, params, log_scale, digests, rank, combined, crash = payload
                if crash == 'prepare':
                    os._exit(23)
                if shard_digest(entries) != digests[rank] or combine_digest(digests) != combined:
                    cache = None
                    conn.send((token, 'prepared', (False,)))
                    continue
                dl = params['left_w1'].shape[0]
                dr = params['right_w1'].shape[0]
                left = np.asarray([e.pair.left for e in entries], dtype=float).reshape(-1, dl)
                right = np.asarray([e.pair.right for e in entries], dtype=float).reshape(-1, dr)
                a, ca = encode(left, params, 'left')
                b, cb = encode(right, params, 'right')
                cache = (params, log_scale, ca, cb, rank, digests[rank])
                conn.send((token, 'prepared', (True, a, b, os.getpid())))
            elif phase == 'confirm':
                digests, combined, crash = payload
                if crash == 'confirm':
                    os._exit(23)
                ok = (cache is not None and cache[4] < len(digests)
                      and cache[5] == digests[cache[4]] and combine_digest(digests) == combined)
                conn.send((token, 'confirmed', ok))
            elif phase == 'global':
                aa, bb, ix, crash = payload
                if crash == 'global':
                    os._exit(23)
                if cache is None:
                    raise RuntimeError('global phase without a confirmed prepare')
                conn.send((token, 'contribution', anchor_loss(aa, bb, ix, cache[1])))
            elif phase == 'owned_gradient':
                ga, gb, crash = payload
                if crash == 'owned_gradient':
                    os._exit(23)
                if cache is None:
                    raise RuntimeError('gradient phase without a confirmed prepare')
                params, _, ca, cb, _, _ = cache
                pg = pullback(ga, ca, params, 'left')
                pg.update(pullback(gb, cb, params, 'right'))
                cache = None  # release held message copies before the next batch
                conn.send((token, 'parameter_gradient', pg))
            else:
                raise RuntimeError('unknown phase ' + str(phase))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


class BatchCoordinator:
    """Admits side messages into logical batches and seals them into training.

    The optimizer state lives only here. A single process that merely sees
    paired data cannot advance the model: the state changes exactly once per
    sealed batch, after every encoding process has confirmed the frozen valid
    set and the gradient pipeline has completed.
    """

    def __init__(self, world=4, capacity=2, state=None, timeout=30., retries=2):
        if not isinstance(world, int) or world < 1:
            raise ValueError('positive world required')
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError('positive capacity required')
        self.world = world
        self.capacity = capacity
        self.state = state
        self.timeout = timeout
        self.retries = retries
        self._open = {}
        self._terminal = {}
        self._outcomes = {}
        self.dispositions = []
        self.training_log = []
        self.held_bytes = 0
        self.inflight_bytes = 0
        self.peak_bytes = 0
        self._dimensions = {}
        self._workers = []
        self._connections = []
        self._token = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ---------------------------------------------------------------- admission
    def admit(self, message):
        record = Disposition(len(self.dispositions), message.batch, message.occurrence,
                             message.side, message.revision, self._classify(message))
        self.dispositions.append(record)
        self._tick()
        return record

    def _classify(self, m):
        if not _well_formed(m):
            return REJECTED_INVALID
        expected = self._dimensions.setdefault(m.side, len(m.vector))
        if len(m.vector) != expected:
            return REJECTED_INVALID
        if m.batch in self._terminal:
            return EXPIRED
        b = self._open.get(m.batch)
        if b is None:
            if len(self._open) >= self.capacity:
                return REJECTED_CAPACITY
            b = _Batch()
            self._open[m.batch] = b
        result, delta = b.admit(m)
        b.held += delta
        self.held_bytes += delta
        return result

    def expire(self, batch):
        b = self._open.pop(batch, None)
        if b is not None:
            self.held_bytes -= b.held
        self._terminal.setdefault(batch, EXPIRED_BATCH)
        self._tick()

    # ---------------------------------------------------------------- sealing
    def seal(self, batch, crash_rank=None, crash_phase=None):
        terminal = self._terminal.get(batch)
        if terminal == SEALED:
            # Re-sent seal request: replay the published outcome, never advance Adam.
            return self._outcomes[batch].replay()
        if terminal == EXPIRED_BATCH:
            return SealOutcome(batch, EXPIRED_BATCH, '', [], None, None, None, self._step())
        b = self._open.get(batch)
        if b is None:
            return SealOutcome(batch, UNKNOWN_BATCH, '', [], None, None, None, self._step())
        entries = valid_entries(b)
        counts = balanced(len(entries), self.world)
        digests = [shard_digest(piece) for piece in shard(entries, counts)]
        digest = batch_digest(batch, combine_digest(digests))
        if not entries:
            outcome = SealOutcome(batch, SEALED, digest, [], 0., None, None, self._step(),
                                  skipped=True,
                                  state_fingerprint=self.state.fingerprint() if self.state else '')
            self._publish(b, batch, outcome)
            return outcome
        outcome = self._commit(batch, entries, counts, digests, digest, crash_rank, crash_phase)
        self._publish(b, batch, outcome)
        return outcome

    def _step(self):
        return self.state.step if self.state is not None else 0

    def _publish(self, b, batch, outcome):
        self.held_bytes -= b.held
        del self._open[batch]
        self._terminal[batch] = SEALED
        self._outcomes[batch] = outcome
        self._tick()

    def _commit(self, batch, entries, counts, digests, digest, crash_rank, crash_phase):
        if self.state is None:
            raise RuntimeError('training state required before a non-empty seal')
        pieces = shard(entries, counts)
        combined = combine_digest(digests)
        self.inflight_bytes = sum(entry_bytes(e) for e in entries)
        self._tick()
        try:
            for attempt in range(1, self.retries + 2):
                if not self._workers:
                    self._start()
                self._token += 1
                session = Session(self._connections, self._token, self.timeout)
                try:
                    def inject(rank, phase):
                        return attempt == 1 and crash_rank == rank and crash_phase == phase
                    for rank, part in enumerate(pieces):
                        session.send(rank, 'prepare', (part, self.state.params, self.state.log_scale,
                                                       digests, rank, combined,
                                                       'prepare' if inject(rank, 'prepare') else None))
                    prepared = session.receive('prepared')
                    if not all(len(p) == 4 and p[0] for p in prepared):
                        raise RuntimeError('valid set rejected by an encoding process')
                    a = np.concatenate([p[1] for p in prepared])
                    bb = np.concatenate([p[2] for p in prepared])
                    pids = [p[3] for p in prepared]
                    for rank in range(self.world):
                        session.send(rank, 'confirm', (digests, combined,
                                                       'confirm' if inject(rank, 'confirm') else None))
                    if not all(session.receive('confirmed')):
                        raise RuntimeError('valid set not confirmed by every encoding process')
                    ix = []
                    offset = 0
                    for rank, n in enumerate(counts):
                        local = np.arange(offset, offset + n)
                        ix.append(local)
                        offset += n
                        session.send(rank, 'global', (a, bb, local,
                                                      'global' if inject(rank, 'global') else None))
                    contributions = session.receive('contribution')
                    ga = collect([x[1] for x in contributions], len(entries))
                    gb = collect([x[2] for x in contributions], len(entries))
                    for rank, local in enumerate(ix):
                        session.send(rank, 'owned_gradient', (owned(ga, local), owned(gb, local),
                                                              'owned_gradient' if inject(rank, 'owned_gradient') else None))
                    completed = session.receive('parameter_gradient')
                    gradients = parameter_sum(completed, self.state.params)
                    scale_gradient = sum(x[3] for x in contributions)
                    loss = sum(x[0] for x in contributions)
                    # The single commit point: only here does Adam advance.
                    self.state = commit(self.state, gradients, scale_gradient)
                    outcome = SealOutcome(batch, SEALED, digest, list(entries), loss, gradients,
                                          scale_gradient, self.state.step, attempts=attempt,
                                          worker_pids=tuple(pids),
                                          state_fingerprint=self.state.fingerprint())
                    self.training_log.append(dict(batch=batch, loss=loss, step=self.state.step,
                                                  attempts=attempt,
                                                  state_fingerprint=outcome.state_fingerprint))
                    return outcome
                except BaseException:
                    # A failed process publishes no partial update: recycle the
                    # whole worker group and retry the seal from a clean state.
                    self._recycle()
                    if attempt > self.retries:
                        raise
        finally:
            self.inflight_bytes = 0
            self._tick()

    # ---------------------------------------------------------------- workers
    def _start(self):
        context = mp.get_context('spawn')
        for _ in range(self.world):
            parent, child = context.Pipe()
            p = context.Process(target=_worker, args=(child,), daemon=True)
            p.start()
            child.close()
            self._workers.append(p)
            self._connections.append(parent)

    def _recycle(self):
        for p in self._workers:
            if p.is_alive():
                p.terminate()
        for c in self._connections:
            try:
                c.close()
            except OSError:
                pass
        for p in self._workers:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
                p.join()
        self._workers = []
        self._connections = []

    def close(self):
        self._recycle()

    # ---------------------------------------------------------------- metering
    def _tick(self):
        self.peak_bytes = max(self.peak_bytes, self.held_bytes + self.inflight_bytes)
