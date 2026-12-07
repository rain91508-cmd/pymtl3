# PLANTED-BUG FIXTURE for the M3 equivalence checker (equiv/).
#
# A verbatim copy of src/cpu/pyo3/pymtl3/o3/storage_manager_cl.py
# with ONE planted bug: the alloc commit (Step 1) prepends the new
# entry at the queue HEAD instead of appending it at the tail, so
# the queue behaves as a stack. check_seq.py against this module
# must report SAT with a replayable counterexample; if it ever
# reports EQUIVALENT, the checker is broken, not the fixture.
# The push_back commit (Step 1b) is deliberately left correct.

"""StorageManagerCL — Unified linked-list storage for frontend speculative state.

Spec reference: Frontend Block Spec Section 2.2

Provides a fixed-depth SRAM with per-thread linked lists for all
frontend speculative structures:
  - FTQ entries
  - hist_buf entries
  - cPred checkpoints
  - RAS checkpoints
  - iPred checkpoints

Uses singly-linked lists with per-thread head/tail pointers for O(1)
program-order traversal, O(1) bulk squash (tail pointer update), and
O(1) allocation (pop from free list head).

Global free list:
  - free_head tracks all free entries in a singly-linked list.
  - _next_ptr doubles as free-list link when entry is free.
  - squash_to appends the freed chain to free_head in O(1) — no
    background FSM needed.  Per-entry valid bits are eliminated;
    list membership (free list vs. per-thread list) determines
    entry ownership.
  - is_full() = (free_head == INVALID), is_empty(tid) = (_state_head[tid] == INVALID).

Design decision: see docs/adr/0004-storage-manager-pending-buffer-all.md.

Parameters
----------
cfg_depth : int
    Total capacity (must be power of 2).
cfg_num_threads : int
    Number of hardware threads.
cfg_entry_factory : callable
    Factory function returning a default entry (e.g., lambda: {"valid": False}).
    Default (None): entries are plain ints (lambda: 0) - see construct.
cfg_support_squash_at_idx : bool
    If True (BPU mode): insert_after() and squash_to() are available.
    count[] is NOT maintained and NOT readable (assertion guards reads).
    If False (FTQ mode): count[] is maintained and readable.
    push_back(), pop_front(), peek_front(), clear()
    are available.
cfg_max_allocs_per_cycle : int
    Maximum number of alloc/push_back calls per cycle (fixed buffer size).
    Default 1.  Must be >= 1.
cfg_max_inserts_per_cycle : int
    Maximum number of insert_after calls per cycle (fixed buffer size).
    Default 1.  Only relevant when cfg_support_squash_at_idx=True.
cfg_max_squashes_per_cycle : int
    Maximum number of squash_to calls per cycle (fixed buffer size).
    Default 1.  Only relevant when cfg_support_squash_at_idx=True.
cfg_max_releases_per_cycle : int
    Maximum number of release_head calls per cycle (fixed buffer size).
    Default 1.
cfg_max_pops_per_cycle : int
    Maximum number of pop_front calls per cycle (fixed buffer size).
    Default 1.  Only relevant when cfg_support_squash_at_idx=False.
cfg_max_clears_per_cycle : int
    Maximum number of clear calls per cycle (fixed buffer size).
    Default 1.  Only relevant when cfg_support_squash_at_idx=False.
cfg_max_resets_per_cycle : int
    Maximum number of reset calls per cycle (fixed buffer size).
    Default 1.

Interface Contract (CalleeIfcCL)
--------------------------------
Read (combinational):
  - get_oldest(tid) -> entry or None
  - get_by_index(idx) -> entry
  - is_full() -> bool
  - is_empty(tid) -> bool
  - head(tid) -> int (head index for tid)
  - next_ptr(idx) -> int (next pointer for idx)
  - tail(tid) -> int (tail index for tid)
  - depth() -> int
  - count(tid) -> int (FTQ mode only; assertion if cfg_support_squash_at_idx=True)
  - peek_front(tid) -> entry or None (FTQ mode)
  - count_entries(tid) -> int (debug/trace: O(N) walk)

Write (buffered for @update_ff — all operations go through pending buffers):
  - alloc(tid, data=None) -> int (index)
  - push_back(tid) -> int (index; like alloc but increments count)
  - insert_after(tid, anchor_idx, data=None) -> int (BPU mode only)
  - release_head(tid) -> None
  - squash_to(tid, anchor_idx) -> None (BPU mode only)
  - write_entry(idx, data) -> None
  - reset(tid=None) -> None

FTQ-specific (available when cfg_support_squash_at_idx=False):
  - pop_front(tid) -> entry or None
  - clear(tid) -> None (like reset for one thread)

State Invariants
----------------
  - _state_head[tid] == INVALID iff thread tid has zero entries
  - Following _next_ptr from _state_head[tid] visits all entries in program order
  - _next_ptr[_state_tail[tid]] == INVALID
  - An entry is either in exactly one per-thread linked list
    (reachable from _state_head[tid]) or in the global free list
    (reachable from free_head), never both
  - free_head == INVALID iff all entries are allocated
  - When cfg_support_squash_at_idx=False: _state_count[tid] == number of entries in tid's list

CL state-update discipline:
  - ALL CalleeIfcCL methods only buffer requests to pending variables.
    They NEVER modify persistent state (free_head, data[], _state_head[],
    _state_tail[], _next_ptr[], _state_count[]).
  - The @update_ff block processes all pending operations in order:
    cancel allocs/inserts/push_backs for squashed threads ->
    commit remaining allocs -> commit push_backs -> commit inserts ->
    commit write_entries -> execute squashes -> execute release_heads ->
    execute pop_fronts -> execute clears -> execute resets.
  - Host components do NOT call _commit_pending_allocs() or any other
    internal processing method. All operations are auto-committed by
    StorageManager's own @update_ff.
"""

from pymtl3 import *



# __VAND_FTQM_BEGIN__
_VFTQ_MAP = {}
# __VAND_FTQM_END__
class StorageManagerCL(Component):
    """Fixed-depth linked-list SRAM manager with per-thread head/tail pointers.

    Spec reference: Frontend Block Spec Section 2.2.1, 2.2.2

    CL state-update discipline:
        ALL CalleeIfcCL methods only buffer requests to pending variables.
        The @update_ff block processes all pending operations in order.
        Host components do NOT call _commit_pending_allocs().
    """

    INVALID = -1  # Sentinel for empty linked list pointers

    def construct(
        s,
        cfg_depth,
        cfg_num_threads=1,
        cfg_entry_factory=None,
        cfg_support_squash_at_idx=True,
        cfg_max_allocs_per_cycle=1,
        cfg_max_inserts_per_cycle=1,
        cfg_max_squashes_per_cycle=1,
        cfg_max_releases_per_cycle=1,
        cfg_max_pops_per_cycle=1,
        cfg_max_clears_per_cycle=1,
        cfg_max_resets_per_cycle=1,
        cfg_max_write_entries_per_cycle=1,
        cfg_enable_peek_port=False,
        cfg_max_peek_advances=1,
# VAND-PAIR-BEGIN
        cfg_pair_tag="",
# VAND-PAIR-END
    ):
        if cfg_depth & (cfg_depth - 1) != 0:
            raise ValueError(
                f"StorageManager depth must be a power of 2, got {cfg_depth}"
            )
        if cfg_entry_factory is None:
            # Default payload: a plain int. The payload is opaque to
            # this block - stored, forwarded and returned, never
            # inspected - and a concrete type keeps the standalone
            # configuration fully typed: an empty-dict default
            # teaches type inference nothing, leaving the entry type
            # unknown (and the Codon export signatures wrong) until
            # a parent instantiation supplies a real factory.
            # Callers that need structured entries pass their own
            # factory; all in-tree users do.
            cfg_entry_factory = lambda: 0
        if not cfg_support_squash_at_idx:
            cfg_max_inserts_per_cycle = 0
            cfg_max_squashes_per_cycle = 0

        s._cfg_depth = cfg_depth
        s._cfg_num_threads = cfg_num_threads
# VAND-PAIR-BEGIN
        _pair_tag = cfg_pair_tag
        # Pairing is gated by the construct tag alone. (An earlier
        # form also read the PYO3_VAND_PAIR environment variable
        # here; env vars are for temporary debug/prototype use and
        # are removed when the work lands - a deliberate config
        # parameter is the durable gate.)
        _pair_on = bool(_pair_tag)
        # R24 (fv-strict): pre-allocate the per-cycle call-log buffer to the
        # worst-case number of appending callee calls in one cycle (alloc +
        # insert_after + release_head + squash_to + reset + clear), with
        # _pair_cur_n[0] as the write cursor / occupancy count (valid flag).
        _pair_cur_max = (
            cfg_max_allocs_per_cycle
            + cfg_max_inserts_per_cycle
            + cfg_max_releases_per_cycle
            + cfg_max_squashes_per_cycle
            + cfg_max_resets_per_cycle
            + cfg_max_clears_per_cycle
        )
        _pair_cur = [None] * _pair_cur_max
        _pair_cur_n = [0]
        _pair_cyc = [0]
        # R14/R_FV12 fix (P4b diag): per-instance hand-off cell with a
        # constant init; payload written as s._pair_out[0] in the @update_ff
        # snapshot below.  Name kept: read by getattr() from bac_cl's
        # VAND-PAIR checker.
        s._pair_out = [None]  # cl_check: allow=R_VAR
# VAND-PAIR-END

        # cl_check: const_func
        def _make_fresh_entry():
            """Create a fresh default entry (local helper avoids R32 external call in @update_ff)."""
            return cfg_entry_factory()

        s._cfg_support_squash_at_idx = cfg_support_squash_at_idx
        s._cfg_max_allocs = cfg_max_allocs_per_cycle
        s._cfg_max_inserts = cfg_max_inserts_per_cycle
        s._cfg_max_squashes = cfg_max_squashes_per_cycle
        s._cfg_max_releases = cfg_max_releases_per_cycle
        s._cfg_max_pops = cfg_max_pops_per_cycle
        s._cfg_max_clears = cfg_max_clears_per_cycle
        s._cfg_max_resets = cfg_max_resets_per_cycle
        s._cfg_max_write_entries = cfg_max_write_entries_per_cycle
        s._cfg_enable_peek_port = cfg_enable_peek_port
        s._cfg_max_peek_advances = cfg_max_peek_advances

        # --- Payload SRAM ---
        s._state_data = [_make_fresh_entry()] * cfg_depth
        # --- Link SRAM — log2(depth) bits per entry ---
        s._state_nxt_ptr = [s.INVALID] * cfg_depth

        # --- Per-thread pointers ---
        s._state_head = [s.INVALID] * cfg_num_threads
        s._state_tail = [s.INVALID] * cfg_num_threads

        # --- Count (only meaningful when cfg_support_squash_at_idx=False) ---
        s._state_count = [0] * cfg_num_threads

        # --- Global free list: initially all entries linked 0->1->2->...->N-1 ---
        s._state_free_head = 0
        for i in range(cfg_depth - 1):
            s._state_nxt_ptr[i] = i + 1
        s._state_nxt_ptr[cfg_depth - 1] = s.INVALID

        # --- _next_* shadow state (committed by @update_ff per 5-layer pattern) ---
        # IMPORTANT: _next_* initial values MUST match _state_* to prevent
        # @update_ff from committing stale values if it runs without
        # @update_once having re-initialized _next_* from _state_* first.
        s._next_nxt_ptr = [0] * cfg_depth
        for i in range(cfg_depth - 1):
            s._next_nxt_ptr[i] = i + 1
        s._next_nxt_ptr[cfg_depth - 1] = s.INVALID
        s._next_head = [s.INVALID] * cfg_num_threads
        s._next_tail = [s.INVALID] * cfg_num_threads
        s._next_count = [0] * cfg_num_threads
        s._next_free_head = 0

        # --- Data update buffer: @update_once records which _state_data[] entries
        #     to update, @update_ff applies them.  Sized for worst case
        #     (reset all threads + allocs + write_entries + releases + pops). ---
        s._cfg_max_next_data_upd = (
            cfg_depth * cfg_num_threads
            + cfg_max_write_entries_per_cycle
            + cfg_max_allocs_per_cycle
            + cfg_max_releases_per_cycle
            + cfg_max_pops_per_cycle
        )
        s._next_data_upd_idx = [s.INVALID] * s._cfg_max_next_data_upd
        s._next_data_upd_val = [None] * s._cfg_max_next_data_upd
        s._next_data_upd_count = 0

        # --- Pending allocation buffer (fixed-size arrays) ---
        # _pending_pa = pending allocs: parallel arrays indexed by slot [0, cfg_max_allocs_per_cycle)
        s._pending_pa_tid = [0] * cfg_max_allocs_per_cycle
        s._pending_pa_idx = [s.INVALID] * cfg_max_allocs_per_cycle
        s._pending_pa_data = [None] * cfg_max_allocs_per_cycle
        s._pending_pa_count = 0  # number of valid entries

        # --- Pending push_back buffer (FTQ mode) ---
        # _pending_pb = pending push_backs: parallel arrays indexed by slot [0, cfg_max_allocs_per_cycle)
        s._pending_pb_tid = [0] * cfg_max_allocs_per_cycle
        s._pending_pb_idx = [s.INVALID] * cfg_max_allocs_per_cycle
        s._pending_pb_data = [None] * cfg_max_allocs_per_cycle
        s._pending_pb_count = 0  # number of valid entries

        # --- Pending write_entry buffer ---
        # _pending_we = pending write_entry: at most cfg_max_write_entries_per_cycle per cycle
        s._pending_we_idx = [s.INVALID] * cfg_max_write_entries_per_cycle
        s._pending_we_data = [None] * cfg_max_write_entries_per_cycle
        s._pending_we_count = 0

        # --- Pending insert-after buffer (fixed-size arrays) ---
        # _pending_pi = pending inserts: parallel arrays indexed by slot [0, cfg_max_inserts_per_cycle)
        s._pending_pi_tid = [0] * cfg_max_inserts_per_cycle
        s._pending_pi_anchor = [s.INVALID] * cfg_max_inserts_per_cycle
        s._pending_pi_idx = [s.INVALID] * cfg_max_inserts_per_cycle
        s._pending_pi_data = [None] * cfg_max_inserts_per_cycle
        s._pending_pi_count = 0  # number of valid entries

        # --- Pending squash buffer (BPU mode) ---
        s._pending_ps_tid = [0] * cfg_max_squashes_per_cycle
        s._pending_ps_anchor = [s.INVALID] * cfg_max_squashes_per_cycle
        s._pending_ps_count = 0

        # --- Pending release_head buffer ---
        s._pending_pr_tid = [0] * cfg_max_releases_per_cycle
        s._pending_pr_count = 0

        # --- Pending pop_front buffer (FTQ mode) ---
        s._pending_pp_tid = [0] * cfg_max_pops_per_cycle
        s._pending_pp_count = 0

        # --- Pending clear buffer (FTQ mode) ---
        s._pending_pc_tid = [0] * cfg_max_clears_per_cycle
        s._pending_pc_count = 0

        # --- Pending reset buffer ---
        # None = reset all, otherwise tid
        s._pending_prst_tid = [None] * cfg_max_resets_per_cycle
        s._pending_prst_count = 0

        # --- Request-cursor (2nd read) port state (cfg_enable_peek_port) ---
        # The cursor is a SECOND read position over the chain, and it advances at
        # the pace of the fetch targets Fetch has asked bytes FOR (ADR-0052 D9.2).
        # It has no authority over consumption: the 1st port's pop does not consult
        # it, and a pop that takes the entry the cursor sits on moves the cursor to
        # the new head (Step 5).  The coupling this replaces -- an internal
        # read-stall that dropped the pop and deasserted rdy -- LOST the pop, which
        # is the deadlock ADR-0052 D6a measured.
        s._state_peek_head = [s.INVALID] * cfg_num_threads
        s._next_peek_head = [s.INVALID] * cfg_num_threads
        # --- ADR-0052 D13: the cursor's THIRD seat state ----------------------
        # `seat == INVALID` has to mean two different things, and they are
        # opposites:
        #   NEVER-SEATED  cold start, or the whole-thread clear that `peek_reset`
        #                 follows -- the cursor has named nothing yet, so naming
        #                 the head is right (ruling 2).
        #   PARKED        the cursor already named the tail and its advance found
        #                 no younger entry -- naming the head again would RE-CLAIM
        #                 the entry the ledger already backs, and under fill-pop a
        #                 re-claim is a second pair pop for one queue entry.
        # `parked` carries the difference; `INVALID && !parked` is NEVER-SEATED.
        # A parked cursor names nothing and is re-seated by the next append that
        # lands past it -- never by reading the head.
        s._state_peek_parked = [False] * cfg_num_threads
        s._next_peek_parked = [False] * cfg_num_threads
        # Pending peek-advance buffer (fixed-size arrays)
        s._pending_pp2_tid = [0] * cfg_max_peek_advances
        s._pending_pp2_count = 0
        # Pending peek-reset buffer (per tid; seats the cursor on the current
        # head in the same cycle, independent of the SM's clear/reset 1-cycle
        # commit latency). Idempotent per thread -- see peek_reset_method.
        s._pending_ppr_tid = [0] * cfg_max_peek_advances
        s._pending_ppr_count = 0

        # ------------------------------------------------------------------
        # Internal helpers
        # ------------------------------------------------------------------

        def _raise_no_free():
            raise RuntimeError(
                f"StorageManager: no free entries (depth={s._cfg_depth})"
            )

        s._raise_no_free = _raise_no_free

        def _is_reserved(idx):
            """Check if idx is reserved by checking all pending buffers directly.

            Avoids a separate reserved-set data structure.  Checks pending
            allocs, inserts, and push_backs — each reserves exactly one index
            per valid slot.
            """
            # Check pending allocs
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pa_count:
                    if s._pending_pa_idx[i] == idx:
                        return True
            # Check pending inserts
            for i in range(s._cfg_max_inserts):
                if i < s._pending_pi_count:
                    if s._pending_pi_idx[i] == idx:
                        return True
            # Check pending push_backs
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pb_count:
                    if s._pending_pb_idx[i] == idx:
                        return True
            return False

        s._is_reserved = _is_reserved

        def _is_reserved_by_insert(idx):
            """Check if idx is reserved by a pending insert_after (any slot).

            bpred arc 2026-08-16 (_skip_insert_reserved): the commit
            processes allocs (Step 1) BEFORE inserts (Step 2), but the callee
            reservation order can interleave them (a squash's insert/push may
            run before a predict's alloc in the same cycle).
            When that happens, the alloc reserves an entry PAST the
            insert-reserved head entry, and the commit's free-head assert
            fails.  The commit skips insert-reserved entries so each popped
            entry matches its reservation.
            """
            for i in range(s._cfg_max_inserts):
                if i < s._pending_pi_count:
                    if s._pending_pi_idx[i] == idx:
                        return True
            return False

        s._is_reserved_by_insert = _is_reserved_by_insert

        def _find_free():
            """Walk the free list to find a non-reserved entry.

            Reads _next_* (live state computed by @update_once) rather than
            _state_* (committed state one cycle behind), so that callee methods
            see the latest free-list state.
            Bounded by depth (<=64 entries).  Skips entries that are
            reserved but not yet committed.
            """
            curr = s._next_free_head
            for _ in range(s._cfg_depth):
                if curr == s.INVALID:
                    break
                if not s._is_reserved(curr):
                    return curr
                curr = s._next_nxt_ptr[curr]
            return s.INVALID

        s._find_free = _find_free

        def _is_reachable(tid, idx):
            """Check if idx is reachable from _state_head[tid].

            Debug-only: used in assertion in squash_to().  O(depth) walk,
            acceptable for debug assertion.
            """
            if s._state_head[tid] == s.INVALID:
                return False
            curr = s._state_head[tid]
            for _ in range(s._cfg_depth):
                if curr == idx:
                    return True
                if curr == s.INVALID:
                    break
                curr = s._state_nxt_ptr[curr]
            return False

        s._is_reachable = _is_reachable

        def _count_free_list_entries():
            """Count entries in the free list (debug/trace only, reads _next_*)."""
            count = 0
            curr = s._next_free_head
            for _ in range(s._cfg_depth):
                if curr == s.INVALID:
                    break
                count += 1
                curr = s._next_nxt_ptr[curr]
            return count

        s._count_free_list_entries = _count_free_list_entries

        def _count_free_available():
            """Count rows available for additional allocation THIS cycle.

            Walks the free list exactly like _find_free (skipping entries
            reserved by a pending alloc/insert/push_back) and returns how many
            MORE allocations can still be issued this cycle without colliding.
            The bpred atomic pre-commit gate uses it to prove a multi-pool
            predict can issue its whole per-path need (free rows AND per-cycle
            pending-alloc budget) before ANY allocation commits.
            """
            avail = 0
            curr = s._next_free_head
            for _ in range(s._cfg_depth):
                if curr == s.INVALID:
                    break
                if not s._is_reserved(curr):
                    avail += 1
                curr = s._next_nxt_ptr[curr]
            return avail

        s._count_free_available = _count_free_available

        # ------------------------------------------------------------------
        # Internal: process pending operations (called from @update_ff)
        # ------------------------------------------------------------------

        def _is_reachable_next(tid, idx):
            """Check if idx is reachable from _next_head[tid].

            Same logic as _is_reachable but reads _next_* (in-progress state).
            Debug-only: used in assertion in squash_to processing.
            """
            if s._next_head[tid] == s.INVALID:
                return False
            curr = s._next_head[tid]
            for _ in range(s._cfg_depth):
                if curr == idx:
                    return True
                if curr == s.INVALID:
                    break
                curr = s._next_nxt_ptr[curr]
            return False

        s._is_reachable_next = _is_reachable_next

        def _compute_next():
            """Compute _next_* state from _state_* + pending_* operations.

            Called from @update_once (Layer 3).  Reads committed _state_*,
            copies to _next_*, applies all pending operations to _next_*,
            and records _state_data[] changes via _next_data_upd* buffer.
            Clears all pending_* arrays (consumer in @update_once).

            Order: cancel allocs/inserts/push_backs for squashed threads ->
            process remaining allocs -> process push_backs -> process inserts ->
            process write_entries -> execute squashes -> execute release_heads ->
            execute pop_fronts -> execute clears -> execute resets.
            """
            # PEEKHS-ANALYZER PROBE (read-only, env-gated)
            # Initialize _next_* from current committed state
            for i in range(s._cfg_depth):
                s._next_nxt_ptr[i] = s._state_nxt_ptr[i]
            for tid in range(s._cfg_num_threads):
                s._next_head[tid] = s._state_head[tid]
                s._next_tail[tid] = s._state_tail[tid]
                s._next_count[tid] = s._state_count[tid]
                if s._cfg_enable_peek_port:
                    s._next_peek_head[tid] = s._state_peek_head[tid]
                    s._next_peek_parked[tid] = s._state_peek_parked[tid]
            s._next_free_head = s._state_free_head
            s._next_data_upd_count = 0

            # --- Step 0a: Cancel pending push_backs for squashed threads ---
            # Only clear writes (set to INVALID/None) — no compaction,
            # so R_VAR allows these non-callee writes to pending_* arrays.
            for si in range(s._cfg_max_squashes):
                if si < s._pending_ps_count:
                    squashed_tid = s._pending_ps_tid[si]
                    for bi in range(s._cfg_max_allocs):
                        if bi < s._pending_pb_count:
                            if s._pending_pb_tid[bi] == squashed_tid:
                                # Mark cancelled (clear write)
                                s._pending_pb_idx[bi] = s.INVALID
                                s._pending_pb_data[bi] = None

            # NOTE: Step 0b (cancel allocs/inserts for squashed threads) was removed.
            # The squash_to operation (Step 3) already frees entries after the
            # anchor, which includes any newly-allocated entries for the squashed
            # thread.  Pre-cancelling allocs here was incorrect for the hist_buf
            # StorageManager because it cancelled the anchor entry itself
            # (allocated by predict) before the update walk could process it.
            # See BPredUnitCL _do_squash → _bulk_squash_to flow.

            # --- Step 1: Process pending allocs (append at tail, operate on _next_*) ---
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pa_count:
                    tid = s._pending_pa_tid[i]
                    idx = s._pending_pa_idx[i]
                    data = s._pending_pa_data[i]

                    # _skip_insert_reserved: an insert_after may have reserved
                    # the free head BEFORE this alloc in the callee phase.
                    # The alloc's reservation already skipped it; advance the
                    # commit's free head past insert-reserved entries so the
                    # popped entry matches the reservation.
                    # R21/R_FV01 fix: the free list holds at most depth
                    # entries, so a constant for-range with an INVALID /
                    # not-reserved break reproduces the old while exactly.
                    for _ in range(s._cfg_depth):
                        if s._next_free_head == s.INVALID:
                            break
                        if not s._is_reserved_by_insert(s._next_free_head):
                            break
                        s._next_free_head = s._next_nxt_ptr[
                            s._next_free_head
                        ]

                    # Pop from free list
                    assert (
                        idx == s._next_free_head
                    ), f"alloc: expected free_head={s._next_free_head}, got {idx}"
                    s._next_free_head = s._next_nxt_ptr[idx]

                    # Track data write
                    if data is not None:
                        upd = s._next_data_upd_count
                        s._next_data_upd_idx[upd] = idx
                        s._next_data_upd_val[upd] = data
                        s._next_data_upd_count = upd + 1

                    # Link into thread's list
                    # PLANTED BUG (M3 broken fixture): prepends the
                    # new entry at the HEAD instead of appending it
                    # at the tail - the queue becomes a stack, so
                    # get_oldest returns the newest entry and FIFO
                    # order is violated from the second alloc on.
                    s._next_nxt_ptr[idx] = s._next_head[tid]
                    s._next_head[tid] = idx
                    if s._next_tail[tid] == s.INVALID:
                        s._next_tail[tid] = idx
                    # ADR-0052 D13: a parked cursor is re-seated by the node that
                    # made parking unnecessary.
                    if s._cfg_enable_peek_port and s._next_peek_parked[tid]:
                        s._next_peek_head[tid] = idx
                        s._next_peek_parked[tid] = False

                    # Update count (FTQ mode)
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] += 1

            # Clear pending allocs
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pa_count:
                    s._pending_pa_idx[i] = s.INVALID
                    s._pending_pa_data[i] = None
            s._pending_pa_count = 0

            # --- Step 1b: Process pending push_backs (append at tail, _next_*) ---
            for i in range(s._cfg_max_allocs):
                if (
                    i < s._pending_pb_count
                    and s._pending_pb_idx[i] != s.INVALID
                ):
                    tid = s._pending_pb_tid[i]
                    idx = s._pending_pb_idx[i]
                    data = s._pending_pb_data[i]

                    # Pop from free list
                    assert (
                        idx == s._next_free_head
                    ), f"push_back: expected free_head={s._next_free_head}, got {idx}"
                    s._next_free_head = s._next_nxt_ptr[idx]

                    # Track data write
                    if data is not None:
                        upd = s._next_data_upd_count
                        s._next_data_upd_idx[upd] = idx
                        s._next_data_upd_val[upd] = data
                        s._next_data_upd_count = upd + 1

                    # Link into thread's list
                    s._next_nxt_ptr[idx] = s.INVALID
                    if s._next_head[tid] != s.INVALID:
                        s._next_nxt_ptr[s._next_tail[tid]] = idx
                    else:
                        s._next_head[tid] = idx
                    s._next_tail[tid] = idx
                    # ADR-0052 D13: a parked cursor is re-seated by the node that
                    # made parking unnecessary.
                    if s._cfg_enable_peek_port and s._next_peek_parked[tid]:
                        s._next_peek_head[tid] = idx
                        s._next_peek_parked[tid] = False

                    # Update count (FTQ mode)
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] += 1


            # Clear pending push_backs
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pb_count:
                    s._pending_pb_idx[i] = s.INVALID
                    s._pending_pb_data[i] = None
            s._pending_pb_count = 0

            # --- Step 2: Process pending inserts (splice at anchor_idx, _next_*) ---
            for i in range(s._cfg_max_inserts):
                if i < s._pending_pi_count:
                    tid = s._pending_pi_tid[i]
                    anchor_idx = s._pending_pi_anchor[i]
                    new_idx = s._pending_pi_idx[i]
                    data = s._pending_pi_data[i]

                    # _skip_insert_reserved: entries reserved by LATER inserts
                    # (slots i+1..) are still in the free chain — skip them so
                    # this insert's reservation matches the free head. Entries
                    # from already-processed inserts (slots 0..i-1) were popped.
                    # R_FV02 fix: constant range bound + explicit `_j > i`
                    # guard reproduces the old range(i + 1, max) exactly.
                    for _j in range(s._cfg_max_inserts):
                        if _j > i and _j < s._pending_pi_count:
                            if s._pending_pi_idx[_j] == s._next_free_head:
                                s._next_free_head = s._next_nxt_ptr[
                                    s._next_free_head
                                ]

                    # Pop from free list ONLY if this entry is still the head.
                    # An alloc processed BEFORE inserts may have already skipped
                    # past this insert-reserved entry (removing it from the free
                    # chain), in which case it is already gone — no pop needed.
                    if s._next_free_head == new_idx:
                        s._next_free_head = s._next_nxt_ptr[new_idx]

                    # Track data write
                    if data is not None:
                        upd = s._next_data_upd_count
                        s._next_data_upd_idx[upd] = new_idx
                        s._next_data_upd_val[upd] = data
                        s._next_data_upd_count = upd + 1

                    # Tolerant anchor: if the anchor is INVALID, the thread
                    # list is empty, OR the anchor is not reachable in the
                    # thread list (e.g. a stale anchor naming an already-freed
                    # row), insert at the head.  On v2 the caller's anchor is
                    # always `BPU.cur_bb_idx` (a real allocated row), so this
                    # is a defensive path; the former note here cited a
                    # btb_miss/placeholder FTQ anchor that no longer exists.
                    _anchor_ok = False
                    if (
                        anchor_idx != s.INVALID
                        and s._next_head[tid] != s.INVALID
                    ):
                        _c = s._next_head[tid]
                        for _a in range(s._cfg_depth):
                            if _c == s.INVALID:
                                break
                            if _c == anchor_idx:
                                _anchor_ok = True
                                break
                            _c = s._next_nxt_ptr[_c]
                    if not _anchor_ok:
                        # Insert at head: new entry becomes the new head
                        old_head = s._next_head[tid]
                        s._next_nxt_ptr[new_idx] = old_head
                        s._next_head[tid] = new_idx
                        if s._next_tail[tid] == s.INVALID:
                            s._next_tail[tid] = new_idx
                    else:
                        old_next = s._next_nxt_ptr[anchor_idx]
                        s._next_nxt_ptr[new_idx] = old_next
                        s._next_nxt_ptr[anchor_idx] = new_idx
                        if s._next_tail[tid] == anchor_idx:
                            s._next_tail[tid] = new_idx

                    # Update count (FTQ mode)
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] += 1

            # Clear pending inserts
            for i in range(s._cfg_max_inserts):
                if i < s._pending_pi_count:
                    s._pending_pi_anchor[i] = s.INVALID
                    s._pending_pi_idx[i] = s.INVALID
                    s._pending_pi_data[i] = None
            s._pending_pi_count = 0

            # --- Step 2b: Process pending write_entries ---
            for i in range(s._cfg_max_write_entries):
                if i < s._pending_we_count:
                    upd = s._next_data_upd_count
                    s._next_data_upd_idx[upd] = s._pending_we_idx[i]
                    s._next_data_upd_val[upd] = s._pending_we_data[i]
                    s._next_data_upd_count = upd + 1
            s._pending_we_count = 0

            # --- Step 3: Execute pending squashes (_next_*) ---
            for i in range(s._cfg_max_squashes):
                if i < s._pending_ps_count:
                    tid = s._pending_ps_tid[i]
                    anchor_idx = s._pending_ps_anchor[i]

                    if (
                        s._next_head[tid] == s.INVALID
                        or anchor_idx == s.INVALID
                    ):
                        continue

                    # Tolerant squash_to: an anchor that is in the valid
                    # index range but no longer reachable (already released /
                    # committed, or the list was squashed past it) is a no-op —
                    # there is nothing younger to free.  The decode/commit
                    # squash paths can target a stale bb_idx (e.g. a branch
                    # whose row was already freed).
                    # An OUT-OF-RANGE anchor (>= depth) keeps the assertion
                    # (the StorageManager block test
                    # test_squash_to_invalid_anchor_asserts expects
                    # AssertionError for anchor_idx=99).
                    if anchor_idx < 0 or anchor_idx >= s._cfg_depth:
                        assert s._is_reachable_next(tid, anchor_idx), (
                            f"squash_to: anchor_idx={anchor_idx} not reachable "
                            f"from _next_head[{tid}]={s._next_head[tid]}"
                        )
                        continue
                    if not s._is_reachable_next(tid, anchor_idx):
                        continue

                    saved_next = s._next_nxt_ptr[anchor_idx]
                    if saved_next == s.INVALID:
                        continue

                    old_tail = s._next_tail[tid]

                    # O(1) tail update: anchor becomes new tail
                    s._next_tail[tid] = anchor_idx
                    s._next_nxt_ptr[anchor_idx] = s.INVALID

                    # O(1) free list append
                    s._next_nxt_ptr[old_tail] = s._next_free_head
                    s._next_free_head = saved_next

            # Clear pending squashes
            for i in range(s._cfg_max_squashes):
                if i < s._pending_ps_count:
                    s._pending_ps_anchor[i] = s.INVALID
            s._pending_ps_count = 0

            # --- Step 4: Execute pending release_heads (_next_*) ---
            for i in range(s._cfg_max_releases):
                if i < s._pending_pr_count:
                    tid = s._pending_pr_tid[i]
                    if s._next_head[tid] == s.INVALID:
                        continue
                    old = s._next_head[tid]
                    s._next_head[tid] = s._next_nxt_ptr[old]
                    s._next_nxt_ptr[old] = s._next_free_head
                    s._next_free_head = old
                    # Track fresh entry write
                    upd = s._next_data_upd_count
                    s._next_data_upd_idx[upd] = old
                    s._next_data_upd_val[upd] = _make_fresh_entry()
                    s._next_data_upd_count = upd + 1
                    if s._next_head[tid] == s.INVALID:
                        s._next_tail[tid] = s.INVALID
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] -= 1

            # Clear pending release_heads
            s._pending_pr_count = 0

            # --- Step 5: Execute pending pop_fronts (_next_*) ---
            # ADR-0052 D9.2: the pop is NOT coupled to the request cursor.  The
            # old law refused a pop whose entry was the cursor's position AND THEN
            # CLEARED THE BUFFERED POP ANYWAY (see the "Clear pending pop_fronts"
            # below) — a refused pop is a LOST pop, and that loss is exactly what
            # made the cursor's advance un-tightenable: D6a's measured deadlock.
            # The cursor is a prefetch position, not an authority over consumption,
            # so the pop fires and the cursor FOLLOWS it: sitting on the entry being
            # popped, it moves to the new head.  That keeps the one property the
            # cursor still needs — it never names a fetch target that has already
            # been consumed, and so never asks for a dead node's successor.
            _pop_reseat = [False] * s._cfg_num_threads
            for i in range(s._cfg_max_pops):
                if i < s._pending_pp_count:
                    tid = s._pending_pp_tid[i]
                    if s._next_head[tid] == s.INVALID:
                        continue
                    idx = s._next_head[tid]
                    # Read result from committed _state_data (not modified this cycle)
                    entry = s._state_data[idx]
                    s._next_head[tid] = s._next_nxt_ptr[idx]
                    if s._next_head[tid] == s.INVALID:
                        s._next_tail[tid] = s.INVALID
                    s._next_nxt_ptr[idx] = s._next_free_head
                    s._next_free_head = idx
                    # Track fresh entry write
                    upd = s._next_data_upd_count
                    s._next_data_upd_idx[upd] = idx
                    s._next_data_upd_val[upd] = _make_fresh_entry()
                    s._next_data_upd_count = upd + 1
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] -= 1
                    if s._cfg_enable_peek_port:
                        if s._next_peek_head[tid] == idx:
                            # The popped node's `nxt` field now belongs to the free
                            # list, so the cursor must be re-seated here, from the
                            # live head, and Step 5b must not advance it again.
                            s._next_peek_head[tid] = s._next_head[tid]
                            s._next_peek_parked[tid] = False
                            _pop_reseat[tid] = True

            # Clear pending pop_fronts
            for i in range(s._cfg_max_pops):
                if i < s._pending_pp_count:
                    s._pending_pp_tid[i] = 0
            s._pending_pp_count = 0

            # --- Step 5b: Execute pending peek-advances (_next_*) ---
            # The advance moves the cursor one entry forward: the fetch target it
            # just asked bytes for is no longer the one to ask for.  When the cursor
            # is not yet positioned, the advance seats it one entry AHEAD of the
            # head.  A pop that already re-seated the cursor this cycle SUPPRESSES
            # the advance — the cursor is where it needs to be and the popped node's
            # successor field is gone.
            if s._cfg_enable_peek_port:
                for i in range(s._cfg_max_peek_advances):
                    if i < s._pending_pp2_count:
                        tid = s._pending_pp2_tid[i]
                        if _pop_reseat[tid]:
                            continue
                        if s._next_peek_parked[tid]:
                            # Parked names nothing; advancing nothing must not
                            # invent a seat -- the next append re-seats it.
                            continue
                        if s._next_peek_head[tid] == s.INVALID:
                            h = s._next_head[tid]
                            if h != s.INVALID:
                                s._next_peek_head[tid] = s._next_nxt_ptr[h]
                        else:
                            s._next_peek_head[tid] = s._next_nxt_ptr[
                                s._next_peek_head[tid]
                            ]
                        # Landing on INVALID means the cursor was on the TAIL.
                        # Say so, or the seat reads as never-seated and names the
                        # head -- which is the re-claim this state exists to stop.
                        if s._next_peek_head[tid] == s.INVALID:
                            s._next_peek_parked[tid] = True
                s._pending_pp2_count = 0

            # --- Step 5c: Execute pending peek-resets (_next_*) ---
            # Called by the host (FTQ) in the same cycle as a squash/clear/
            # reset, which are the only events that destroy the bytes the cursor
            # has already walked past (ADR-0052 D10 deleted the store-to-fetch
            # flush) — so the cursor re-tracks the head IMMEDIATELY (0-cycle),
            # independent of the SM clear/reset 1-cycle commit latency.
            if s._cfg_enable_peek_port:
                for i in range(s._cfg_max_peek_advances):
                    if i < s._pending_ppr_count:
                        tid = s._pending_ppr_tid[i]
                        s._next_peek_head[tid] = s._next_head[tid]
                        s._next_peek_parked[tid] = False
                s._pending_ppr_count = 0

            # --- Step 6: Execute pending clears (_next_*) ---
            for i in range(s._cfg_max_clears):
                if i < s._pending_pc_count:
                    tid = s._pending_pc_tid[i]
                    idx = s._next_head[tid]
                    for _ in range(s._cfg_depth):
                        if idx == s.INVALID:
                            break
                        next_idx = s._next_nxt_ptr[idx]
                        s._next_nxt_ptr[idx] = s._next_free_head
                        s._next_free_head = idx
                        # Track fresh entry write
                        upd = s._next_data_upd_count
                        s._next_data_upd_idx[upd] = idx
                        s._next_data_upd_val[upd] = _make_fresh_entry()
                        s._next_data_upd_count = upd + 1
                        idx = next_idx
                    s._next_head[tid] = s.INVALID
                    s._next_tail[tid] = s.INVALID
                    if not s._cfg_support_squash_at_idx:
                        s._next_count[tid] = 0
                    # The cursor has no entry to name -- and that is NEVER-SEATED,
                    # not PARKED: the queue was destroyed, so naming a future head
                    # is the right thing for it to do (ruling 2).
                    if s._cfg_enable_peek_port:
                        s._next_peek_head[tid] = s.INVALID
                        s._next_peek_parked[tid] = False

            # Clear pending clears
            s._pending_pc_count = 0

            # --- Step 7: Execute pending resets (_next_*) ---
            for i in range(s._cfg_max_resets):
                if i < s._pending_prst_count:
                    tid = s._pending_prst_tid[i]
                    if tid is None:
                        for t in range(s._cfg_num_threads):
                            curr = s._next_head[t]
                            for _ in range(s._cfg_depth):
                                if curr == s.INVALID:
                                    break
                                next_curr = s._next_nxt_ptr[curr]
                                s._next_nxt_ptr[curr] = s._next_free_head
                                s._next_free_head = curr
                                upd = s._next_data_upd_count
                                s._next_data_upd_idx[upd] = curr
                                s._next_data_upd_val[upd] = _make_fresh_entry()
                                s._next_data_upd_count = upd + 1
                                curr = next_curr
                            s._next_head[t] = s.INVALID
                            s._next_tail[t] = s.INVALID
                            if not s._cfg_support_squash_at_idx:
                                s._next_count[t] = 0
                            if s._cfg_enable_peek_port:
                                s._next_peek_head[t] = s.INVALID
                                s._next_peek_parked[t] = False
                    else:
                        curr = s._next_head[tid]
                        for _ in range(s._cfg_depth):
                            if curr == s.INVALID:
                                break
                            next_curr = s._next_nxt_ptr[curr]
                            s._next_nxt_ptr[curr] = s._next_free_head
                            s._next_free_head = curr
                            upd = s._next_data_upd_count
                            s._next_data_upd_idx[upd] = curr
                            s._next_data_upd_val[upd] = _make_fresh_entry()
                            s._next_data_upd_count = upd + 1
                            curr = next_curr
                        s._next_head[tid] = s.INVALID
                        s._next_tail[tid] = s.INVALID
                        if not s._cfg_support_squash_at_idx:
                            s._next_count[tid] = 0
                        if s._cfg_enable_peek_port:
                            s._next_peek_head[tid] = s.INVALID
                            s._next_peek_parked[tid] = False

            # Clear pending resets
            for i in range(s._cfg_max_resets):
                if i < s._pending_prst_count:
                    s._pending_prst_tid[i] = None
            s._pending_prst_count = 0


        s._compute_next = _compute_next

        # ------------------------------------------------------------------
        # CalleeIfcCL interfaces — Read (combinational)
        # ------------------------------------------------------------------

        def _find_in_next_data_upd(idx):
            """Search _next_data_upd* buffer for a pending data write at idx.

            _next_data_upd* is filled by @update_once (_compute_next) and
            committed by @update_ff next cycle.  Read methods check this
            buffer for same-cycle visibility of just-computed data.
            """
            # FIXG (2026-09-13): scan newest-first.  _next_data_upd* is
            # appended in program order and the @update_ff commit applies
            # entries in order (last write wins); the read path must
            # agree, otherwise a same-cycle reader of a slot written
            # twice (e.g. chkpt_alloc_ghr followed by a payload
            # rewrite) observes the stale pre-overwrite value.
            # R21/R_FV01 fix: constant for-range over the fixed buffer,
            # newest-first index via count-1-_k, break once the index
            # drops below 0 (i.e. past the valid window) — identical
            # priority to the old while i >= 0 loop.
            for _k in range(s._cfg_max_next_data_upd):
                i = s._next_data_upd_count - 1 - _k
                if i < 0:
                    break
                if s._next_data_upd_idx[i] == idx:
                    return s._next_data_upd_val[i]
            return None

        s._find_in_next_data_upd = _find_in_next_data_upd

        def get_oldest_method(tid):
            """Read the oldest entry for thread tid (O(1) single SRAM read).

            Reads _next_head (live state from @update_once) rather than
            _state_head (committed state one cycle behind).  Data is read
            from _state_data or _next_data_upd* (same-cycle visibility).
            Spec reference: Section 2.2.2 get_oldest(tid)
            Returns entry data, or None if empty.
            """
            if s._next_head[tid] == s.INVALID:
                return None
            idx = s._next_head[tid]
            data = s._find_in_next_data_upd(idx)
            return data if data is not None else s._state_data[idx]

        s.get_oldest = CalleeIfcCL(method=get_oldest_method, rdy=lambda: True)

        def get_by_index_method(idx):
            """Read entry at index (O(1) direct access).

            Checks pending alloc/insert data first for same-cycle visibility,
            then _next_data_upd* (just-computed data from @update_once),
            then committed _state_data.
            Spec reference: Section 2.2.2 get_by_index(idx)
            """
            # Search pending allocs for a same-cycle write to this index
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pa_count:
                    if (
                        s._pending_pa_idx[i] == idx
                        and s._pending_pa_data[i] is not None
                    ):
                        return s._pending_pa_data[i]
            # Search pending inserts for a same-cycle write to this index
            for i in range(s._cfg_max_inserts):
                if i < s._pending_pi_count:
                    if (
                        s._pending_pi_idx[i] == idx
                        and s._pending_pi_data[i] is not None
                    ):
                        return s._pending_pi_data[i]
            # Search _next_data_upd* for just-computed data (from @update_once)
            data = s._find_in_next_data_upd(idx)
            if data is not None:
                return data
            return s._state_data[idx]

        s.get_by_index = CalleeIfcCL(
            method=get_by_index_method, rdy=lambda: True
        )

        def is_full_method():
            """Check if SRAM is at capacity (global, including reserved)."""
            return s._find_free() == s.INVALID

        s.is_full = CalleeIfcCL(method=is_full_method, rdy=lambda: True)

        def is_empty_method(tid):
            """Check if SRAM is empty for a given thread (reads _next_head)."""
            return s._next_head[tid] == s.INVALID

        s.is_empty = CalleeIfcCL(method=is_empty_method, rdy=lambda: True)

        def head_method(tid):
            """Return head index for thread tid (reads _next_head)."""
            return s._next_head[tid]

        s.head = CalleeIfcCL(method=head_method, rdy=lambda: True)

        def next_ptr_method(idx):
            """Return next_ptr at index (reads _next_nxt_ptr)."""
            return s._next_nxt_ptr[idx]

        s.next_ptr = CalleeIfcCL(method=next_ptr_method, rdy=lambda: True)

        def tail_method(tid):
            """Return tail index for thread tid (reads _next_tail)."""
            return s._next_tail[tid]

        s.tail = CalleeIfcCL(method=tail_method, rdy=lambda: True)

        def free_head_method():
            """Return free list head index (reads _next_free_head)."""
            return s._next_free_head

        s.free_head = CalleeIfcCL(method=free_head_method, rdy=lambda: True)

        def depth_method():
            """Return depth."""
            return s._cfg_depth

        s.depth = CalleeIfcCL(method=depth_method, rdy=lambda: True)

        def count_method(tid):
            """Return count for thread tid (FTQ mode only).

            Reads _next_count (live state from @update_once) rather than
            _state_count (committed state one cycle behind).
            Includes pending allocations that haven't been committed yet
            (1-cycle pipeline delay in deferred allocation model).

            Assertion: only available when cfg_support_squash_at_idx=False.
            """
            assert not s._cfg_support_squash_at_idx, (
                "count[] is not available when cfg_support_squash_at_idx=True "
                "(BPU mode). Use count_entries() for debug/trace."
            )
            # Include pending allocs and push_backs (not yet committed by @update_ff)
            pending = 0
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pa_count:
                    if s._pending_pa_tid[i] == tid:
                        pending += 1
            for i in range(s._cfg_max_allocs):
                if i < s._pending_pb_count:
                    if s._pending_pb_tid[i] == tid:
                        pending += 1
            return s._next_count[tid] + pending

        s.count = CalleeIfcCL(method=count_method, rdy=lambda: True)

        def count_entries_method(tid):
            """Count entries for thread tid by walking the linked list.

            Reads _next_* (live state from @update_once).
            O(N) walk — debug/trace only.
            """
            cnt = 0
            curr = s._next_head[tid]
            for _ in range(s._cfg_depth):
                if curr == s.INVALID:
                    break
                cnt += 1
                curr = s._next_nxt_ptr[curr]
            return cnt

        s.count_entries = CalleeIfcCL(
            method=count_entries_method, rdy=lambda: True
        )

        # ------------------------------------------------------------------
        # CalleeIfcCL interfaces — Write (buffered for @update_ff)
        # ------------------------------------------------------------------

        def alloc_method(tid, data=None):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "alloc", tid, -1)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Reserve a free entry for thread tid's linked list.

            Spec reference: Frontend Block Spec Section 2.2.2 alloc(tid)
            Returns the index (bb_idx).

            CL discipline: This method only reserves the index and buffers
            the allocation. The actual SRAM write happens in @update_ff
            (auto-commit).  However, the data is written immediately to
            s._state_data[idx] so that combinational reads (same-cycle) see the
            correct payload.

            Raises RuntimeError if no free entry available or buffer full.
            """
            free_idx = s._find_free()
            if free_idx == s.INVALID:
                s._raise_no_free()
            assert s._pending_pa_count < s._cfg_max_allocs, (
                f"StorageManager: alloc buffer full "
                f"(cfg_max_allocs_per_cycle={s._cfg_max_allocs})"
            )

            # NOTE: data write is deferred to _process_pending Step 1
            # (@update_ff), following CL discipline that persistent state
            # is only modified inside @update_ff blocks.
            # Same-cycle readers will see the old entry until the next cycle.

            slot = s._pending_pa_count
            s._pending_pa_tid[slot] = tid
            s._pending_pa_idx[slot] = free_idx
            s._pending_pa_data[slot] = data
            s._pending_pa_count += 1
            return free_idx

        def alloc_rdy():
            # R20: _pending_pa_count is the write cursor into the fixed-size
            # _pending_pa_tid / _pending_pa_data arrays (both sized
            # _cfg_max_allocs). Checking count < len(array) guards all pending
            # vars from overflow. _pending_pa_idx is referenced transitively
            # via _find_free() -> _is_reserved().
            return (
                s._find_free() != s.INVALID
                and s._pending_pa_count < len(s._pending_pa_tid)
                and s._pending_pa_count < len(s._pending_pa_data)
            )

        s.alloc = CalleeIfcCL(method=alloc_method, rdy=alloc_rdy)

        def insert_after_method(tid, anchor_idx, data=None):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "insert", tid, anchor_idx)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Reserve a free entry and insert it after anchor_idx.

            Algorithm (linked-list insertion):
              1. Read _next_ptr[anchor_idx] -> NEXT
              2. Allocate new free entry NEW
              3. Link: _next_ptr[NEW] = NEXT, _next_ptr[anchor_idx] = NEW
              4. If anchor_idx was tail, update _state_tail[tid] = NEW

            If anchor_idx is INVALID, inserts at the head of the list.

            Only available when cfg_support_squash_at_idx=True (BPU mode).

            CL discipline: Same as alloc() — only reserves and buffers.
            @update_ff auto-commits.

            Returns the index of the newly inserted entry.
            Raises RuntimeError if no free entry available or buffer full.
            """
            assert (
                s._cfg_support_squash_at_idx
            ), "insert_after is only available when cfg_support_squash_at_idx=True"
            free_idx = s._find_free()
            if free_idx == s.INVALID:
                s._raise_no_free()
            assert s._pending_pi_count < s._cfg_max_inserts, (
                f"StorageManager: insert buffer full "
                f"(cfg_max_inserts_per_cycle={s._cfg_max_inserts})"
            )

            slot = s._pending_pi_count
            s._pending_pi_tid[slot] = tid
            s._pending_pi_anchor[slot] = anchor_idx
            s._pending_pi_idx[slot] = free_idx
            s._pending_pi_data[slot] = data
            s._pending_pi_count += 1
            return free_idx

        def insert_after_rdy():
            # R20: _pending_pi_count is the write cursor into the fixed-size
            # _pending_pi_tid / _pending_pi_anchor / _pending_pi_idx /
            # _pending_pi_data arrays. Checking count < len(array) guards all
            # pending vars from overflow.
            return (
                s._cfg_support_squash_at_idx
                and s._find_free() != s.INVALID
                and s._pending_pi_count < len(s._pending_pi_tid)
                and s._pending_pi_count < len(s._pending_pi_anchor)
                and s._pending_pi_count < len(s._pending_pi_idx)
                and s._pending_pi_count < len(s._pending_pi_data)
            )

        s.insert_after = CalleeIfcCL(
            method=insert_after_method, rdy=insert_after_rdy
        )

        def release_head_method(tid):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "release", tid, -1)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Buffer a release_head request for thread tid.

            Spec reference: Section 2.2.2 release_head(tid)
            Buffered for @update_ff processing.
            """
            assert s._pending_pr_count < s._cfg_max_releases, (
                f"StorageManager: release_head buffer full "
                f"(cfg_max_releases_per_cycle={s._cfg_max_releases})"
            )
            s._pending_pr_tid[s._pending_pr_count] = tid
            s._pending_pr_count += 1

        def release_head_rdy():
            # R20: _pending_pr_count is the write cursor into the fixed-size
            # _pending_pr_tid array. Checking count < len(array) guards both
            # pending vars from overflow.
            return s._pending_pr_count < len(s._pending_pr_tid)

        s.release_head = CalleeIfcCL(
            method=release_head_method, rdy=release_head_rdy
        )

        def squash_to_method(tid, anchor_idx):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "squash", tid, anchor_idx)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Buffer a squash_to request for thread tid.

            Spec reference: Frontend Block Spec Section 2.2.2 squash_to(tid, bb_idx)
            Buffered for @update_ff processing.

            Only available when cfg_support_squash_at_idx=True (BPU mode).
            """
            assert (
                s._cfg_support_squash_at_idx
            ), "squash_to is only available when cfg_support_squash_at_idx=True"
            assert s._pending_ps_count < s._cfg_max_squashes, (
                f"StorageManager: squash buffer full "
                f"(cfg_max_squashes_per_cycle={s._cfg_max_squashes})"
            )
            s._pending_ps_tid[s._pending_ps_count] = tid
            s._pending_ps_anchor[s._pending_ps_count] = anchor_idx
            s._pending_ps_count += 1

        def squash_to_rdy():
            # R20: _pending_ps_count is the write cursor into the fixed-size
            # _pending_ps_tid / _pending_ps_anchor arrays. Checking count <
            # len(array) guards all pending vars from overflow.
            return (
                s._cfg_support_squash_at_idx
                and s._pending_ps_count < len(s._pending_ps_tid)
                and s._pending_ps_count < len(s._pending_ps_anchor)
            )

        s.squash_to = CalleeIfcCL(method=squash_to_method, rdy=squash_to_rdy)

        # ADR-0043 hygiene (B3, 2026-09-12): expose the reachability
        # check the Tolerant squash_to uses, so callers can align their
        # truncations with the hist side's no-op semantics.
        s.is_reachable = CalleeIfcCL(
            method=lambda tid, idx: s._is_reachable_next(tid, idx),
            rdy=lambda: True,
            Type=None,
        )

        def reset_method(tid=None):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "reset", tid, -1)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Buffer a reset request.

            If tid is None, reset all threads.
            Spec reference: Frontend Block Spec Section 2.2.2 reset(tid)
            Buffered for @update_ff processing.
            """
            assert s._pending_prst_count < s._cfg_max_resets, (
                f"StorageManager: reset buffer full "
                f"(cfg_max_resets_per_cycle={s._cfg_max_resets})"
            )
            s._pending_prst_tid[s._pending_prst_count] = tid
            s._pending_prst_count += 1

        def reset_rdy():
            # R20: _pending_prst_count is the write cursor into the fixed-size
            # _pending_prst_tid array. Checking count < len(array) guards both
            # pending vars from overflow.
            return s._pending_prst_count < len(s._pending_prst_tid)

        s.reset_storage = CalleeIfcCL(method=reset_method, rdy=reset_rdy)

        def write_entry_method(idx, data):
            """Write entry data at index (post-allocation field update).

            Buffered for @update_ff processing.  The actual write to data[]
            happens in _process_pending Step 2b.
            """
            assert (
                s._pending_we_count < s._cfg_max_write_entries
            ), f"StorageManager: write_entry buffer full (max {s._cfg_max_write_entries} per cycle)"
            s._pending_we_idx[s._pending_we_count] = idx
            s._pending_we_data[s._pending_we_count] = data
            s._pending_we_count += 1

        s.write_entry = CalleeIfcCL(
            method=write_entry_method,
            # R20: _pending_we_count is the write cursor into the fixed-size
            # _pending_we_idx / _pending_we_data arrays. Checking count <
            # len(array) guards all pending vars from overflow.
            rdy=lambda: (
                s._pending_we_count < len(s._pending_we_idx)
                and s._pending_we_count < len(s._pending_we_data)
            ),
        )

        # ------------------------------------------------------------------
        # FTQ-specific CalleeIfcCL interfaces
        # (available when cfg_support_squash_at_idx=False)
        # ------------------------------------------------------------------

        def push_back_method(tid):
            """Allocate a slot, link it to tid's tail, return the index.

            FTQ mode: increments count[tid].
            Like alloc() but without data (caller writes via write_entry).

            Returns INVALID if no free slot or buffer full.
            """
            free_idx = s._find_free()
            if free_idx == s.INVALID:
                return s.INVALID
            if s._pending_pb_count >= s._cfg_max_allocs:
                return s.INVALID

            slot = s._pending_pb_count
            s._pending_pb_tid[slot] = tid
            s._pending_pb_idx[slot] = free_idx
            s._pending_pb_data[slot] = None
            s._pending_pb_count += 1
            return free_idx

        def push_back_rdy():
            # R20: _pending_pb_count is the write cursor into the fixed-size
            # _pending_pb_tid / _pending_pb_idx / _pending_pb_data arrays.
            # Checking count < len(array) guards all pending vars from overflow.
            return (
                s._find_free() != s.INVALID
                and s._pending_pb_count < len(s._pending_pb_tid)
                and s._pending_pb_count < len(s._pending_pb_idx)
                and s._pending_pb_count < len(s._pending_pb_data)
            )

        s.push_back = CalleeIfcCL(method=push_back_method, rdy=push_back_rdy)

        def pop_front_method(tid):
            """Buffer a pop_front request for thread tid.

            FTQ mode: decrements count[tid].
            Buffered for @update_ff processing.
            Returns None (no caller-visible result mechanism currently).
            """
            assert s._pending_pp_count < s._cfg_max_pops, (
                f"StorageManager: pop buffer full "
                f"(cfg_max_pops_per_cycle={s._cfg_max_pops})"
            )
            s._pending_pp_tid[s._pending_pp_count] = tid
            s._pending_pp_count += 1
            return None

        def pop_front_rdy():
            # R20: _pending_pp_count is the write cursor into the fixed-size
            # _pending_pp_tid array. Checking count < len(array) guards both
            # pending vars from overflow.
            # ADR-0052 D9.2: the 1st port is ready whenever the pending-pop buffer
            # has room.  It used to test the cursor's read-stall as well, which made
            # a DROPPED pop look like back-pressure from the caller -- but the SM
            # cleared the buffered pop anyway, so nothing was waiting on it.
            return s._pending_pp_count < len(s._pending_pp_tid)

        s.pop_front = CalleeIfcCL(method=pop_front_method, rdy=pop_front_rdy)

        def peek_front_method(tid):
            """Return head entry for tid without removing. Returns None if empty."""
            if s._next_head[tid] == s.INVALID:
                return None
            idx = s._next_head[tid]
            data = s._find_in_next_data_upd(idx)
            return data if data is not None else s._state_data[idx]

        s.peek_front = CalleeIfcCL(method=peek_front_method, rdy=lambda: True)

        # ------------------------------------------------------------------
        # Request-cursor (2nd read) port CalleeIfcCLs (cfg_enable_peek_port)
        # The cursor is a SECOND read position over the chain, and it is the
        # fetch target Fetch has not asked bytes for yet.  The 1st port
        # (pop_front) does not consult it: ADR-0052 D9.2 deleted the
        # read-stall coupling, which used to refuse a pop and then drop it.
        # ------------------------------------------------------------------

        def peek_peek_method(tid):
            """Return the entry at the peek port's position, or None.

            Reads _next_peek_head's entry via the same _find_in_next_data_upd
            -> _state_data path as peek_front (0-cycle from committed SM
            state).

            ADR-0052 D13 ruling 2: an UNSEATED cursor reports the HEAD.  The cursor
            is a position INSIDE the queue, and the only thing that un-seats it is a
            clear -- and a clear is whole-thread, because a squash never names an
            entry.  So cold start, post-squash recovery and steady-state tracking are
            one rule as seen from the consumer, which is what lets Fetch read the
            queue through this single port and hold no head copy of its own.  The
            paired law is already in _compute_next Step 5b: an advance from an
            unseated cursor seats it ON the head.

            Returns None only when the queue itself has no head.
            """
            if not s._cfg_enable_peek_port:
                return None
            if s._next_peek_parked[tid]:
                # PARKED names nothing.  Reading the head here would hand back an
                # entry the requester already claimed.
                return None
            idx = s._next_peek_head[tid]
            if idx == s.INVALID:
                # NEVER-SEATED: the head (ruling 2).
                idx = s._next_head[tid]
                if idx == s.INVALID:
                    return None
            data = s._find_in_next_data_upd(idx)
            return data if data is not None else s._state_data[idx]

        s.peek_peek = CalleeIfcCL(method=peek_peek_method, rdy=lambda: True)

        def peek_advance_method(tid):
            """Buffer a peek-advance request for thread tid.

            Advances the peek cursor one entry forward (processed in
            _compute_next Step 5b).  When the peek is INVALID, the advance
            positions it on the head (start tracking).
            """
            assert s._pending_pp2_count < s._cfg_max_peek_advances, (
                f"StorageManager: peek-advance buffer full "
                f"(cfg_max_peek_advances={s._cfg_max_peek_advances})"
            )
            s._pending_pp2_tid[s._pending_pp2_count] = tid
            s._pending_pp2_count += 1

        def peek_advance_rdy():
            return s._pending_pp2_count < len(s._pending_pp2_tid)

        s.peek_advance = CalleeIfcCL(
            method=peek_advance_method, rdy=peek_advance_rdy
        )

        def peek_reset_method(tid):
            """Buffer a request to re-seat the cursor on the head for thread tid.

            Processed in _compute_next Step 5c, in the SAME cycle, independent of
            the SM clear/reset 1-cycle commit latency.  Two callers want it: the FTQ
            on squash/reset (the chain it tracked is gone) and, since ADR-0052 D9
            rule (i), Fetch's requester after a path destroyed the prefetch buffer
            while the chain survived.  The action is per thread and idempotent -- a
            seat is a seat -- so a second request for a thread already buffered here
            is DROPPED rather than growing the buffer: both ask for the same value of
            `_next_peek_head[tid]`.  Without the collapse the 1-deep buffer asserted
            on `rv64uc-p-rvc`, where a squash reset and a re-arm land together.
            """
            for i in range(s._cfg_max_peek_advances):
                if (
                    i < s._pending_ppr_count
                    and s._pending_ppr_tid[i] == tid
                ):
                    return
            assert s._pending_ppr_count < s._cfg_max_peek_advances, (
                f"StorageManager: peek-reset buffer full "
                f"(cfg_max_peek_advances={s._cfg_max_peek_advances})"
            )
            s._pending_ppr_tid[s._pending_ppr_count] = tid
            s._pending_ppr_count += 1

        def peek_reset_rdy():
            return s._pending_ppr_count < len(s._pending_ppr_tid)

        s.peek_reset = CalleeIfcCL(
            method=peek_reset_method, rdy=peek_reset_rdy
        )

        def clear_method(tid):
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cur[_pair_cur_n[0]] = (_pair_tag, "clear", tid, -1)
                _pair_cur_n[0] += 1
# VAND-PAIR-END
            """Buffer a clear request for thread tid.

            FTQ mode: frees all entries for tid, resets head/tail/count.
            Buffered for @update_ff processing.
            """
            assert s._pending_pc_count < s._cfg_max_clears, (
                f"StorageManager: clear buffer full "
                f"(cfg_max_clears_per_cycle={s._cfg_max_clears})"
            )
            s._pending_pc_tid[s._pending_pc_count] = tid
            s._pending_pc_count += 1

        def clear_rdy():
            # R20: _pending_pc_count is the write cursor into the fixed-size
            # _pending_pc_tid array. Checking count < len(array) guards both
            # pending vars from overflow.
            return s._pending_pc_count < len(s._pending_pc_tid)

        s.clear = CalleeIfcCL(method=clear_method, rdy=clear_rdy)

        # ------------------------------------------------------------------
        # @update_once — compute _next_* from _state_* + pending_*
        # ------------------------------------------------------------------

        @update_once
        def up_process():
            s._compute_next()

        # ------------------------------------------------------------------
        # @update_ff — commit _next_* → _state_* (5-layer pattern Layer 5)
        # ------------------------------------------------------------------

        @update_ff
        def up_storage_manager():
# VAND-PAIR-BEGIN
            if _pair_on:
                _pair_cyc[0] += 1
                s._pair_out[0] = (_pair_cur[:_pair_cur_n[0]], _pair_cyc[0])
                _pair_cur_n[0] = 0
# VAND-PAIR-END
            if s.reset:
                # State variables — whole-array reset matching construct initial values
                s._state_data = [_make_fresh_entry()] * cfg_depth
                s._state_nxt_ptr = [s.INVALID] * cfg_depth
                s._state_head = [s.INVALID] * cfg_num_threads
                s._state_tail = [s.INVALID] * cfg_num_threads
                s._state_count = [0] * cfg_num_threads
                s._state_free_head = 0
                # Free list initialization (separate from per-element reset)
                for i in range(cfg_depth - 1):
                    s._state_nxt_ptr[i] = i + 1
                s._state_nxt_ptr[cfg_depth - 1] = s.INVALID
                if s._cfg_enable_peek_port:
                    s._state_peek_head = [s.INVALID] * cfg_num_threads
                    s._state_peek_parked = [False] * cfg_num_threads

                # Next-state variables — MUST match _state_* values to prevent
                # @update_ff from committing stale _next_* if @update_once
                # hasn't re-initialized them from _state_* yet.
                s._next_nxt_ptr = [0] * cfg_depth
                for i in range(cfg_depth - 1):
                    s._next_nxt_ptr[i] = i + 1
                s._next_nxt_ptr[cfg_depth - 1] = s.INVALID
                s._next_head = [s.INVALID] * cfg_num_threads
                s._next_tail = [s.INVALID] * cfg_num_threads
                s._next_count = [0] * cfg_num_threads
                s._next_free_head = 0
                s._next_data_upd_idx = [s.INVALID] * s._cfg_max_next_data_upd
                s._next_data_upd_val = [None] * s._cfg_max_next_data_upd
                s._next_data_upd_count = 0
                if s._cfg_enable_peek_port:
                    s._next_peek_head = [s.INVALID] * cfg_num_threads
                    # ADR-0052 D13 ruling 2's third seat state: a reset un-parks as
                    # well as un-seats, so a park from before the reset cannot name
                    # nothing on a freshly emptied chain.
                    s._next_peek_parked = [False] * cfg_num_threads
                    # R17 fix: reset value must exactly match the construct
                    # initial value (`[0] * cfg_max_peek_advances`).
                    s._pending_pp2_tid = [0] * cfg_max_peek_advances
                    s._pending_pp2_count = 0
                    s._pending_ppr_tid = [0] * cfg_max_peek_advances
                    s._pending_ppr_count = 0

                # Pending buffers — clear during reset (stale pending ops from before
                # reset would assert-fail if consumed against freshly reset state)
                s._pending_pa_tid = [0] * cfg_max_allocs_per_cycle
                s._pending_pa_idx = [s.INVALID] * cfg_max_allocs_per_cycle
                s._pending_pa_data = [None] * cfg_max_allocs_per_cycle
                s._pending_pa_count = 0

                s._pending_pb_tid = [0] * cfg_max_allocs_per_cycle
                s._pending_pb_idx = [s.INVALID] * cfg_max_allocs_per_cycle
                s._pending_pb_data = [None] * cfg_max_allocs_per_cycle
                s._pending_pb_count = 0

                s._pending_we_idx = [
                    s.INVALID
                ] * cfg_max_write_entries_per_cycle
                s._pending_we_data = [None] * cfg_max_write_entries_per_cycle
                s._pending_we_count = 0

                s._pending_pi_tid = [0] * cfg_max_inserts_per_cycle
                s._pending_pi_anchor = [s.INVALID] * cfg_max_inserts_per_cycle
                s._pending_pi_idx = [s.INVALID] * cfg_max_inserts_per_cycle
                s._pending_pi_data = [None] * cfg_max_inserts_per_cycle
                s._pending_pi_count = 0

                s._pending_ps_tid = [0] * cfg_max_squashes_per_cycle
                s._pending_ps_anchor = [s.INVALID] * cfg_max_squashes_per_cycle
                s._pending_ps_count = 0

                s._pending_pr_tid = [0] * cfg_max_releases_per_cycle
                s._pending_pr_count = 0

                s._pending_pp_tid = [0] * cfg_max_pops_per_cycle
                s._pending_pp_count = 0

                s._pending_pc_tid = [0] * cfg_max_clears_per_cycle
                s._pending_pc_count = 0

                s._pending_prst_tid = [None] * cfg_max_resets_per_cycle
                s._pending_prst_count = 0

                # R17: VAND-PAIR diag hand-off cell — reset to its construct
                # initial value (env-gated; no datapath effect).
                s._pair_out = [None]
            else:
                # Commit _next_* → _state_* (computed by up_process)
                s._state_free_head = s._next_free_head
                for i in range(s._cfg_depth):
                    s._state_nxt_ptr[i] = s._next_nxt_ptr[i]
                for tid in range(s._cfg_num_threads):
                    s._state_head[tid] = s._next_head[tid]
                    s._state_tail[tid] = s._next_tail[tid]
                    s._state_count[tid] = s._next_count[tid]
                    if s._cfg_enable_peek_port:
                        s._state_peek_head[tid] = s._next_peek_head[tid]
                        s._state_peek_parked[tid] = s._next_peek_parked[tid]
                # Apply data updates recorded by _compute_next
                for i in range(
                    s._cfg_depth * s._cfg_num_threads
                    + s._cfg_max_write_entries
                    + s._cfg_max_allocs
                    + s._cfg_max_releases
                    + s._cfg_max_pops
                ):
                    if i < s._next_data_upd_count:
                        s._state_data[s._next_data_upd_idx[i]] = (
                            s._next_data_upd_val[i]
                        )

        # ------------------------------------------------------------------
        # Constraints: callee methods store pending_* before up_process reads.
        # PyMTL3 globally orders all @update_ff before all @update_once,
        # so up_storage_manager (@update_ff) needs no explicit edge.
        # ------------------------------------------------------------------
        s.add_constraints(
            M(s.alloc) < U(up_process),
            M(s.alloc.rdy) < U(up_process),
            M(s.push_back) < U(up_process),
            M(s.push_back.rdy) < U(up_process),
            M(s.insert_after) < U(up_process),
            M(s.insert_after.rdy) < U(up_process),
            M(s.release_head) < U(up_process),
            M(s.release_head.rdy) < U(up_process),
            M(s.squash_to) < U(up_process),
            M(s.squash_to.rdy) < U(up_process),
            M(s.write_entry) < U(up_process),
            M(s.pop_front) < U(up_process),
            M(s.pop_front.rdy) < U(up_process),
            M(s.clear) < U(up_process),
            M(s.clear.rdy) < U(up_process),
            M(s.reset_storage) < U(up_process),
            M(s.reset_storage.rdy) < U(up_process),
            M(s.get_by_index) < U(up_process),
            # PendingVarCheckPass: missing constraint
            M(s.alloc) < M(s.count),
            M(s.alloc.rdy) < M(s.count),
            M(s.alloc) < M(s.get_by_index),
            M(s.alloc.rdy) < M(s.get_by_index),
            M(s.insert_after) < M(s.get_by_index),
            M(s.insert_after.rdy) < M(s.get_by_index),
            M(s.push_back) < M(s.count),
            M(s.push_back.rdy) < M(s.count),
        )
        if s._cfg_enable_peek_port:
            s.add_constraints(
                M(s.peek_advance) < U(up_process),
                M(s.peek_advance.rdy) < U(up_process),
                M(s.peek_reset) < U(up_process),
                M(s.peek_reset.rdy) < U(up_process),
            )

        s.up_process = up_process
        s.up_storage_manager = up_storage_manager


# Backward-compatible alias
StorageManager = StorageManagerCL
