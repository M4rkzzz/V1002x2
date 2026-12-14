"""Host state only. All GPU writes go to existing Branch storage on runner stream."""
class LateBind:
    def __init__(self):
        self.pending = self.discarded = self.direct_owner = None
        self._active_host = self._defer_host = False
        self._linear_clean = True

    def begin_native(self, owner, active):
        # Branch.begin has issued the original prefill fill already.
        self._active_host = active
        self.direct_owner = owner if active else None
        self._linear_clean = not active

    def active(self, s, value):
        if value != self._active_host:
            s.active.fill_(value)
            self._active_host = value

    def defer(self, s, value):
        if value != self._defer_host:
            s.defer_flag.fill_(int(value))
            self._defer_host = value

    def linear(self, s):
        s.enabled = False
        s.stochastic = None
        self.active(s, False)
        if not self._linear_clean:
            s.plan.copy_(s.table[-1])
            s.path.copy_(s.linear)
            s.count.zero_()
            s.code.fill_(5039)
            self._linear_clean = True

    def interrupt_native(self, s, slots, buffer):
        # Native greedy had no host ticket. Its selector saved the original
        # linear chain inside the same CTA, before overwriting draft IDs.
        owner = self.direct_owner
        if owner is not None:
            buffer[slots[owner], :7].copy_(s.private_ids)
            self.direct_owner = None

    def admit(self, s, slots, buffer):
        # Cold path only: requests have been registered but no inputs gathered.
        if len(slots) > 1 and not self._defer_host:
            self.pending = None  # cancel a survivor re-arm in this same step
            self.interrupt_native(s, slots, buffer)
            self.linear(s)

    def stage(self, s, owner, mode, options=None):
        self.pending = (owner, mode, options) if mode else None
        self.active(s, bool(mode))
        if mode:
            self._linear_clean = False

    def bind(self, s, rows, drafts, step8, slots, buffer):
        ticket, self.pending = self.pending, None
        self.discarded = None
        s.stochastic = None
        if ticket and ticket[1] == 'resume':
            # Linear plan is already installed. A proposal is only imminent now,
            # not when the other request was removed (possibly an empty step).
            if ticket[0] in rows and drafts.get(ticket[0]):
                self.active(s, True)
                s.enabled = True
                self.begin_native(ticket[0], True)
            return
        self.defer(s, True)
        if ticket:
            rid, mode, options = ticket
            if step8 and len(rows) == 1 and rows.get(rid) == 8 and len(drafts.get(rid, ())) == 7:
                buffer[slots[rid], :7].copy_(s.private_ids)
                s.enabled = True
                s.stochastic = options
                return
            self.discarded = ticket[:2]
        self.linear(s)

    def remove(self, s, rid, random, slots, greedy):
        if self.direct_owner == rid:
            self.direct_owner = None
        if self.pending and self.pending[0] == rid:
            self.pending = None
        if random:
            return
        if self._defer_host:
            self.pending = self.discarded = None
            self.linear(s)
            self.defer(s, False)
        # A surviving single greedy request can lack a new prefill boundary.
        # Its first verification uses identity plan + the last linear drafts.
        if len(slots) == 1 and not self._active_host and s.dynamic_ok:
            owner, index = next(iter(slots.items()))
            if greedy[index]:
                self.pending = (owner, 'resume', None)
