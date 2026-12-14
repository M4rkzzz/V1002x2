from array import array
from collections import deque

CFG = {
    "window": 1024,
    "stride": 256,
    "repeat32": 0.55,
    "novel16": 0.2,
    "max_period": 64,
    "confirmations": 2,
}


class PathologicalLoopBreaker:
    def __init__(self):
        self.buf = deque(maxlen=CFG["window"])
        self.count = self.hits = 0
        self.seen32 = set()
        self.seen16 = set()
        self.repeats = deque(maxlen=CFG["window"] - 31)

    def push(self, t):
        self.buf.append(t)
        self.count += 1
        tail = CFG["stride"]
        if self.count % tail:
            return False
        x = tuple(self.buf)
        raw = array("I", x).tobytes()

        # Score only the current window, but match against the entire preceding stream.
        def recent(k):
            return [raw[4 * (j - k) : 4 * j] for j in range(max(k, len(x) - tail + 1), len(x) + 1)]

        for gram in recent(32):
            self.repeats.append(gram in self.seen32)
            self.seen32.add(gram)
        h = set(recent(16))
        novel = len(h - self.seen16) / tail
        self.seen16.update(h)
        if len(x) < CFG["window"]:
            return False
        repeat = sum(self.repeats) / len(self.repeats)
        periodic = any(x[-tail:-p] == x[-tail + p :] for p in range(1, CFG["max_period"] + 1))
        bad = periodic or (repeat >= CFG["repeat32"] and novel <= CFG["novel16"])
        self.hits = self.hits + 1 if bad else 0
        return self.hits >= CFG["confirmations"]
