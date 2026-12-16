"""The server half of the watchdog: a status and stop port on its own thread (H-5).

The instrument server answers one request at a time on its main thread, and
every PyJEM / COM call stays there. A watchdog asking that thread "are you
alive?" would wait behind whatever it is doing -- a 30 s camera stall and a
dead process look the same. So the server also runs this: a second thread in
the **same process**, on its own port (the main port + 1 by default), that

- answers ``status`` at once: alive, the instruction in hand and for how long,
  whether a stop is requested, and the last read-only readings the main thread
  sampled between requests (stage status, blanker, and the vacuum / valve
  readers declared at start-up);
- takes ``stop``, which only **sets a flag** -- reason, who, when.

**This thread never calls PyJEM.** The main thread acts on the flag: it
checks it between PyJEM calls in the long waits (EDS, stage), ends an MDP hold,
blanks the beam, and refuses anything that would expose the specimen until
``clear_stop`` arrives. Reads stay allowed, so the state can be inspected.

Python 3.8-compatible; stdlib, pyzmq and ``wirecodec`` only: this file is staged onto the
microscope PCs with the server.
"""

from __future__ import annotations

import threading
import time

from .wirecodec import receive_request, send_reply

#: Instructions still served while a stop is in force: reads, lock and hold
#: bookkeeping, and the blanker (the safe state is reached through it).
ALLOWED_WHILE_STOPPED = frozenset({
    "mdp_hold_end", "release_lock", "acquire_lock", "lock_status", "set_beam_blanked",
    "release_mdp",
})


class WatchdogStop(RuntimeError):
    """Raised inside a long handler when the watchdog asked the server to stop."""


class ServerWatch:
    """State shared by the main loop and the watch thread. Every access is locked."""

    def __init__(self, build=None):
        self._lock = threading.Lock()
        self.started = time.time()
        self.build = build or {}
        self._busy = None
        self._busy_since = None
        self._client = None
        self._handled = 0
        self._stop = None
        self._stop_acted = False
        self._sample = {}
        self._sample_time = None

    # --- the main thread --------------------------------------------------

    def begin(self, instruction, client_id=None):
        with self._lock:
            self._busy, self._busy_since, self._client = instruction, time.time(), client_id

    def end(self):
        with self._lock:
            self._busy, self._busy_since = None, None
            self._handled += 1

    def record_sample(self, sample):
        with self._lock:
            self._sample, self._sample_time = dict(sample), time.time()

    def stop_reason(self):
        """``"<by>: <reason>"`` while a stop is in force, else None. Cheap: a flag."""
        with self._lock:
            if self._stop is None:
                return None
            return "%s: %s" % (self._stop["by"], self._stop["reason"])

    def take_action(self):
        """True once per stop: the main thread then reaches the safe state."""
        with self._lock:
            if self._stop is None or self._stop_acted:
                return False
            self._stop_acted = True
            return True

    def check(self):
        """Call between PyJEM calls in a long handler; raises when stopped."""
        reason = self.stop_reason()
        if reason is not None:
            raise WatchdogStop("stopped by the %s" % (reason,))

    # --- the watch thread -----------------------------------------------------

    def request_stop(self, reason, by="watchdog"):
        with self._lock:
            if self._stop is None:
                self._stop = {"reason": str(reason), "by": str(by), "time_unix": time.time()}
                self._stop_acted = False
            return dict(self._stop)

    def clear_stop(self, by="operator"):
        with self._lock:
            was, self._stop, self._stop_acted = self._stop, None, False
            return {"cleared": was is not None, "by": str(by)}

    def status(self):
        with self._lock:
            now = time.time()
            return {
                "alive": True, "server_time_unix": now,
                "up_s": now - self.started, "build": self.build,
                "busy": self._busy, "client_id": self._client,
                "busy_s": None if self._busy_since is None else now - self._busy_since,
                "handled": self._handled,
                "stop": dict(self._stop) if self._stop else None,
                "stop_acted": self._stop_acted,
                "sample": dict(self._sample),
                "sample_age_s": None if self._sample_time is None else now - self._sample_time,
            }


def handle(watch, message):
    """One watch-port request -> reply. Pure: the thread's loop only does I/O."""
    kind = message.get("type") if isinstance(message, dict) else None
    if kind == "status":
        return {"reply_message": "ok", "reply_data": watch.status()}
    if kind == "stop":
        stop = watch.request_stop(message.get("reason") or "stop requested",
                                  by=message.get("by") or "watchdog")
        print("[WARN] watchdog stop requested: %s (%s)" % (stop["reason"], stop["by"]))
        return {"reply_message": "ok", "reply_data": stop}
    if kind == "clear_stop":
        cleared = watch.clear_stop(by=message.get("by") or "operator")
        print("[INFO] watchdog stop cleared by %s" % (cleared["by"],))
        return {"reply_message": "ok", "reply_data": cleared}
    if kind == "ping":
        return {"reply_message": "pinged", "reply_data": None}
    return {"reply_message": "error: unknown watch instruction %r" % (kind,),
            "reply_data": None}


def start_watch_thread(ctx, address, watch):
    """Serve ``handle`` on ``address`` from a daemon thread; returns (thread, stop event)."""
    import zmq

    halt = threading.Event()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(address)

    def loop():
        try:
            while not halt.is_set():
                if not sock.poll(500):
                    continue
                try:
                    message, reply = receive_request(sock)
                    if message is not None:
                        reply = handle(watch, message)
                except Exception as exc:  # a malformed request must not end the thread
                    reply = {"reply_message": "error: %s: %s" % (type(exc).__name__, exc),
                             "reply_data": None}
                send_reply(sock, reply)
        finally:
            sock.close(0)

    thread = threading.Thread(target=loop, name="nimbus-watch", daemon=True)
    thread.start()
    return thread, halt
