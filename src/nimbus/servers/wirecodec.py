"""The message format between client and server: JSON plus raw array frames (H-8).

Until wire 2.0 the messages were pickles, and ``pickle.loads`` runs whatever
code the sender puts in them: anyone who could reach a server port could run
code on the microscope PC. Nothing here can execute anything.

A message is a ZMQ multipart message:

- frame 0: ``MAGIC`` followed by one JSON document, ``{"body": ..., "arrays":
  [{"dtype": "<u2", "shape": [2048, 2048]}, ...]}``;
- frames 1..n: the raw C-order bytes of each array, in that order. In the body
  an array is the placeholder ``{"__ndarray__": i}``.

What JSON does not carry as it was:

- **tuples arrive as lists**;
- NumPy scalars become the plain Python number;
- **NaN and infinity are refused** as scalars, naming the field (send None for
  "no value"). Inside an array they are ordinary bytes and pass;
- dictionary keys must be strings: JSON would turn ``1`` into ``"1"`` silently;
- anything else (bytes, datetimes, object arrays) is refused, naming the field.

``MAGIC`` starts with ``}.``, which a pickle reader takes for a complete empty
dict and ignores the rest. So a server from before wire 2.0, whose loop dies on
bytes it cannot unpickle, answers "unknown instruction" to a new client instead
of crashing, and an old client reads an empty reply from a new server. Both
sides then say "re-stage". It makes nothing here readable as a pickle.

Python 3.8-compatible, stdlib + numpy: staged onto the microscope PCs with the
server, and imported by the client, so both ends run the same code.
"""

from __future__ import annotations

import json
import math

import numpy as np

MAGIC = b"}.nimbus-wire-2\n"

PLACEHOLDER = "__ndarray__"

#: bool, signed, unsigned, float, complex. Never object ("O"), which is how an
#: array smuggles arbitrary Python objects, nor strings and datetimes.
ARRAY_KINDS = "biufc"

#: Arrays have at most this many axes on any route; a bound on what is parsed.
MAX_NDIM = 8


class WireFormatError(ValueError):
    """Bytes that are not a nimbus message, or a value that cannot be sent."""


def encode(message):
    """``message`` as a list of frames for ``send_multipart``."""
    arrays = []
    frames = []
    body = _plain(message, "message", arrays, frames)
    header = json.dumps({"body": body, "arrays": arrays},
                        allow_nan=False, separators=(",", ":"))
    return [MAGIC + header.encode("utf-8")] + frames


def _plain(value, where, arrays, frames):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in ARRAY_KINDS:
            raise WireFormatError("%s: an array of dtype %s cannot be sent"
                                  % (where, value.dtype))
        arrays.append({"dtype": value.dtype.str, "shape": list(value.shape)})
        frames.append(value.tobytes(order="C"))
        return {PLACEHOLDER: len(arrays) - 1}
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WireFormatError("%s: %r cannot be sent; None means no value" % (where, value))
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v, "%s[%d]" % (where, i), arrays, frames)
                for i, v in enumerate(value)]
    if isinstance(value, dict):
        plain = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise WireFormatError("%s: key %r is not a string" % (where, key))
            if key == PLACEHOLDER:
                raise WireFormatError("%s: %r is reserved" % (where, key))
            plain[key] = _plain(item, "%s.%s" % (where, key), arrays, frames)
        return plain
    raise WireFormatError("%s: a %s cannot be sent" % (where, type(value).__name__))


def decode(frames):
    """The message in ``frames``; ``WireFormatError`` for anything else."""
    if not frames or not bytes(frames[0][:len(MAGIC)]) == MAGIC:
        raise WireFormatError(
            "not a nimbus wire-2 message. The other side is probably from before "
            "wire 2.0: re-stage the server (`nimbus stage-server`) and restart it, "
            "with the client from the same checkout")
    try:
        header = json.loads(bytes(frames[0][len(MAGIC):]).decode("utf-8"),
                            parse_constant=_refuse_constant)
    except WireFormatError:
        raise
    except (ValueError, RecursionError) as exc:
        raise WireFormatError("unreadable message header: %s" % (exc,))
    if not isinstance(header, dict) or set(header) != {"body", "arrays"} \
            or not isinstance(header["arrays"], list):
        raise WireFormatError("a message header needs exactly body and arrays")
    specs = header["arrays"]
    if len(specs) != len(frames) - 1:
        raise WireFormatError("the header declares %d array(s), %d arrived"
                              % (len(specs), len(frames) - 1))
    arrays = [_array(spec, frame, i) for i, (spec, frame) in enumerate(zip(specs, frames[1:]))]
    try:
        return _restore(header["body"], arrays)
    except RecursionError:
        raise WireFormatError("the message is nested too deeply")


def _refuse_constant(name):
    raise WireFormatError("%s is not allowed in a message" % (name,))


def _array(spec, frame, i):
    try:
        dtype = np.dtype(str(spec["dtype"]))
        shape = spec["shape"]
    except (TypeError, KeyError, ValueError, SyntaxError) as exc:
        raise WireFormatError("array %d: unreadable description: %s" % (i, exc))
    if dtype.kind not in ARRAY_KINDS:
        raise WireFormatError("array %d: dtype %s is not allowed" % (i, dtype))
    if not isinstance(shape, list) or len(shape) > MAX_NDIM or \
            not all(type(n) is int and n >= 0 for n in shape):
        raise WireFormatError("array %d: bad shape %r" % (i, shape))
    expected = dtype.itemsize
    for n in shape:
        expected *= n
    if expected != len(frame):
        raise WireFormatError("array %d: %s %s needs %d bytes, %d arrived"
                              % (i, dtype, shape, expected, len(frame)))
    # A copy, so the array is writable, as an unpickled one was.
    return np.frombuffer(frame, dtype=dtype).reshape(shape).copy()


def _restore(value, arrays):
    if isinstance(value, list):
        return [_restore(v, arrays) for v in value]
    if isinstance(value, dict):
        if PLACEHOLDER in value:
            index = value[PLACEHOLDER]
            if len(value) != 1 or type(index) is not int or not 0 <= index < len(arrays):
                raise WireFormatError("bad array reference %r" % (value,))
            return arrays[index]
        return {k: _restore(v, arrays) for k, v in value.items()}
    return value


# --- the server's side of a socket -------------------------------------------


def receive_request(sock):
    """``(message, None)``, or ``(None, error reply)`` for bytes that are no request.

    Never raises for what a peer sent: a stranger's bytes must not end the
    server's loop.
    """
    frames = sock.recv_multipart()
    try:
        message = decode(frames)
        if not isinstance(message, dict):
            raise WireFormatError("a request must be an object")
    except WireFormatError as exc:
        return None, {"reply_message": "error: WireFormatError: %s" % (exc,),
                      "reply_data": None}
    return message, None


def send_reply(sock, reply):
    """Send ``reply``; a reply that cannot be encoded goes as an error naming the field.

    The peer is always answered, or its REQ socket would wait for ever.
    """
    try:
        frames = encode(reply)
    except WireFormatError as exc:
        print("[ERROR] reply not sendable: %s" % (exc,))
        frames = encode({"reply_message": "error: WireFormatError: the instruction ran, but "
                                          "its reply could not be sent: %s" % (exc,),
                         "reply_data": None})
    sock.send_multipart(frames)
