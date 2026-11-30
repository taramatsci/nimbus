"""The TFS Spectra, reachable over either of its two control paths.

Unlike the Themis, the Spectra here ships AutoScript — TFS's licensed,
network-capable Python API — alongside the COM stack, so it has two
transports: the classic per-instrument ZMQ server (``spectra_server.py``,
the baseline) and :class:`~nimbus.microscopes.tfs.autoscript.AutoScriptTransport`
(see ADR-0002). Same instrument, same method surface, the transport is the
only difference.
"""

from __future__ import annotations

from ..transport import resolve_host
from .autoscript import AutoScriptTransport
from .base import TFSMicroscopeBase
from .transport import ZMQTransport


class SpectraMicroscope(TFSMicroscopeBase):
    """Constants-only subclass, per the TFS pattern — but UNVALIDATED.

    Not one of the values below has been read off an actual Spectra; each is
    the TFS-base carry-over pending the on-scope visit (``probe_spec`` and
    ``NIMBUS_ONSCOPE`` discovery are the tools). The Themis precedent says
    to expect corrections: its ``DIFFRACTION_CAMERA_NAME`` was wrong until
    live-tested (``Ceta`` → ``BM-Ceta``).
    """

    # Empty means "unvalidated": set_stem_magnification warns and sends, and
    # the scope snaps to whatever its table has.
    STEM_MAGNIFICATIONS: tuple[float, ...] = ()
    HAADF_DETECTOR_NAME: str = "HAADF"
    DIFFRACTION_CAMERA_NAME: str = "Ceta"
    HAADF_SIGNAL_NAME: str = "Analog3"
    DEFAULT_DISPERSION_INDEX: int = 14
    DEFAULT_STEM_SPOT_SIZE: int = 3
    DEFAULT_ED_SPOT_SIZE: int = 9
    MODEL_NAME: str = "spectra"

    # Unknown orientation, not a claim that no rotation is needed — measure
    # on-scope the way the Themis (1) and JEOL values were.
    HAADF_ROT90_K: int = 0

    @classmethod
    def connect(
        cls,
        host: str | None = None,
        port: int = 7001,
    ) -> "SpectraMicroscope":
        return cls(ZMQTransport(host=resolve_host(host), port=port))

    @classmethod
    def connect_autoscript(cls, host: str | None = None) -> "SpectraMicroscope":
        """Reach TFS's own AutoScript service directly — no nimbus server runs.

        Scaffold status: only ``ping`` and ``get_stage_pos`` answer today;
        every other route raises until validated on-scope. Host resolution is
        the usual contract (``NIMBUS_MICROSCOPE_HOST`` or explicit, never a
        default).
        """
        return cls(AutoScriptTransport(resolve_host(host)))
