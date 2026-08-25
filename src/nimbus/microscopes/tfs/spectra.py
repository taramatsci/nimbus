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
    # Validated on the Talos (survey A2, 2026-08-24): scanning detectors are
    # ['BF-S', 'DF-S', 'HAADF'], cameras are ['BM-Ceta', 'Flucam'] — so the
    # Themis Ceta -> BM-Ceta correction carries over here too.
    HAADF_DETECTOR_NAME: str = "HAADF"
    DIFFRACTION_CAMERA_NAME: str = "BM-Ceta"
    HAADF_SIGNAL_NAME: str = "Analog3"
    # Phase 4 choices, 2026-08-24: the Themis carry-over 14 was OUT OF RANGE
    # on this scope (TIA reports 9 dispersions, indices 0-8). Index 0 is
    # '5 eV/ch, 6.0 us'; STEM spot 5 is the working spot on this gun.
    DEFAULT_DISPERSION_INDEX: int = 0
    DEFAULT_STEM_SPOT_SIZE: int = 5
    DEFAULT_ED_SPOT_SIZE: int = 9
    MODEL_NAME: str = "spectra"

    # Measured on the Talos 2026-08-24 by a 1.03 um stage shift at 8.55 um
    # FOV: content moved (52.9, 7.3) px, i.e. along +rows with the 7 px
    # cross-term fully explained by the -0.145 rad scan rotation. Stage x is
    # already the row axis of the raw AutoScript frame, so no 90-degree
    # rotation is needed. The one thing this measurement cannot fix is a
    # 180-degree flip (0 vs 2) — the first live targeting test settles that.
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

        Stage, focus, blanker, HAADF, point EDS and the screen answer over
        this path; the routes that need a beam position, a running raster or
        a camera still raise, and STEM magnification raises permanently
        because AutoScript has no such property (see the module docstring).
        Host resolution is the usual contract (``NIMBUS_MICROSCOPE_HOST`` or
        explicit, never a default).
        """
        return cls(AutoScriptTransport(resolve_host(host)))
