from __future__ import annotations

from ..transport import Transport, resolve_host
from .base import TFSMicroscopeBase
from .transport import ZMQTransport


class ThemisMicroscope(TFSMicroscopeBase):
    """FEI/TFS Themis-Z microscope.

    All instrument-specific knowledge lives as class constants below.
    Behaviour comes from ``TFSMicroscopeBase``. Runtime probing via the
    ``probe_spec`` server route lands in Phase 1.5; for now these are
    hardcoded for the NCEM Themis-Z.
    """

    # STEM magnifications on the NCEM Themis span a wide range (to 160 kx+); the
    # true available set isn't enumerated here yet (runtime ``probe_spec`` is
    # deferred). Left empty = "not validated": ``set_stem_magnification`` passes
    # any positive value straight to the scope, which snaps to its nearest
    # available mag. The earlier hardcoded ``(2500, 5000, 7100, 10000)`` was a
    # placeholder that wrongly rejected real working mags.
    STEM_MAGNIFICATIONS: tuple[float, ...] = ()
    HAADF_DETECTOR_NAME: str = "HAADF"
    # Bottom-mount Ceta — the only diffraction camera on the NCEM Themis.
    # Discovered live: ``Acq.Cameras.Item(0).Info.Name == "BM-Ceta"``, not "Ceta".
    DIFFRACTION_CAMERA_NAME: str = "BM-Ceta"
    HAADF_SIGNAL_NAME: str = "Analog3"
    DEFAULT_DISPERSION_INDEX: int = 14
    DEFAULT_STEM_SPOT_SIZE: int = 3
    DEFAULT_ED_SPOT_SIZE: int = 9
    # The raw HAADF image from TIA on this Themis displays rotated -90°
    # relative to the operator's intuitive view (the original README noted
    # "apply np.rot90 where needed"). Rotate +90° CCW (k=1) so that
    # plt.imshow shows it the right way up and pixel→beam mapping is
    # correct for particle-loop EDS parking.
    #: NXem fabrication/model. Required by the application definition.
    MODEL_NAME: str = "themis"

    HAADF_ROT90_K: int = 1

    @classmethod
    def connect(
        cls,
        host: str | None = None,
        port: int = 7001,
    ) -> "ThemisMicroscope":
        """Connect to a running ``themis_server.py`` over ZMQ and return a
        ready-to-use ``ThemisMicroscope``.

        ``host`` falls back to ``NIMBUS_MICROSCOPE_HOST`` and raises if neither
        is given. It previously defaulted to a specific machine's address,
        which was wrong at every installation but one.
        """
        microscope = cls(ZMQTransport(host=resolve_host(host), port=port))
        microscope.check_server_build()
        return microscope

    def __init__(self, transport: Transport):
        super().__init__(transport)
