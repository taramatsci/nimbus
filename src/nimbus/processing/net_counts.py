"""Per-element **net counts** from fixed peak windows. This is not quantification.

What this computes, exactly: for one element, a characteristic line energy is
looked up in the table below (Kα where the Kα energy is at or below 20 keV,
Lα above that); the spectrum is integrated over the channels inside
``line ± FWHM(line)``; a straight line is fitted through the mean
counts-per-channel of two flanking bands, ``line ± [1.5, 2.5]·FWHM``; that line
is integrated over the same peak channels; and the difference — gross minus
background — is reported as the net counts for that element. Applied
pixel-by-pixel to a spectrum image it gives a net-counts map; applied to one
spectrum it gives one number.

The detector resolution model is the Fiori–Newbury approximation
``FWHM(E) = sqrt(FWHM_Mn² + 2.5·(E − E_MnKα))`` in eV, anchored at 130 eV at
Mn Kα (5895 eV) — a conventional SDD figure. A ±1·FWHM window spans ±2.35σ and
so contains ~98% of an ideal Gaussian peak; it was chosen over a wider window
because neighbouring lines in an EDS spectrum are frequently closer than
3·FWHM, and over a fixed ±100 eV because a fixed width is too wide at 500 eV
and too narrow at 15 keV.

What this does **not** compute, and must not be read as:

* **Not a concentration.** No Cliff–Lorimer k-factors, no ζ-factors, no
  absorption or fluorescence correction, no thickness. Net counts are not wt%
  and not at%, and the ratio of two elements' net counts is not their ratio of
  concentrations.
* **Not a peak fit.** No Gaussian fitting, no deconvolution, no escape- or
  sum-peak correction. Overlapping lines (Ti Kβ on V Kα, the whole L-series
  region, Ba Lα on Ti Kα) are counted by whichever windows contain them; both
  elements will report counts that are partly the other's.
* **Not element identification.** Nothing here decides an element is present.
  A net count is reported for whatever the caller asks for, and a background
  fluctuation in an element's window is reported as a small positive or
  **negative** net. Negative results are returned as computed rather than
  clipped to zero, because clipping would turn "no peak here" into "a little
  of this element".
* **Not valid without an energy calibration.** Callers must pass an energy axis
  in eV. A spectrum stored with a channel-index axis (JEOL exposes no
  dispersion) has no windows to compute and is refused rather than guessed at.

Line energies are Kα1/Lα1 values from the standard Bearden compilation, rounded
to 0.1 eV, for the elements an SDD can practically detect (Be through Bi). H,
He and Li have no usable characteristic X-ray line and are absent; windows
below ~1 keV (Be, B, C, N, O) sit where absorption and detector response make
even net counts a weak comparison between pixels, and are included on that
understanding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

MN_KA_EV = 5895.0
REFERENCE_FWHM_EV = 130.0
FANO_TERM_EV = 2.5

WINDOW_HALF_FWHM = 1.0
BACKGROUND_INNER_FWHM = 1.5
BACKGROUND_OUTER_FWHM = 2.5

#: The energy above which Kα leaves the practical detector range and Lα is
#: used instead.
K_LINE_LIMIT_EV = 20000.0

_KA_EV: dict[str, float] = {
    "Be": 108.5, "B": 183.3, "C": 277.0, "N": 392.4, "O": 524.9, "F": 676.8,
    "Ne": 848.6, "Na": 1041.0, "Mg": 1253.6, "Al": 1486.7, "Si": 1740.0,
    "P": 2013.7, "S": 2307.8, "Cl": 2622.4, "Ar": 2957.7, "K": 3313.8,
    "Ca": 3691.7, "Sc": 4090.6, "Ti": 4510.8, "V": 4952.2, "Cr": 5414.7,
    "Mn": 5898.8, "Fe": 6403.8, "Co": 6930.3, "Ni": 7478.2, "Cu": 8047.8,
    "Zn": 8638.9, "Ga": 9251.7, "Ge": 9886.4, "As": 10543.7, "Se": 11222.4,
    "Br": 11924.2, "Kr": 12649.0, "Rb": 13395.3, "Sr": 14165.0, "Y": 14958.4,
    "Zr": 15775.1, "Nb": 16615.1, "Mo": 17479.3, "Tc": 18367.0, "Ru": 19279.2,
    "Rh": 20216.1, "Pd": 21177.1, "Ag": 22162.9, "Cd": 23173.6, "In": 24209.7,
    "Sn": 25271.3, "Sb": 26359.1, "Te": 27472.3, "I": 28612.0, "Xe": 29779.0,
    "Cs": 30972.8, "Ba": 32193.6, "La": 33441.8, "Ce": 34719.7,
}

_LA_EV: dict[str, float] = {
    "Zr": 2042.4, "Nb": 2165.9, "Mo": 2293.2, "Tc": 2424.0, "Ru": 2558.6,
    "Rh": 2696.7, "Pd": 2838.6, "Ag": 2984.3, "Cd": 3133.7, "In": 3286.9,
    "Sn": 3443.9, "Sb": 3604.7, "Te": 3769.3, "I": 3937.6, "Xe": 4109.9,
    "Cs": 4286.5, "Ba": 4466.3, "La": 4651.0, "Ce": 4840.2, "Pr": 5033.7,
    "Nd": 5230.4, "Pm": 5432.5, "Sm": 5636.1, "Eu": 5845.7, "Gd": 6057.2,
    "Tb": 6272.8, "Dy": 6495.2, "Ho": 6719.8, "Er": 6948.7, "Tm": 7179.9,
    "Yb": 7415.6, "Lu": 7655.5, "Hf": 7899.0, "Ta": 8146.1, "W": 8397.6,
    "Re": 8652.5, "Os": 8911.7, "Ir": 9175.1, "Pt": 9442.3, "Au": 9713.3,
    "Hg": 9988.8, "Tl": 10268.5, "Pb": 10551.5, "Bi": 10838.8,
}


def _lines() -> dict[str, tuple[str, float]]:
    table: dict[str, tuple[str, float]] = {}
    for element, energy in _KA_EV.items():
        if energy <= K_LINE_LIMIT_EV:
            table[element] = ("Ka", energy)
    for element, energy in _LA_EV.items():
        if element not in table:
            table[element] = ("La", energy)
    return table


#: element symbol -> (line label, line energy in eV).
LINES: dict[str, tuple[str, float]] = _lines()

ELEMENTS: tuple[str, ...] = tuple(sorted(LINES))


class UnknownElement(LookupError):
    pass


class LineOutOfRange(ValueError):
    pass


@dataclass(slots=True)
class NetCounts:
    element: str
    line: str
    line_ev: float
    fwhm_ev: float
    window_ev: tuple[float, float]
    background_ev: tuple[tuple[float, float], tuple[float, float]]
    peak_channels: int
    background_channels: int
    gross: Any
    background: Any
    net: Any

    def describe(self) -> dict[str, Any]:
        return {
            "element": self.element,
            "line": self.line,
            "line_ev": self.line_ev,
            "fwhm_ev": self.fwhm_ev,
            "window_ev": list(self.window_ev),
            "background_ev": [list(band) for band in self.background_ev],
            "peak_channels": self.peak_channels,
            "background_channels": self.background_channels,
        }


def fwhm_ev(energy_ev: float) -> float:
    energy = max(float(energy_ev), 0.0)
    return float(
        np.sqrt(REFERENCE_FWHM_EV**2 + FANO_TERM_EV * (energy - MN_KA_EV))
    )


def symbol_for(element: str) -> str:
    symbol = str(element or "").strip()
    return symbol[:1].upper() + symbol[1:].lower()


def line_for(element: str) -> tuple[str, float]:
    line = LINES.get(symbol_for(element))
    if line is None:
        raise UnknownElement(
            f"no peak window for {element!r} — the table covers Be..Bi "
            "(Ka at or below 20 keV, La above); H, He and Li have no usable "
            "characteristic line"
        )
    return line


def bands(line_ev: float) -> tuple[
    tuple[float, float], tuple[float, float], tuple[float, float]
]:
    width = fwhm_ev(line_ev)
    peak = (line_ev - WINDOW_HALF_FWHM * width, line_ev + WINDOW_HALF_FWHM * width)
    low = (
        line_ev - BACKGROUND_OUTER_FWHM * width,
        line_ev - BACKGROUND_INNER_FWHM * width,
    )
    high = (
        line_ev + BACKGROUND_INNER_FWHM * width,
        line_ev + BACKGROUND_OUTER_FWHM * width,
    )
    return peak, low, high


def _select(energies: Any, band: tuple[float, float]) -> Any:
    return (energies >= band[0]) & (energies <= band[1])


def net_counts(counts: Any, energies_ev: Any, element: str) -> NetCounts:
    line, line_ev = line_for(element)
    values = np.asarray(counts, dtype=float)
    energies = np.asarray(energies_ev, dtype=float)
    if energies.ndim != 1 or values.shape[-1] != energies.shape[0]:
        raise ValueError(
            f"the energy axis has {energies.shape} entries and the spectrum's "
            f"last axis is {values.shape[-1:]}; they describe the same channels "
            "and must match"
        )

    peak, low, high = bands(line_ev)
    peak_sel = _select(energies, peak)
    if not peak_sel.any():
        raise LineOutOfRange(
            f"{element} {line} at {line_ev:.0f} eV is outside the acquired "
            f"range {energies[0]:.0f}-{energies[-1]:.0f} eV"
        )

    gross = values[..., peak_sel].sum(axis=-1)
    peak_energies = energies[peak_sel]

    low_sel = _select(energies, low)
    high_sel = _select(energies, high)
    if not low_sel.any() and not high_sel.any():
        raise LineOutOfRange(
            f"{element} {line} at {line_ev:.0f} eV has no background band "
            f"inside the acquired range {energies[0]:.0f}-{energies[-1]:.0f} eV"
        )

    if low_sel.any() and high_sel.any():
        low_mean = values[..., low_sel].mean(axis=-1)
        high_mean = values[..., high_sel].mean(axis=-1)
        low_at = float(energies[low_sel].mean())
        high_at = float(energies[high_sel].mean())
        slope = (high_mean - low_mean) / (high_at - low_at)
        offset = low_mean - slope * low_at
        background = (
            np.expand_dims(slope, -1) * peak_energies
            + np.expand_dims(offset, -1)
        ).sum(axis=-1)
    else:
        only = low_sel if low_sel.any() else high_sel
        background = values[..., only].mean(axis=-1) * peak_energies.size

    return NetCounts(
        element=symbol_for(element),
        line=line,
        line_ev=line_ev,
        fwhm_ev=fwhm_ev(line_ev),
        window_ev=(float(peak_energies[0]), float(peak_energies[-1])),
        background_ev=(low, high),
        peak_channels=int(peak_sel.sum()),
        background_channels=int(low_sel.sum() + high_sel.sum()),
        gross=gross,
        background=background,
        net=gross - background,
    )
