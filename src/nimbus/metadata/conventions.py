"""Frozen, versioned conventions: reference frames, and sample identity.

Two kinds of thing live here, and they are together deliberately: both are
*conventions* that downstream archives depend on, and both must be versioned as
one unit so a later correction is detectable rather than silent.

Field names mirror the ratified NeXus ``NXem`` application definition
(``pynxtools`` 0.15.0, ``definitions/applications/NXem.nxdl.xml``) rather than
inventing a parallel vocabulary — ``consistent_rotations`` for the rotation
conventions, and the ``NXcoordinate_system`` field shape for reference frames.
That way the Phase 2B writer maps these straight across.

Values are keyed per vendor from the start. Only ``tfs`` is populated; a second
vendor adds a key rather than requiring surgery here.

**What this module can and cannot assert.** The values below are derived from
the code as it stands (``microscopes/geometry.py``, ``microscopes/tfs/base.py``)
and the accompanying test proves the code is *internally* consistent with them.
It does **not** prove they match the physical instrument — only a commanded
shift on real hardware can do that. Entries that could not be determined from
the source are marked ``UNVERIFIED`` and must be resolved on the microscope.
Do not "tidy" an ``UNVERIFIED`` into a concrete value without that measurement.

**What does NOT belong here — three lifetimes, kept apart deliberately.**

1. *Convention semantics* (this module): what the mapping means — axis
   assignment, origin, the rotation-convention vocabulary. Properties of the
   **code**, identical at every installation. Changing one is a
   ``CONVENTIONS_VERSION`` bump. **Installing a new microscope does not edit
   this file.**
2. *Per-instrument-model facts*: ``HAADF_ROT90_K``, magnification lists and
   similar already live as class constants on the concrete client, e.g.
   ``microscopes/tfs/themis.py::ThemisMicroscope``. A new instrument is a new
   subclass. This module **reads** those off the microscope at snapshot time
   rather than restating them, because a restated constant is one that can
   silently disagree.
3. *Per-instrument-instance state*: pixel-size calibration and its date, scan
   rotation, and everything else that changes when someone recalibrates.
   That is acquisition state, captured per acquisition by
   ``metadata/snapshot.py`` — **not** frozen here. Freezing it would mean a
   recalibration either goes unrecorded or forces a version bump of something
   that did not change.

The only site-scoped values here are ``INSTITUTE_CODE`` and
``MATERIAL_VOCABULARY``, marked as such below.
"""

from __future__ import annotations

import difflib
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Final

# =========================================================================
#  SITE CONFIGURATION — set by ENVIRONMENT, not by editing this file
# =========================================================================
#
#  Everything else in this module describes how the *code* behaves and is the
#  same at every site. These two describe the *lab*.
#
#  Deploying nimbus at another institute or microscopy facility — NOTHING here
#  is edited:
#
#    export NIMBUS_INSTITUTE_CODE=lbl
#    export NIMBUS_MATERIALS_FILE=/srv/nimbus/materials.txt
#
#  Both used to be constants in this file. Three sites now run this package
#  from one `main`, and a git-tracked site value means each of them either
#  keeps a permanently dirty tree that conflicts on every pull, or commits its
#  own setting and imposes it on everyone else. The material list moved first;
#  the institute code followed on 2026-09-03, for the identical reason.
#
#  The constants below are DEFAULTS, kept so an existing MPI install needs no
#  change. Read through institute_code() and materials(); never read the
#  constants directly to decide what to write.
#
#  Validated at import (see _check_site_configuration below), so a malformed
#  variable fails immediately rather than at the first acquisition.
#
#  Changing INSTITUTE_CODE does NOT rewrite existing sample ids: identifiers
#  already minted keep the old code, which is correct — they were prepared at
#  the old institute. Do not retrofit them.
#
#  Installing a new *microscope* changes neither of these. That is a new
#  client subclass; see the lifetime note in the module docstring above.

#: Environment variable naming the institute or facility operating this
#: instance.
#:
#: **The site code lives in the environment, not in this module** — the same
#: move, for the same reason, that the material list already made. This file is
#: git-tracked: a second institute setting it here either keeps a permanently
#: dirty working tree that conflicts on every ``git pull``, or commits it and
#: makes every other site claim the wrong institute. Three sites run this
#: package from one ``main``.
INSTITUTE_CODE_ENV_VAR: Final[str] = "NIMBUS_INSTITUTE_CODE"

#: Fallback when the variable is unset. Short, stable, institute-level rather
#: than group or project: those get renamed and reorganised, institutes do not.
#:
#: A seed, not an authority — read through ``institute_code()``.
DEFAULT_INSTITUTE_CODE: Final[str] = "fkf"  # MPI for Solid State Research

#: Kept as the historical name so existing imports do not break. It is the
#: DEFAULT, not necessarily this site — anything deciding what to write must
#: call ``institute_code()``.
INSTITUTE_CODE: Final[str] = DEFAULT_INSTITUTE_CODE


#: Environment variable naming where the instrument physically is.
#:
#: **A different thing from the institute code, and deliberately separate.**
#: The institute code identifies the organisation that PREPARED a specimen and
#: is part of the sample id; this says where the microscope stands. A specimen
#: prepared at one site and measured at another is ordinary, and until
#: 2026-09-03 the archive recorded only the first — so a sample from one
#: institute measured at another was indistinguishable from one that never
#: travelled.
#:
#: Free text. NXem's ``NXem_instrument/location`` is "Location of the lab or
#: place where the instrument is installed", and prefers GEOREF.
INSTRUMENT_LOCATION_ENV_VAR: Final[str] = "NIMBUS_INSTRUMENT_LOCATION"


def instrument_location() -> str | None:
    """Where the instrument is installed, or ``None`` if the site has not said.

    ``None`` rather than a guess: the institute code is an organisation, not a
    place, and writing ``'fkf'`` into a field documented as a geographic
    location would be a plausible-looking wrong answer.
    """
    value = (os.environ.get(INSTRUMENT_LOCATION_ENV_VAR) or "").strip()
    return value or None


def institute_code() -> str:
    """The institute code in force at this installation.

    Not cached: unlike the material list this is a single cheap read, and a
    cache would mean a test or a long-running companion process could not
    change it.
    """
    value = (os.environ.get(INSTITUTE_CODE_ENV_VAR) or "").strip().lower()
    if not value:
        return DEFAULT_INSTITUTE_CODE
    if not _CATALOG_IDENTIFIER_RE.match(value) or "-" in value:
        raise ValueError(
            f"{INSTITUTE_CODE_ENV_VAR} is {value!r}, which is not a valid "
            "institute code: lower case alphanumeric, no hyphen. A hyphen "
            "would be ambiguous with the field separator in "
            "<institute>-<material>-<yyyymmdd>-<nn>."
        )
    return value

#: Environment variable naming the lab's material list.
#:
#: **The list lives in a file the lab owns, not in this module.** It used to
#: live here, and this file is git-tracked: on an editable install adding a
#: material left a dirty working tree that conflicted on every ``git pull``, or
#: got committed and became everyone's, and two control PCs drifted apart
#: silently. For a lab whose material list is effectively unbounded that is not
#: a mechanism at all.
#:
#: Deliberately **not** derived from ``NIMBUS_DATA_ROOT``: that may be
#: per-user, and the material list is an institute-level thing that must not
#: fragment per person.
#:
#: One token per line; ``#`` comments and blank lines ignored. Managed with
#: ``nimbus materials add``, which applies the same validation as this module.
MATERIALS_FILE_ENV_VAR: Final[str] = "NIMBUS_MATERIALS_FILE"

#: Seed list, used when no file is configured.
#:
#: What the vocabulary is *for* has not changed: a free-form token drifts
#: (tio2 / titania / tio2anatase) and makes the archive un-greppable within a
#: year, so an unregistered material is refused at acquisition time while a
#: typo can still be fixed. Only where the list is stored has changed.
MATERIAL_VOCABULARY: Final[frozenset[str]] = frozenset(
    {
        "tio2",
        "au",
        "aupd",
        "si",
        "sio2",
        "steel",
        # Carbon. Covers the lacey and holey carbon support films every
        # calibration and commissioning run on this instrument uses, which had
        # no token and so were being recorded as something else or as "test".
        # A support film is real data even when it is not the specimen of
        # interest — the EDS demonstration dataset is taken on one.
        "c",
        "test",  # for mock runs and test fixtures; never real data
    }
)

#: Cache for the loaded list. ``None`` means "not read yet" rather than
#: "empty", so a genuinely empty file is distinguishable from an unread one.
_MATERIALS_CACHE: frozenset[str] | None = None


def reload_materials() -> None:
    """Forget the cached list, so the next lookup re-reads the file.

    For the CLI, which appends to the file in the same process it then reads
    back, and for tests.
    """
    global _MATERIALS_CACHE
    _MATERIALS_CACHE = None


def materials() -> frozenset[str]:
    """The material vocabulary in force.

    Read through this rather than touching ``MATERIAL_VOCABULARY``, which is
    only the seed. Cached because ``validate_sample_id`` is called on every
    acquisition and a file read per call would be silly, and because a list of
    a few thousand tokens is a set lookup either way.
    """
    global _MATERIALS_CACHE
    if _MATERIALS_CACHE is not None:
        return _MATERIALS_CACHE

    path = os.environ.get(MATERIALS_FILE_ENV_VAR)
    if not path:
        _MATERIALS_CACHE = MATERIAL_VOCABULARY
        return _MATERIALS_CACHE

    _MATERIALS_CACHE = frozenset(read_materials_file(path))
    return _MATERIALS_CACHE


def read_materials_file(path: str | Path) -> list[str]:
    """Tokens from a material list file, in file order.

    A missing file is an error rather than an empty list: the variable was set
    deliberately, so a typo in the path would otherwise look like a lab with no
    materials and refuse every sample id with a confusing message.
    """
    return [token for token, _elements in read_material_entries(path)]


def read_material_entries(
    path: str | Path,
) -> list[tuple[str, tuple[str, ...] | None]]:
    """``(token, elements)`` per line, in file order.

    Three line shapes, and the difference between the last two matters:

    ==================  ====================================================
    ``au: Au``          elements declared
    ``steel:``          declared to have none -- an alloy of varying grade,
                        a test specimen. The colon is the operator saying so.
    ``au``              **undeclared**, from before elements existed
    ==================  ====================================================

    The last two both yield no ``atom_types``, but only the middle one records
    that the omission was a decision. NXem requires ``sample/atom_types``, so an
    undeclared material silently produces archives that fail validation --
    which is what happened to the LBL run of 2026-09-02, three files deep,
    days after the material was added.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(
            f"{MATERIALS_FILE_ENV_VAR} points at {target}, which does not "
            "exist. Create it (one material per line) or unset the variable "
            "to fall back to the built-in list."
        )

    entries: list[tuple[str, tuple[str, ...] | None]] = []
    for number, raw in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.split("#")[0].strip()
        if not line:
            continue

        token, colon, rest = line.partition(":")
        token = token.strip()
        if not _CATALOG_IDENTIFIER_RE.match(token) or "-" in token:
            raise ValueError(
                f"{target}:{number}: material {token!r} must be lower case "
                "alphanumeric with no hyphen. A hyphen would be ambiguous "
                "with the field separator in "
                "<institute>-<material>-<yyyymmdd>-<nn>."
            )

        if not colon:
            entries.append((token, None))       # undeclared, pre-elements
            continue

        elements = tuple(rest.replace(",", " ").split())
        for symbol in elements:
            # Element symbols, not free text. A composition nothing downstream
            # can tell is wrong is worse than an absent one.
            if not _ELEMENT_SYMBOL_RE.match(symbol):
                raise ValueError(
                    f"{target}:{number}: {symbol!r} is not an element symbol. "
                    "Expected one capital and up to two lower case letters, "
                    f"e.g. 'Au Te'. Line reads: {line!r}"
                )
        entries.append((token, elements))
    return entries


# ================== end of site configuration ============================


CONVENTIONS_VERSION: Final[str] = "nimbus.conventions/v1"

#: Marker for a value that cannot be established off-hardware. Resolving these
#: is a Phase 3B deliverable; a value here is a question, not a fact.
UNVERIFIED: Final[str] = "UNVERIFIED"


# --- sample identity -----------------------------------------------------
#
# Format: <institute>-<material>-<yyyymmdd>-<nn>   e.g. fkf-tio2-20260808-01
#
# Sub-samples append a hierarchical suffix: ``-l3`` (lamella), ``-g2`` (grid).
# The date is the sample *preparation* date, not the acquisition date: a sample
# is measured many times but prepared once, and NXem requires
# ``preparation_date`` regardless.
#
# Two hard external constraints, both verified 2026-08-08:
#   * The catalog identifier policy below: ``^[a-z0-9-_]+$``, capped at 50.
#     The record identifier is derived from this string, so it must satisfy
#     that rule directly — no lossy normalisation, no collision risk.
#   * NXem ``identifier_sample`` is NX_CHAR with a free-form ``@type``; we set
#     ``@type="local"``. It is *not* a human-readable alias — that is ``name``.

# (INSTITUTE_CODE and MATERIAL_VOCABULARY are defined in the SITE
# CONFIGURATION block at the top of this module.)

#: Budget, not the cap itself. The policy allows 50; a run suffix is appended
#: to build the record identifier, so the sample part must leave room:
#:
#:     50 (identifier cap) - 18 (run suffix, e.g. "-r20260810t143022") = 32
#:
#: Set to 24 initially, which was wrong: it rejected legitimate nested
#: sub-samples such as ``fkf-tio2-20260808-01-g2-l1`` (a lamella cut from a
#: named grid, 26 chars) and longer material tokens like ``steel``. Caught by
#: the conventions test rather than by an archive a year from now.
SAMPLE_ID_MAX_LEN: Final[int] = 32

#: Characters reserved for the run part of a record identifier. Kept explicit
#: so the two numbers cannot drift apart.
RUN_SUFFIX_BUDGET: Final[int] = 18

#: THE IDENTIFIER POLICY. Deliberately conservative, and deliberately not
#: named after any one catalog.
#:
#: A sample id is the most permanent thing this package mints: it is the join
#: key, it names directories under ``NIMBUS_DATA_ROOT``, and it is written into
#: ``identifier_sample`` in every archive. Ids already minted cannot be
#: retrofitted, so the rule is set at roughly the intersection of what
#: electronic lab notebooks accept rather than at what any single one allows.
#:
#: The values come from Kadi4Mat — ``^[a-z0-9-_]+$``, capped at 50, verified
#: against ``kadi.lib.validation.validate_identifier`` on 2026-08-08 — because
#: it is the catalog in front of us and its rule is tighter than most. **That
#: is the provenance of the numbers, not their owner.** An id valid here is
#: very likely valid in whatever the lab migrates to; the reverse would not
#: hold if this had been loosened to suit one system.
_CATALOG_IDENTIFIER_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9-_]+$")

#: An element symbol: one capital, up to two lower case. Deliberately a shape
#: check and not a periodic table -- the point is to reject free text like
#: "gold" or "AuTe alloy", not to adjudicate whether Uus exists.
_ELEMENT_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z][a-z]{0,2}$")

#: Cap on a full record identifier. Ours, plus RUN_SUFFIX_BUDGET, must fit.
CATALOG_IDENTIFIER_MAX_LEN: Final[int] = 50

#: Structural rule: institute-material-yyyymmdd-nn, plus optional suffixes.
#: What a material token may contain, as ONE definition.
#:
#: **Both the vocabulary and the sample id are built from this string**, so
#: they cannot disagree about the same token. They did: ``_check_token``
#: reconstructed the rule as "the catalog identifier policy, minus hyphens",
#: which let ``nimbus materials add au_te`` write a token to the vocabulary
#: file that ``validate_sample_id`` then refused. A material that registers and
#: cannot be used is the worst of both — the operator is told it worked, and
#: finds out at the instrument.
#:
#: Underscores are in; the hyphen is not, because it is the field separator in
#: ``<institute>-<material>-<yyyymmdd>-<nn>`` and would make the id ambiguous.
MATERIAL_TOKEN: Final[str] = r"[a-z0-9_]+"

MATERIAL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(rf"^{MATERIAL_TOKEN}$")

_SAMPLE_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<institute>[a-z0-9]+)"
    rf"-(?P<material>{MATERIAL_TOKEN})"
    r"-(?P<date>\d{8})"
    r"-(?P<serial>\d{2})"
    r"(?P<suffix>(?:-[a-z]\d+)*)$"
)

#: Value for the NXem ``identifier_sample/@type`` attribute. Becomes ``"IGSN"``
#: if globally resolvable identifiers are ever minted; older records stay
#: interpretable because the attribute names the scheme.
SAMPLE_ID_TYPE: Final[str] = "local"

#: What NXem specifies for a sample with no parent — the literal string.
NO_PARENT: Final[str] = "None"


def _near_materials(typed: str, known: frozenset[str]) -> list[str]:
    """Registered materials a typo or an elaboration might have meant.

    Two mechanisms, because they catch different mistakes and fuzzy matching
    alone catches the less important one:

    * **Affix** — ``tio2anatase`` starts with ``tio2``. This is the drift the
      vocabulary exists to prevent, and its similarity ratio is 0.53, under
      any cutoff loose enough to be useful elsewhere.
    * **Fuzzy** — ``ti02`` with a zero for an o. A transcription slip rather
      than an elaboration.

    Neither fires for ``titania`` against ``tio2``, and that is correct: they
    share almost no characters, and inventing a suggestion there would train
    an operator to ignore the ones that are right.
    """
    ordered = sorted(known)
    affix = [
        name for name in ordered
        if len(name) > 1 and (typed.startswith(name) or name.startswith(typed))
    ]
    fuzzy = difflib.get_close_matches(typed, ordered, n=3, cutoff=0.6)

    seen: list[str] = []
    for name in affix + fuzzy:
        if name not in seen:
            seen.append(name)
    return seen[:3]


def canonical_sample_id(sample_id: str) -> str:
    """Normalise what somebody typed, validate it, and return the canonical id.

    **Lower-casing is a boundary conversion, and belongs at the boundary.**
    People write ``AuTeTorpedos``; the identifier that reaches a directory
    name, a catalog record and an archive must be one string, because
    ``lbl-AuTe-...`` and ``lbl-aute-...`` are two identities for one specimen —
    two run directories and two catalog records, on any filesystem, and one
    directory on a case-insensitive one.

    Exactly what ``nimbus materials add`` already does, and for the reason its
    comment gives: "registering TiO2 alongside tio2 would create exactly the
    drift the vocabulary exists to prevent."

    Call this at an entry point — an experiment, a CLI — and pass the result
    down. Everything deeper keeps using :func:`validate_sample_id`, which
    refuses a non-canonical id, so a capital that slipped past a boundary is
    caught rather than quietly creating a second identity.
    """
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")

    canonical = sample_id.strip().lower()
    validate_sample_id(canonical)
    return canonical


def foreign_institute(sample_id: str) -> str | None:
    """The sample id's institute code when it is not this site's, else ``None``.

    **Not an error.** The institute code records where the specimen was
    PREPARED, not where it is being measured, so a sample prepared at one site
    and studied at another legitimately keeps its origin's code — and refusing
    that would be wrong. But an unguarded prefix also means a typo produces an
    archive attributed to an institute that does not exist, silently, forever.

    So it is surfaced and not enforced: the caller says something once and
    carries on.
    """
    match = _SAMPLE_ID_RE.match(sample_id)
    if match is None:
        return None
    theirs = match.group("institute")
    return None if theirs == institute_code() else theirs


def validate_sample_id(sample_id: str) -> None:
    """Raise ``ValueError`` unless *sample_id* satisfies every constraint.

    Checked in this order so the error names the most specific problem: the
    catalog identifier policy, the length budget, the structural format, then
    the material vocabulary.
    """
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")

    if not _CATALOG_IDENTIFIER_RE.match(sample_id):
        raise ValueError(
            f"sample_id {sample_id!r} is not a valid catalog identifier: valid "
            "are lower case alphanumeric characters, hyphens and underscores"
        )

    if len(sample_id) > SAMPLE_ID_MAX_LEN:
        raise ValueError(
            f"sample_id {sample_id!r} is {len(sample_id)} characters; the budget "
            f"is {SAMPLE_ID_MAX_LEN} so a run suffix still fits the "
            f"{CATALOG_IDENTIFIER_MAX_LEN}-char identifier cap"
        )

    match = _SAMPLE_ID_RE.match(sample_id)
    if match is None:
        raise ValueError(
            f"sample_id {sample_id!r} does not match "
            "<institute>-<material>-<yyyymmdd>-<nn>[-<suffix>], "
            "e.g. 'fkf-tio2-20260808-01' or 'fkf-tio2-20260808-01-l3'"
        )

    material = match.group("material")
    known = materials()
    if material not in known:
        # NEAR MATCHES, NOT THE WHOLE LIST. This used to end with
        # ``known materials: {sorted(...)}``, which is fine with eight entries
        # and unusable with several thousand — and it is the message an
        # operator reads mid-session.
        #
        # The suggestion is also where the anti-drift value actually lives at
        # that scale: being told ``tio2`` exists at the moment you typed
        # ``tio2anatase`` is the whole point of having a controlled list, and a
        # dump of three thousand tokens conveys none of it.
        close = _near_materials(material, known)
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise ValueError(
            f"material {material!r} is not registered.{hint} If it is new, "
            f"add it deliberately rather than passing a free-form token:\n\n"
            f"    nimbus materials add {material} --elements <symbols>\n\n"
            f"({len(known)} materials registered; "
            f"nimbus materials list <pattern> to search.)"
        )

    raw_date = match.group("date")
    try:
        date(int(raw_date[0:4]), int(raw_date[4:6]), int(raw_date[6:8]))
    except ValueError as exc:
        raise ValueError(
            f"sample_id {sample_id!r} has an invalid preparation date {raw_date!r}"
        ) from exc


def make_sample_id(
    material: str,
    preparation_date: date,
    serial: int,
    *,
    institute: str | None = None,
    suffix: str = "",
) -> str:
    """Build and validate a sample id.

    ``suffix`` carries the sub-sample part without its leading hyphen, e.g.
    ``"l3"`` for lamella 3 cut from this sample.
    """
    # Resolved at CALL time. A module-level default is evaluated once at
    # import and frozen into the signature, so no environment variable could
    # ever have reached it.
    institute = institute or institute_code()
    parts = f"{institute}-{material}-{preparation_date:%Y%m%d}-{serial:02d}"
    if suffix:
        parts = f"{parts}-{suffix}"
    validate_sample_id(parts)
    return parts


#: Element symbols for each material token, where the token is an unambiguous
#: chemical formula. NXem **requires** ``sample/atom_types``, and the sample id
#: already carries the material — so leaving the field null while the answer sat
#: in the identifier made every archive fail validation for want of information
#: it already had.
#:
#: Deliberately partial. ``steel`` is an alloy whose composition varies by grade
#: and ``test`` is not a material at all; neither has an honest expansion, so
#: neither gets one. A wrong composition in an archive is worse than an absent
#: one, because nothing downstream can tell it is wrong. Those come from the
#: sample source or from the operator.
MATERIAL_ATOM_TYPES: Final[dict[str, tuple[str, ...]]] = {
    "tio2": ("Ti", "O"),
    "au": ("Au",),
    # Carbon support films. Unambiguous, and the vocabulary already treats them
    # as real data rather than as "test" — so leaving them without a formula
    # made every calibration run fail validation on a field the token answers.
    "c": ("C",),
    "aupd": ("Au", "Pd"),
    "si": ("Si",),
    "sio2": ("Si", "O"),
}


def site_material_elements() -> dict[str, tuple[str, ...]]:
    """Material -> elements, from the configured file. Empty when none is set.

    Read fresh rather than cached with the token list, because it is consulted
    once per archive rather than once per sample-id validation.
    """
    path = os.environ.get(MATERIALS_FILE_ENV_VAR)
    if not path:
        return {}
    return {
        token: elements
        for token, elements in read_material_entries(path)
        if elements
    }


def atom_types_for_sample_id(sample_id: str) -> list[str] | None:
    """Element symbols implied by the material token, or ``None``.

    **The site file wins over the built-in table.** The built-ins are a seed for
    a lab with no file configured; a site that has declared its own materials
    has said something more specific, and a five-entry constant in the source
    tree cannot know about ``autetorpedos``.

    ``None`` where the token has no declared formula — an alloy of varying
    grade, a test specimen. The caller then has to supply it or leave the
    required field empty, which is the honest pair of options.
    """
    match = _SAMPLE_ID_RE.match(sample_id)
    if not match:
        return None
    material = match.group("material")
    symbols = site_material_elements().get(material) or MATERIAL_ATOM_TYPES.get(
        material
    )
    return list(symbols) if symbols else None


def preparation_date_for_sample_id(sample_id: str) -> str | None:
    """ISO-8601 preparation date, read out of the sample id.

    The identifier format *defines* its date field as the sample's preparation
    date — "a sample is measured many times but prepared once" — so this is
    reading a value that is already there, not inferring one. NXem requires
    ``sample/preparation_date``, and it was being written as null while the
    date sat in the identifier three fields away.
    """
    match = _SAMPLE_ID_RE.match(sample_id)
    if not match:
        return None
    raw = match.group("date")
    try:
        # Timezone-aware, which NXem requires of every date field: a bare
        # "2026-08-17" is rejected. The identifier carries a calendar date with
        # no time, so midnight UTC is the only defensible reading of it - and
        # it is stated explicitly rather than left to whoever parses the file.
        return datetime(
            int(raw[:4]), int(raw[4:6]), int(raw[6:8]), tzinfo=timezone.utc
        ).isoformat()
    except ValueError:
        return None


def parent_sample_id(sample_id: str) -> str:
    """Return the parent of a sub-sample, or ``NO_PARENT`` for a top-level one.

    Feeds NXem ``identifier_parent`` directly, including its convention that a
    sample with no parent carries the literal string ``"None"``.
    """
    validate_sample_id(sample_id)
    head, _, tail = sample_id.rpartition("-")
    if re.fullmatch(r"[a-z]\d+", tail):
        return head
    return NO_PARENT


# --- rotation conventions ------------------------------------------------
#
# Mirrors NXem ``consistent_rotations`` (NXparameters). NXem requires all five
# of these fields when the group is present, so all five are named here even
# where the answer is currently UNVERIFIED.

ROTATION_CONVENTIONS: Final[dict[str, str]] = {
    # Whether a positive angle turns counter-clockwise looking down +z.
    # Not determinable from geometry.py, which only maps pixels to beam
    # coordinates and never applies a rotation of its own.
    "rotation_handedness": UNVERIFIED,
    # Active (rotate the object) vs passive (rotate the frame).
    "rotation_convention": UNVERIFIED,
    "euler_angle_convention": UNVERIFIED,
    "axis_angle_convention": UNVERIFIED,
    "sign_convention": UNVERIFIED,
}


# --- reference frames, per vendor ----------------------------------------
#
# Field names follow NXcoordinate_system: type, origin, x/y/z and the matching
# *_direction fields. ``rot90_k`` and the scan-rotation entries have no
# NXcoordinate_system equivalent and are carried alongside; the Phase 2B writer
# puts those in an NXcollection rather than inventing NXem field names for them.

TFS_BEAM_FRAME: Final[dict[str, object]] = {
    "type": "cartesian",
    # geometry.py:44-45 subtracts rows/2 and cols/2, so the origin is the
    # image centre, not a corner.
    "origin": "image_centre",
    # geometry.py:44 — beam_x_m is computed from the ROW index.
    "x": "row",
    "x_direction": UNVERIFIED,
    # geometry.py:45 — beam_y_m is computed from the COLUMN index.
    "y": "col",
    "y_direction": UNVERIFIED,
    "z": "beam",
    "z_direction": UNVERIFIED,
    # NOTE on what is deliberately absent here.
    #
    # rot90_k is NOT recorded in this block. It is a per-instrument-model
    # constant (``ThemisMicroscope.HAADF_ROT90_K``), and restating it here
    # would create a second source of truth that can silently disagree with
    # the client actually rotating the array. ``rot90_k_for(microscope)``
    # below reads it off the instrument instead; the snapshot records the
    # value it read.
    #
    # scan rotation is also NOT here: it is instrument *state* that changes
    # between acquisitions, so it belongs in the per-acquisition snapshot, not
    # in a frozen block. No TFS getter exists yet (Phase 1 item 2 adds one).
    #
    # Three things share the word "rotation" and must not be conflated:
    #   * scan rotation      - instrument state, per acquisition
    #   * rot90_k            - client-side display rotation of the array
    #   * rotation_center    - beam-TILT pivot alignment
    #                          (servers/tfs/themis_server.py), unrelated
    # Recording one under another's name is the most likely way the frame
    # silently becomes wrong.
}

JEOL_BEAM_FRAME: Final[dict[str, object]] = {
    # Structurally identical to TFS, and not by assumption: both vendors reach
    # beam coordinates through the same helper, geometry.pixel_to_beam_position_m,
    # so origin and axis assignment are properties of that function rather than
    # of either instrument. Restating them per vendor keeps the archive
    # self-describing without implying they were measured separately.
    "type": "cartesian",
    "origin": "image_centre",
    "x": "row",
    "x_direction": UNVERIFIED,
    "y": "col",
    "y_direction": UNVERIFIED,
    "z": "beam",
    "z_direction": UNVERIFIED,
    # MEASURED on the JEM-F200, 2026-08-17, and recorded because it is the one
    # spatial relation that has been established on this instrument rather than
    # inherited from the code. Two acquisitions either side of a commanded
    # stage move, correlated: the image content shifted purely along columns
    # with a row component of exactly zero, repeated at two step sizes.
    #
    # This constrains the STAGE-to-image relation. It does NOT settle
    # x_direction/y_direction above, which describe the BEAM-to-image relation
    # used for parking — a different mapping, through the scan generator rather
    # than the specimen holder, and not measurable by moving the stage. Keeping
    # them UNVERIFIED while this is known is the honest position, not an
    # oversight.
    "stage_x_axis_in_image": "col",
    "stage_x_sign_in_image": "+",
    "stage_axis_measured": "2026-08-17, phase/NCC correlation across a "
                           "commanded stage displacement",
}

VENDOR_FRAMES: Final[dict[str, dict[str, object]]] = {
    "tfs": {
        "beam_frame": TFS_BEAM_FRAME,
        "rotation_conventions": ROTATION_CONVENTIONS,
    },
    "jeol": {
        "beam_frame": JEOL_BEAM_FRAME,
        "rotation_conventions": ROTATION_CONVENTIONS,
    },
}

#: Microscope class attribute naming its vendor, and the fallback.
#:
#: Before this existed every experiment took the ``vendor="tfs"`` default, so a
#: JEOL acquisition would have been archived under the TFS convention block —
#: recording sign conventions that were never measured on it, in a field
#: nothing downstream could check. The clients now declare what they are.
VENDOR_ATTRIBUTE: Final[str] = "VENDOR"
DEFAULT_VENDOR: Final[str] = "tfs"


def model_for(microscope: object) -> str:
    """Which instrument model this is, for NXem ``fabrication/model``.

    NXem **requires** the field, and until 2026-08-17 nothing populated it:
    ``build.py`` read ``snapshot["instrument_model"]`` and no snapshot ever set
    it, so every archive this package has produced — both vendors — declared
    its instrument as ``"unknown"``. A required identity field, filled with a
    placeholder, in files whose whole purpose is to stay interpretable.

    JEOL carries the answer already, in the ``ModelSpec`` the client is
    verified against on connect; others declare ``MODEL_NAME``. Anything that
    declares neither stays ``"unknown"`` rather than being guessed, since a
    wrong model in an archive is worse than an absent one.
    """
    spec = getattr(microscope, "MODEL", None)
    name = getattr(spec, "name", None)
    if name:
        return str(name)
    return str(getattr(microscope, "MODEL_NAME", "unknown"))


def vendor_for(microscope: object) -> str:
    """Which convention block describes this microscope.

    Falls back to ``tfs`` for anything that does not declare itself — the mock
    included, since it emulates a TFS-shaped instrument and every existing
    archive was written under that block.
    """
    return str(getattr(microscope, VENDOR_ATTRIBUTE, DEFAULT_VENDOR))

#: Where a pixel-size calibration came from. This is *not* a frozen constant —
#: it is per-instrument state recorded at acquisition time, because a
#: recalibration must be visible in the archive without bumping
#: CONVENTIONS_VERSION. ``pixel_size_m`` converts pixels to metres in
#: geometry.py, in procedures/stage_alignment.py and in every saved archive, so
#: every spatial quantity inherits it; an archive meant for reuse years later
#: cannot leave it unattributed.
PIXEL_CALIBRATION_SOURCES: Final[frozenset[str]] = frozenset(
    {
        "vendor_reported",  # taken from the instrument/TIA as-is
        "measured",  # established against a calibration standard
        "unknown",
    }
)


def pixel_size_source(frame: Any) -> str:
    """A frame's ``pixel_size_source``, one of ``PIXEL_CALIBRATION_SOURCES``."""
    source = getattr(frame, "pixel_size_source", None)
    return source if source in PIXEL_CALIBRATION_SOURCES else "unknown"


def pixel_size_caveat(source: str, optics_state: dict | None) -> str | None:
    """Why a real-space scale is not a specimen distance, or ``None``.

    Said when the scale was not measured and the CM lens is under free lens
    control. A vendor's scale is for the preset condenser, and CM changes both
    the true scale and the scan rotation. On the F200 at 600k: 0.59 to 1.02
    nm/px and −4.42° per 0x1000 from CM 0 to 0x8000, while the instrument
    reported 0.65 nm/px throughout (2026-12-11). The scan-calibration store
    that would supply a measured scale is planned for a later release.
    """
    if source == "measured":
        return None
    lens = ((optics_state or {}).get("lenses") or {}).get("CM") or {}
    if not lens.get("flc"):
        return None
    try:
        at = f" at 0x{int(lens['value']):04X}"
    except (KeyError, TypeError, ValueError):
        at = ""
    return (f"CM is under free lens control{at}, and this scale was not measured at "
            "it. An instrument's scale assumes the preset condenser, and changing CM "
            "changes both the true scale and the scan rotation, so these lengths are "
            "not specimen distances and the image is rotated by an amount not recorded "
            "here. Calibrate the scan at this CM against a known specimen to use them.")


def _check_site_configuration() -> None:
    """Validate the SITE CONFIGURATION block at import.

    Runs at import rather than at first acquisition on purpose: someone
    deploying at a new institute finds out immediately, not after a run has
    produced identifiers the catalog will later refuse.

    Checks the code IN FORCE, not the built-in default — a bad
    ``NIMBUS_INSTITUTE_CODE`` is the failure this is for, and validating only
    the constant would let a typo'd variable through to the first acquisition.
    """
    institute_code()  # raises, naming the variable, if it is malformed

    if not _CATALOG_IDENTIFIER_RE.match(DEFAULT_INSTITUTE_CODE) or (
        "-" in DEFAULT_INSTITUTE_CODE
    ):
        raise ValueError(
            f"DEFAULT_INSTITUTE_CODE {DEFAULT_INSTITUTE_CODE!r} is not a valid "
            "catalog identifier: lower case alphanumeric, no hyphen (a hyphen "
            "would be ambiguous with the field separator in "
            "<institute>-<material>-<yyyymmdd>-<nn>)."
        )
    # The SEED is checked here, at import. The file is checked when it is
    # read, by ``read_materials_file`` — it can change between runs, so
    # validating it once at import would prove nothing about the next call.
    if not MATERIAL_VOCABULARY:
        raise ValueError(
            "MATERIAL_VOCABULARY is empty; no sample id can be minted. See the "
            f"SITE CONFIGURATION block in {__name__}."
        )
    for material in MATERIAL_VOCABULARY:
        if not _CATALOG_IDENTIFIER_RE.match(material) or "-" in material:
            raise ValueError(
                f"material {material!r} in MATERIAL_VOCABULARY must be lower "
                "case alphanumeric with no hyphen."
            )


_check_site_configuration()


def rot90_k_for(microscope: object) -> int:
    """Display rotation the *microscope* is configured to apply.

    **Prefer ``frame.rot90_k``.** The rotation is baked into the pixel array at
    acquire time, so the frame is the thing that knows; asking the instrument
    afterwards gives the wrong answer for any frame that was saved, passed
    between clients, or acquired before a reconfiguration.

    This remains only for the case where no frame exists yet — e.g. reporting
    the configured value in a pre-acquisition snapshot. If you have a
    ``HAADFFrame``, use its field.
    """
    return int(getattr(microscope, "HAADF_ROT90_K", 0))


def conventions_for(vendor: str) -> dict[str, object]:
    """Return the frozen convention block for *vendor*.

    Raises ``KeyError`` with the known vendors rather than returning a silent
    default: an acquisition recorded under the wrong frame is worse than one
    that refuses to start.
    """
    try:
        block = VENDOR_FRAMES[vendor]
    except KeyError:
        raise KeyError(
            f"no conventions recorded for vendor {vendor!r}; "
            f"known vendors: {sorted(VENDOR_FRAMES)}"
        ) from None
    return {"conventions_version": CONVENTIONS_VERSION, "vendor": vendor, **block}


def unverified_fields(vendor: str) -> list[str]:
    """List the dotted paths still marked ``UNVERIFIED`` for *vendor*.

    Used by the acquisition snapshot to record honestly what is not yet known,
    and by Phase 3B as its worklist.
    """
    out: list[str] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}" if path else str(key))
        elif node == UNVERIFIED:
            out.append(path)

    walk(VENDOR_FRAMES[vendor], "")
    return sorted(out)
