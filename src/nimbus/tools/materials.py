"""Manage the lab's material vocabulary.

    export NIMBUS_MATERIALS_FILE=/scratch/nimbus/materials.txt
    nimbus materials list                 # everything
    nimbus materials list ti              # filtered — the list is large
    nimbus materials add tio2anatase      # one, or several at once

**This is what makes refusing an unregistered material defensible.** A sample
id carrying an unknown material stops the run, which is only reasonable if
registering one is a single command. It used to mean editing a git-tracked
Python file, which on an editable install left a dirty tree that conflicted on
every ``git pull`` — so in practice people would have worked around the check
rather than with it.

The list is deliberately *not* under ``NIMBUS_DATA_ROOT``: that may be
per-user, and materials are an institute-level vocabulary that must not
fragment per person.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..metadata.conventions import (
    MATERIALS_FILE_ENV_VAR,
    materials,
    read_materials_file,
    reload_materials,
)


def _target() -> Path | None:
    path = os.environ.get(MATERIALS_FILE_ENV_VAR)
    return Path(path).expanduser() if path else None


def _cmd_list(pattern: str | None) -> int:
    known = sorted(materials())
    if pattern:
        known = [m for m in known if pattern.lower() in m]

    target = _target()
    where = str(target) if target else "the built-in list (no file configured)"
    print(f"{len(known)} material(s) from {where}")
    for name in known:
        print(f"  {name}")
    if pattern and not known:
        print(f"  (nothing matching {pattern!r})")
    return 0


def _cmd_add(names: list[str]) -> int:
    target = _target()
    if target is None:
        print(
            f"No material file configured, so there is nowhere to add to.\n"
            f"  export {MATERIALS_FILE_ENV_VAR}=/path/to/materials.txt\n\n"
            "Use a path the whole lab shares: the vocabulary is institute-wide "
            "and one list per person defeats the purpose of having one."
        )
        return 2

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "# nimbus material vocabulary, one token per line.\n"
            "# Lower case alphanumeric, no hyphen — a hyphen would be\n"
            "# ambiguous with the separator in "
            "<institute>-<material>-<yyyymmdd>-<nn>.\n",
            encoding="utf-8",
        )
        print(f"created {target}")

    existing = read_materials_file(target)

    # Validated BEFORE anything is written, and all of them, so a batch with
    # one bad entry does not half-apply and leave the caller guessing which
    # went in.
    cleaned: list[str] = []
    for raw in names:
        name = raw.strip().lower()
        if name != raw.strip():
            # NORMALISED, AND SAID SO. Lower-casing is the right behaviour —
            # registering TiO2 alongside tio2 would create exactly the drift
            # the vocabulary exists to prevent, and a sample id is lower case
            # anyway — but doing it silently would leave the caller believing
            # they registered something they did not.
            print(f"normalised {raw.strip()!r} -> {name!r}")
        try:
            _check_token(name)
        except ValueError as exc:
            print(f"refused: {exc}")
            return 1
        cleaned.append(name)

    added = [n for n in cleaned if n not in existing]
    already = [n for n in cleaned if n in existing]

    for name in already:
        print(f"already registered: {name}")

    if added:
        with target.open("a", encoding="utf-8") as handle:
            for name in added:
                handle.write(f"{name}\n")
        print(f"added to {target}: {', '.join(added)}")

    # The file was just appended to in this process, so the cached list is
    # stale — a caller that adds and then validates in one session would
    # otherwise still be refused.
    reload_materials()
    return 0


def _check_token(name: str) -> None:
    """The same rule the archive enforces, applied before it reaches the file.

    Checked here so the file cannot acquire an entry that would later fail
    ``validate_sample_id`` — a material that registers but cannot be used is a
    worse outcome than a refusal at the point of typing.
    """
    from ..metadata.conventions import _CATALOG_IDENTIFIER_RE

    if not name:
        raise ValueError("empty material")
    if not _CATALOG_IDENTIFIER_RE.match(name) or "-" in name:
        raise ValueError(
            f"{name!r} must be lower case alphanumeric with no hyphen. A "
            "hyphen would be ambiguous with the field separator in "
            "<institute>-<material>-<yyyymmdd>-<nn>."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List or extend the lab's material vocabulary."
    )
    sub = parser.add_subparsers(dest="action", required=True)

    listing = sub.add_parser("list", help="show registered materials")
    listing.add_argument(
        "pattern", nargs="?", help="substring filter; the list may be large"
    )

    adding = sub.add_parser("add", help="register one or more materials")
    adding.add_argument("names", nargs="+")

    args = parser.parse_args(argv)
    if args.action == "list":
        return _cmd_list(args.pattern)
    return _cmd_add(args.names)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
