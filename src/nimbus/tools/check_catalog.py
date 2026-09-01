"""First contact with a real Kadi instance: test the assumptions, then trust it.

    export NIMBUS_CATALOG_HOST=https://kadi.example.org
    export NIMBUS_CATALOG_PAT=...
    nimbus check-catalog                  # read-only probes
    nimbus check-catalog --write          # the four that need a record

``KadiCatalog`` is developed against a double that models what ``kadi-apy``
exposes. A double encodes assumptions, and **green tests against a wrong double
are worse than no tests** — this package has been bitten by exactly that: two
components agreeing on a contract nothing enforced, and every archive storing
no data.

So four things are assumed and cannot be settled without an instance. Each is a
place a plausible-looking deposit could be quietly wrong:

1. **Is ``record(identifier=..., create=True)`` get-or-create?** Everything
   rests on this. If the second call raises, ``upsert`` breaks; if it creates a
   *second* record, every repackaged run silently duplicates and the catalog
   fills with pairs claiming to describe one acquisition.
2. **Does ``add_metadata(force=True)`` replace or merge?** If it merges, a
   corrected value lands beside the wrong one rather than over it, and the
   record describes a file that no longer exists.
3. **What shape do links read back in?** ``relations`` guesses at
   ``record_to``/``name`` keys. Guessing wrong makes provenance invisible
   without making anything fail.
4. **Do nested extras survive the real service?** The conversion round-trips
   locally; whether the service stores and returns it unchanged is separate.

``--write`` creates one record with a deliberately obvious identifier and
leaves it behind, so you can look at it in the web UI. Nothing else is
touched, and no existing record is read or modified.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys

#: Prefix for the record this creates, so it is recognisable in a listing and
#: obviously disposable. Deliberately not a real sample id — it must never
#: collide with an acquisition, and it must be greppable when cleaning up.
PROBE_PREFIX = "nimbus-selfcheck"


def _report(number: str, question: str, verdict: str) -> None:
    print(f"\n[{number}] {question}\n    {verdict}")


def _detail(line: str) -> None:
    print(f"      {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a Kadi instance behaves the way KadiCatalog assumes."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="run the probes that need to create a record (leaves one behind)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="do not delete the probe record at the end",
    )
    args = parser.parse_args(argv)

    from ..catalog import CatalogConfig, KadiCatalog

    config = CatalogConfig.from_env()
    if config is None:
        print(
            "No catalog configured. Set NIMBUS_CATALOG_HOST to the instance "
            "and NIMBUS_CATALOG_PAT to a personal access token."
        )
        return 2

    print(f"catalog: {config.host}")
    try:
        config.token
    except RuntimeError as exc:
        print(f"  {exc}")
        return 2

    catalog = KadiCatalog(config)
    try:
        manager = catalog.manager
    except ImportError as exc:
        print(f"  {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        print(f"  could not reach the instance: {type(exc).__name__}: {exc}")
        return 1

    _report("0", "can a manager be built and the instance reached?",
            "OK — a token was accepted and a client constructed.")
    _detail("This does not prove the token has permission to write.")

    if not args.write:
        print(
            "\nThe four probes that matter need to create a record. Re-run "
            "with --write when you are ready; it creates one record named "
            f"{PROBE_PREFIX}-<timestamp> and nothing else."
        )
        return 0

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dt%H%M%S")
    identifier = f"{PROBE_PREFIX}-{stamp}"
    other = f"{identifier}-b"
    failures = 0

    # --- 1. get-or-create ------------------------------------------------
    try:
        first = manager.record(identifier=identifier, create=True)
        second = manager.record(identifier=identifier, create=True)
        same = getattr(first, "id", None) == getattr(second, "id", None)
        if same:
            _report("1", "is record(identifier=..., create=True) get-or-create?",
                    "OK — the second call returned the same record.")
        else:
            failures += 1
            _report("1", "is record(identifier=..., create=True) get-or-create?",
                    "FAILED — the second call returned a DIFFERENT record.")
            _detail("upsert is not idempotent on this instance. Every")
            _detail("repackaged run would duplicate. Do not deposit until")
            _detail("this is understood.")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        _report("1", "is record(identifier=..., create=True) get-or-create?",
                f"FAILED — {type(exc).__name__}: {exc}")

    # --- 2. does force=True replace? --------------------------------------
    try:
        from kadi_apy.lib.conversion import json_to_kadi

        record = manager.record(identifier=identifier, create=True)
        record.add_metadata(json_to_kadi({"probe": {"value": "first"}}),
                            force=True)
        record.add_metadata(json_to_kadi({"probe": {"value": "second"}}),
                            force=True)

        extras = [e for e in (record.meta.get("extras") or [])
                  if e.get("key") == "probe"]
        if len(extras) == 1:
            leaf = extras[0].get("value")
            shown = json.dumps(leaf)[:80] if leaf else "(empty)"
            _report("2", "does add_metadata(force=True) replace?",
                    f"OK — one 'probe' entry remains: {shown}")
            if "first" in json.dumps(leaf):
                failures += 1
                _detail("BUT it still holds the FIRST value. force=True is")
                _detail("not overwriting; a corrected record would keep the")
                _detail("stale number.")
        else:
            failures += 1
            _report("2", "does add_metadata(force=True) replace?",
                    f"FAILED — {len(extras)} 'probe' entries. It appends.")
            _detail("A corrected value lands beside the wrong one, and the")
            _detail("record describes a file that no longer exists.")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        _report("2", "does add_metadata(force=True) replace?",
                f"FAILED — {type(exc).__name__}: {exc}")

    # --- 3. how do links read back? ---------------------------------------
    try:
        manager.record(identifier=other, create=True)
        catalog.link(identifier, other, "derived-from")
        edges = catalog.relations(identifier)

        if ("derived-from", other) in edges:
            _report("3", "do links read back the way relations assumes?",
                    f"OK — {edges}")
        else:
            failures += 1
            _report("3", "do links read back the way relations assumes?",
                    f"FAILED — relations() returned {edges}")
            _detail("The edge was written but is not readable in the shape")
            _detail("_raw_links expects. Provenance would be invisible")
            _detail("without anything failing. Send this output back.")
            raw = KadiCatalog._raw_links(
                manager.record(identifier=identifier, create=False)
            )
            _detail(f"raw links: {json.dumps(raw, default=str)[:300]}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        _report("3", "do links read back the way relations assumes?",
                f"FAILED — {type(exc).__name__}: {exc}")

    # --- 4. do nested extras survive the service? -------------------------
    try:
        from ..catalog import CatalogRecord

        nested = {
            "optics.defocus": {"value": 1.5e-07, "unit": "m",
                               "term_iri": "https://example.org/defocus"},
            "optics.absent": {"value": None},
        }
        catalog.upsert(
            CatalogRecord(
                identifier=identifier,
                title="nimbus self-check",
                record_type="experiment",
                extras=nested,
            )
        )
        back = catalog.get(identifier)

        defocus = back.extras.get("optics.defocus", {})
        ok = (
            defocus.get("value") == 1.5e-07
            and defocus.get("unit") == "m"
            and defocus.get("term_iri") == "https://example.org/defocus"
        )
        if ok:
            _report("4", "do nested extras survive the service?",
                    "OK — value, unit and term_iri all returned unchanged.")
        else:
            failures += 1
            _report("4", "do nested extras survive the service?",
                    f"FAILED — got {json.dumps(defocus, default=str)[:120]}")
            _detail("term_iri is what makes a record readable outside this")
            _detail("instance. Losing it makes the deposit local-only.")

        if "optics.absent" in back.extras:
            _detail("An honest null keeps its key (value dropped) — expected.")
        else:
            failures += 1
            _detail("WARNING: a null-valued field lost its KEY entirely.")
            _detail("'recorded and absent' is then indistinguishable from")
            _detail("'never considered'.")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        _report("4", "do nested extras survive the service?",
                f"FAILED — {type(exc).__name__}: {exc}")

    # --- cleanup ----------------------------------------------------------
    print()
    if args.keep:
        print(f"left behind: {identifier} and {other}")
    else:
        for name in (identifier, other):
            try:
                record = manager.record(identifier=name, create=False)
                if record is not None and hasattr(record, "delete"):
                    record.delete()
                    print(f"deleted {name}")
                else:
                    print(f"could not delete {name} — remove it by hand")
            except Exception as exc:  # noqa: BLE001
                print(f"could not delete {name}: {exc} — remove it by hand")

    print("\n" + "=" * 62)
    if failures:
        print(f"{failures} assumption(s) did NOT hold. Send this output back "
              "before depositing anything real — a deposit built on a wrong "
              "assumption looks correct and is not.")
        return 1
    print("Every assumption held. KadiCatalog's double matches this instance.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
