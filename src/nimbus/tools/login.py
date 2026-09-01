"""Say who is at the microscope, once per session.

    nimbus login username=tpm walltime=4h   # start a session
    nimbus login                            # who is logged in, and how long left
    nimbus logout                           # end it early

**Why this exists.** The control PC is a shared machine account, so every other
way of stating who is acquiring fails on it. A name in ``.bashrc`` is one name
for everybody. A name in the acquisition script travels with the script, so the
day a colleague copies one their archives claim somebody else acquired them.
Exporting by hand works and is forgotten, and a forgotten export is an archive
that cannot be attributed afterwards.

**Walltime is required**, in the HPC sense the operator asked for: you state
your booking. A session that never ends is one where the *next* person's data
is silently credited to the last person who remembered to log in.

Expiry does not kill anything — see ``metadata/operator.current_operator`` for
why an acquisition is never aborted over a bookkeeping value.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from ..metadata.operator import (
    USER_FIELDS,
    end_session,
    normalise_username,
    parse_walltime,
    read_session,
    read_users,
    start_session,
    users_path,
    write_user,
)


def _describe(username: str, entry: dict) -> None:
    print(f"  {username} — {entry.get('name', '(no name)')}")
    if entry.get("email"):
        print(f"           {entry['email']}")
    if entry.get("orcid"):
        print(f"           ORCID {entry['orcid']}")


def _remaining(session: dict) -> str:
    seconds = int(session["remaining_s"])
    if seconds <= 0:
        return f"EXPIRED {timedelta(seconds=-seconds)} ago"
    return f"{timedelta(seconds=seconds)} remaining"


def _show_current() -> int:
    session = read_session()
    if session is None:
        print(
            "Nobody is logged in, so archives will not record who acquired "
            "them.\n\n    nimbus login username=<you> walltime=4h"
        )
        return 1

    entry = read_users().get(session["username"], {})
    print(f"session: {_remaining(session)}")
    _describe(session["username"], entry)
    if session["expired"]:
        print(
            "\nThis session has ended. Acquisitions still run, but they will "
            "not be attributed.\n"
            f"    nimbus login username={session['username']} walltime=4h"
        )
        return 1
    return 0


def _prompt_new(username: str) -> dict[str, str]:
    """Ask for the fields a new user needs.

    Email is required and ORCID is not: email is the genuinely unique one,
    where two people share a name and initials collide. ORCID is better still
    for anyone outside the institute, but it cannot be made mandatory for
    somebody who does not have one.
    """
    print(f"No user {username!r} in the registry. Creating one.")
    entry: dict[str, str] = {}

    entry["name"] = input("  full name: ").strip()
    if not entry["name"]:
        raise ValueError("a full name is required")

    entry["email"] = input("  email: ").strip()
    if "@" not in entry["email"]:
        raise ValueError(f"{entry['email']!r} does not look like an email address")

    orcid = input("  ORCID (optional, press enter to skip): ").strip()
    if orcid:
        entry["orcid"] = orcid
    return entry


def _parse_pairs(tokens: list[str]) -> dict[str, str]:
    """``username=tpm walltime=4h`` -> a mapping.

    The operator asked for this shape rather than flags, and it reads well at
    a prompt where the two values are always given together.
    """
    pairs: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(
                f"{token!r} is not key=value. Use: "
                "nimbus login username=tpm walltime=4h"
            )
        key, value = token.split("=", 1)
        pairs[key.strip().lower()] = value.strip()

    unknown = set(pairs) - {"username", "walltime"}
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Say who is at the microscope for this session."
    )
    parser.add_argument(
        "settings", nargs="*",
        help="username=<you> walltime=4h; omit both to show the current session",
    )
    args = parser.parse_args(argv)

    if not args.settings:
        return _show_current()

    try:
        pairs = _parse_pairs(args.settings)
        if "username" not in pairs:
            raise ValueError("username is required: nimbus login username=tpm ...")
        if "walltime" not in pairs:
            raise ValueError(
                "walltime is required, so a session ends rather than quietly "
                "crediting the next person's data to you: "
                "nimbus login username=tpm walltime=4h"
            )
        username = normalise_username(pairs["username"])
        walltime = parse_walltime(pairs["walltime"])
    except ValueError as exc:
        print(f"{exc}")
        return 2

    users = read_users()
    entry = users.get(username)

    if entry is None:
        if users_path() is None:
            print(
                "No user registry is configured, so a new user cannot be "
                "created. Set NIMBUS_USERS_FILE, or set NIMBUS_MATERIALS_FILE "
                "so the registry can sit beside it."
            )
            return 2
        try:
            entry = _prompt_new(username)
        except (ValueError, EOFError, KeyboardInterrupt) as exc:
            print(f"\nnot created: {exc or 'cancelled'}")
            return 1
        where = write_user(username, entry)
        print(f"registered in {where}")

    session = start_session(username, walltime)
    print(f"\nlogged in for {timedelta(seconds=session['walltime_s'])}")
    _describe(username, entry)

    from ..runs.storage import DATA_ROOT_ENV_VAR
    import os

    root = os.environ.get(DATA_ROOT_ENV_VAR)
    if root:
        print(f"  data →   {root}/{username}/")
    return 0


def logout(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End the current session.")
    parser.parse_args(argv)

    session = read_session()
    if end_session():
        print(f"logged out {session['username'] if session else ''}".strip())
        return 0
    print("nobody was logged in")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
