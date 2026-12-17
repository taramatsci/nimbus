"""Who ran the acquisition.

The instrument cannot know this and neither can the catalog. Kadi records who
*deposited* a record, which on a shared control-PC account is whoever happened
to be logged in — so attribution has to be captured where the acquisition
happens, and that is here.

NXem defines ``userID`` (``NXuser``) directly under ``NXentry`` with
``minOccurs="0"``. It is optional, so an archive without one is valid: absence
reads as "nobody said", which is true and harmless.

**``getpass.getuser()`` is deliberately not used, and this is the whole point
of the module.** It is already computed in ``microscopes/tfs/transport.py`` for
the run lock and is right there to reuse. But an institute control PC is a
shared login — ``stemf200`` at FKF — so every archive would be stamped with one
name whoever was actually at the microscope. That is a field present, plausible
and wrong, which no downstream reader could detect and which is precisely the
failure this package has spent its life removing. An empty ``NXuser`` group is
honest; a shared account recorded as a person is not.

Session state, like ``NIMBUS_DATA_ROOT``: set once when you sit down, not
passed through every call. That also means the six experiments need no new
parameter.

    export NIMBUS_OPERATOR="Tara Matsci"
    export NIMBUS_OPERATOR_ORCID="0000-0002-1825-0097"   # optional
"""

from __future__ import annotations

import json
import os
import re
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

#: The person's name, as they would write it.
OPERATOR_ENV_VAR = "NIMBUS_OPERATOR"

#: Optional ORCID. Worth setting: a name alone is ambiguous across an
#: institute and cannot be resolved by anyone outside it, whereas ORCID is a
#: NeXus-registered identifier scheme that survives the person changing
#: affiliation.
ORCID_ENV_VAR = "NIMBUS_OPERATOR_ORCID"

#: Short, stable token naming this operator's directory under the data root.
#:
#: **Separate from NIMBUS_OPERATOR, and that is the point.** The display name
#: is free text — "Tara Matsci" today, "T. Matsci" next month — and deriving a
#: directory from it would silently create a second folder the day somebody
#: typed their own name differently. A run landing somewhere new, with nothing
#: to notice, is precisely what per-user folders are supposed to prevent.
#:
#: Unset keeps the flat ``<root>/<sample_id>/<run_id>`` layout, so existing
#: installs are untouched.
OPERATOR_ID_ENV_VAR = "NIMBUS_OPERATOR_ID"

#: The lab's user registry. Defaults to ``users.json`` beside the material
#: list, so a site that has set ``NIMBUS_MATERIALS_FILE`` needs no further
#: configuration — but it is its own variable, so the two are not welded
#: together and a site can put them in different places.
USERS_FILE_ENV_VAR = "NIMBUS_USERS_FILE"

#: Where the current session lives. Per machine, which on a shared account is
#: exactly right: it describes who is at *this* control PC now, not who exists.
#: Follows the ``~/.nimbus/`` convention the companion already uses.
SESSION_PATH = Path.home() / ".nimbus" / "session.json"

#: Fields a registry entry carries. ``email`` is required because it is the
#: genuinely unique one — two people share a name, and initials collide.
USER_FIELDS = ("name", "email", "orcid")

_WALLTIME_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?$", re.I)


def parse_walltime(text: str) -> timedelta:
    """``4h``, ``90m``, ``2h30m`` -> a duration.

    Required rather than defaulted, at the operator's request and for the
    reason HPC schedulers require it: a booking nobody stated is one nobody
    thought about, and the default would quietly become "forever".
    """
    cleaned = (text or "").strip().lower()
    match = _WALLTIME_RE.match(cleaned)
    if not cleaned or not match or not any(match.groups()):
        raise ValueError(
            f"walltime {text!r} is not a duration. Use hours, minutes or "
            "both: walltime=4h, walltime=90m, walltime=2h30m"
        )
    hours, minutes = (int(g) if g else 0 for g in match.groups())
    total = timedelta(hours=hours, minutes=minutes)
    if total <= timedelta(0):
        raise ValueError("walltime must be greater than zero")
    return total


def normalise_username(name: str) -> str:
    """Lower-cased and validated, because it becomes a directory name.

    Case-insensitive so ``TPM`` and ``tpm`` are one person rather than two
    folders. Checked against the identifier rule the sample id and institute
    code use, so a username that could not be a path fails here with a message
    about the username.
    """
    from .conventions import _CATALOG_IDENTIFIER_RE

    token = (name or "").strip().lower()
    if not token:
        raise ValueError("username must not be empty")
    if not _CATALOG_IDENTIFIER_RE.match(token):
        raise ValueError(
            f"username {name!r} is not usable: valid are lower case "
            "alphanumeric characters, hyphens and underscores. It names the "
            "folder every run of yours lands in."
        )
    return token


def users_path() -> Path | None:
    """Where the registry lives, or ``None`` if no site is configured."""
    explicit = (os.environ.get(USERS_FILE_ENV_VAR) or "").strip()
    if explicit:
        return Path(explicit).expanduser()

    from .conventions import MATERIALS_FILE_ENV_VAR

    materials = (os.environ.get(MATERIALS_FILE_ENV_VAR) or "").strip()
    if materials:
        return Path(materials).expanduser().parent / "users.json"
    return None


def read_users() -> dict[str, dict[str, Any]]:
    """The registry, or empty when there is no file yet.

    A missing file is not an error here, unlike the material list: the first
    ``nimbus login`` at a new site legitimately finds nothing and creates it.
    """
    path = users_path()
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_user(username: str, entry: dict[str, str]) -> Path:
    """Add or replace one registry entry, returning where it was written."""
    path = users_path()
    if path is None:
        raise RuntimeError(
            f"No user registry configured. Set {USERS_FILE_ENV_VAR}, or "
            "set the material file so it can sit beside that."
        )
    users = read_users()
    users[username] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(users, indent=2, sort_keys=True), encoding="utf-8")
    return path


# --- the session ---------------------------------------------------------


def start_session(username: str, walltime: timedelta) -> dict[str, Any]:
    """Record who is at this machine, and for how long."""
    session = {
        "username": username,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "walltime_s": int(walltime.total_seconds()),
    }
    SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    SESSION_PATH.write_text(json.dumps(session, indent=2), encoding="utf-8")
    return session


def end_session() -> bool:
    """Forget the current session. ``True`` if there was one."""
    if SESSION_PATH.exists():
        SESSION_PATH.unlink()
        return True
    return False


def read_session() -> dict[str, Any] | None:
    """The raw session, with ``expired`` and ``remaining_s`` filled in.

    ``None`` when nobody has logged in. A corrupt file is treated the same
    way rather than raising: a session is bookkeeping, and a malformed one
    must not stop an acquisition.
    """
    if not SESSION_PATH.exists():
        return None
    try:
        session = json.loads(SESSION_PATH.read_text(encoding="utf-8"))
        started = datetime.fromisoformat(session["started_utc"])
        walltime = int(session["walltime_s"])
    except Exception:  # noqa: BLE001 - unreadable state is no state
        return None

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    session["remaining_s"] = walltime - elapsed
    session["expired"] = session["remaining_s"] <= 0
    return session


def operator_directory() -> str | None:
    """The operator's directory token, or ``None`` for the flat layout.

    Validated against the identifier rule the rest of the package uses, so a
    token that would be refused as a path component fails here with a message
    about the token rather than later with one about a directory.
    """
    from .conventions import _CATALOG_IDENTIFIER_RE

    # The session names the folder when there is one, so `nimbus login
    # username=tpm` puts the data in tpm/ without a second variable to set.
    # An expired session still names it: the run is happening on that booking
    # even if attribution has lapsed, and moving the data somewhere else
    # halfway through a session would be worse than a stale folder name.
    session = read_session()
    if session and session.get("username"):
        return session["username"]

    token = (os.environ.get(OPERATOR_ID_ENV_VAR) or "").strip()
    if not token:
        return None
    if not _CATALOG_IDENTIFIER_RE.match(token):
        raise ValueError(
            f"{OPERATOR_ID_ENV_VAR}={token!r} is not usable as a directory "
            "name: valid are lower case alphanumeric characters, hyphens and "
            "underscores. Keep it short and stable — it names the folder every "
            "run of yours lands in, and changing it starts a second one."
        )
    return token


def session_directory() -> str | None:
    """``session-YYYYMMDDTHHMM`` for the current login, or ``None`` without one.

    Named from the login's start time (UTC, like run identifiers), so it is
    the same for every run of one booking and sorts by time. Everything a
    session produces -- its runs and the guided-session files -- goes beneath
    it (user decision 2026-11-20). Only a ``nimbus login`` session names one:
    an operator set through the environment has no start time, and the
    layout stays as it was. An expired session still names it, for the same
    reason it still names the operator folder.
    """
    session = read_session()
    if not session or not session.get("username"):
        return None
    try:
        started = datetime.fromisoformat(session["started_utc"]).astimezone(timezone.utc)
    except Exception:  # noqa: BLE001 - unreadable state is no state
        return None
    return f"session-{started:%Y%m%dT%H%M}"


#: Whether the "no operator configured" warning has already been issued.
#: **Once per process, not once per run.** A tilt series is fifty
#: acquisitions; fifty identical warnings is noise nobody reads, and the
#: person who needs to see it needs to see it at the first one.
_WARNED = False


def reset_warning_state() -> None:
    """Forget that the warning was issued. For tests exercising both paths."""
    global _WARNED
    _WARNED = False


def current_operator() -> dict[str, str] | None:
    """Who is acquiring: the session if there is a live one, else the
    environment, else nobody.

    **An expired session is treated as logged out, not as a killed job.** That
    is a deliberate departure from the HPC semantics this borrows from:
    ``acquisition_metadata`` is called *per particle* in ``particle_loop`` and
    per frame in a tilt series, so refusing on expiry would abort a six-hour
    acquisition over a bookkeeping value. Losing attribution is bad; losing
    the run is worse.

    What walltime still buys is the thing it exists for — **the next person's
    data is never attributed to the previous one.**
    """
    global _WARNED

    session = read_session()
    if session is not None and session.get("expired"):
        if not _WARNED:
            _WARNED = True
            over = int(-session["remaining_s"] // 60)
            warnings.warn(
                f"the session for {session['username']!r} ended {over} minutes "
                "ago, so this archive will not record who acquired it. Log in "
                "again:\n\n    nimbus login username="
                f"{session['username']} walltime=4h",
                RuntimeWarning,
                stacklevel=3,
            )
        session = None

    if session is not None:
        entry = read_users().get(session["username"])
        if entry:
            operator = {k: entry[k] for k in USER_FIELDS if entry.get(k)}
            if operator.get("name"):
                # The login name, so the archive can say which registry entry
                # this was. Written to ``NXuser/facility_user_id`` and tagged
                # in the catalog; a display name cannot serve, it is free text.
                operator["username"] = session["username"]
                return operator

    return operator_from_env()


def operator_from_env() -> dict[str, str] | None:
    """The operator, or ``None`` if nobody said who they are.

    ``None`` is not an error. It means the ``NXuser`` group is not written,
    which is valid NXem and an honest silence — unlike a name guessed from the
    login, which would be a claim.
    """
    global _WARNED

    name = (os.environ.get(OPERATOR_ENV_VAR) or "").strip()
    if not name:
        if not _WARNED:
            _WARNED = True
            warnings.warn(
                f"{OPERATOR_ENV_VAR} is not set, so this archive will not "
                "record who acquired it. On a shared instrument that makes a "
                "run untraceable to a person afterwards. Set it once per "
                f'session:\n\n    export {OPERATOR_ENV_VAR}="Your Name"\n'
                f'    export {ORCID_ENV_VAR}="0000-0000-0000-0000"   # optional'
                "\n\nWarned once per process, not per acquisition.",
                RuntimeWarning,
                stacklevel=3,
            )
        return None

    operator = {"name": name}

    orcid = (os.environ.get(ORCID_ENV_VAR) or "").strip()
    if orcid:
        operator["orcid"] = orcid

    # The directory token doubles as the username when there is no session.
    # Only when it is a legal identifier: operator_directory() raises on a bad
    # one, and attribution is never the thing that stops a run.
    from .conventions import _CATALOG_IDENTIFIER_RE

    token = (os.environ.get(OPERATOR_ID_ENV_VAR) or "").strip()
    if token and _CATALOG_IDENTIFIER_RE.match(token):
        operator["username"] = token
    return operator
