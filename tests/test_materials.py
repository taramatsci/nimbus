"""The material vocabulary: where it lives, and what a refusal says.

The list's purpose is unchanged — stop tio2 / titania / tio2anatase becoming
three names for one thing. What changed is that it lives in a file the lab
owns rather than in a git-tracked module, where adding one left a dirty tree
that conflicted on every pull.
"""

from __future__ import annotations

import pytest

from nimbus.metadata import conventions as conv
from nimbus.metadata.conventions import (
    MATERIALS_FILE_ENV_VAR,
    materials,
    reload_materials,
    validate_sample_id,
)
from nimbus.tools.materials import main


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(MATERIALS_FILE_ENV_VAR, raising=False)
    reload_materials()
    yield
    reload_materials()


def _file(tmp_path, *names):
    path = tmp_path / "materials.txt"
    path.write_text(
        "# a comment\n\n" + "".join(f"{n}\n" for n in names), encoding="utf-8"
    )
    return path


# --- where the list comes from ---------------------------------------------


def test_no_file_configured_uses_the_built_in_seed():
    """A fresh install works, and every existing test is unaffected."""
    assert materials() == conv.MATERIAL_VOCABULARY


def test_a_configured_file_replaces_the_seed(tmp_path, monkeypatch):
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, "perovskite")))
    reload_materials()
    assert materials() == frozenset({"perovskite"})


def test_comments_and_blank_lines_are_ignored(tmp_path, monkeypatch):
    path = tmp_path / "m.txt"
    path.write_text("# header\n\nau  \n\ntio2 # inline\n", encoding="utf-8")
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(path))
    reload_materials()
    assert materials() == frozenset({"au", "tio2"})


def test_a_missing_file_is_an_error_not_an_empty_list(tmp_path, monkeypatch):
    """A typo in the path would otherwise look like a lab with no materials
    and refuse every sample id with a message about the wrong thing."""
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(tmp_path / "nope.txt"))
    reload_materials()
    with pytest.raises(FileNotFoundError, match=MATERIALS_FILE_ENV_VAR):
        materials()


def test_a_bad_entry_names_the_line(tmp_path, monkeypatch):
    path = tmp_path / "m.txt"
    path.write_text("au\nti-o2\n", encoding="utf-8")
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(path))
    reload_materials()
    with pytest.raises(ValueError, match=r":2:"):
        materials()


# --- what a refusal says ---------------------------------------------------


def test_the_refusal_does_not_print_the_whole_vocabulary(tmp_path, monkeypatch):
    """Fine with eight entries, unusable with thousands — and it is the
    message an operator reads mid-session."""
    many = [f"mat{i:04d}" for i in range(3000)]
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, *many)))
    reload_materials()

    with pytest.raises(ValueError) as excinfo:
        validate_sample_id("fkf-unknownstuff-20260828-01")

    message = str(excinfo.value)
    assert len(message) < 400, "the message dumps the vocabulary"
    assert "mat0500" not in message
    assert "3000 materials registered" in message
    assert "nimbus materials add unknownstuff" in message


def test_an_elaboration_is_pointed_at_its_root(tmp_path, monkeypatch):
    """tio2anatase against tio2 is the drift the list exists to prevent, and
    its similarity ratio is 0.53 — under any cutoff loose enough to be useful,
    which is why affix matching is there too."""
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, "tio2", "au")))
    reload_materials()

    with pytest.raises(ValueError, match="Did you mean tio2"):
        validate_sample_id("fkf-tio2anatase-20260828-01")


def test_a_transcription_slip_is_caught_by_fuzzy_matching(tmp_path, monkeypatch):
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, "tio2")))
    reload_materials()
    with pytest.raises(ValueError, match="Did you mean tio2"):
        validate_sample_id("fkf-ti02-20260828-01")  # zero for an o


def test_an_unrelated_name_gets_no_suggestion(tmp_path, monkeypatch):
    """Inventing one would train an operator to ignore the right ones."""
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, "tio2")))
    reload_materials()
    with pytest.raises(ValueError) as excinfo:
        validate_sample_id("fkf-titania-20260828-01")
    assert "Did you mean" not in str(excinfo.value)


# --- the subcommand --------------------------------------------------------


def test_add_creates_the_file_and_is_idempotent(tmp_path, monkeypatch, capsys):
    target = tmp_path / "sub" / "m.txt"
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(target))

    assert main(["add", "perovskite"]) == 0
    assert main(["add", "perovskite"]) == 0
    assert target.read_text().count("perovskite") == 1
    assert "already registered" in capsys.readouterr().out


def test_add_normalises_case_and_says_so(tmp_path, monkeypatch, capsys):
    """Registering TiO2 beside tio2 would create the drift the list exists to
    prevent, so it is lower-cased — but silently changing what somebody typed
    would leave them believing they registered something else."""
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(tmp_path / "m.txt"))
    assert main(["add", "TiO2"]) == 0

    out = capsys.readouterr().out
    assert "normalised 'TiO2' -> 'tio2'" in out
    reload_materials()
    assert "tio2" in materials()


def test_add_refuses_a_hyphen(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(tmp_path / "m.txt"))
    assert main(["add", "ti-o2"]) == 1
    assert "no hyphen" in capsys.readouterr().out


def test_a_batch_with_one_bad_entry_writes_nothing(tmp_path, monkeypatch):
    """Half-applying would leave the caller guessing which went in."""
    target = tmp_path / "m.txt"
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(target))
    assert main(["add", "good", "ti-o2"]) == 1
    assert "good" not in target.read_text()


def test_add_then_validate_works_in_one_process(tmp_path, monkeypatch):
    """The cache is invalidated on add — otherwise a caller who registers a
    material and then uses it would still be refused."""
    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(tmp_path / "m.txt"))
    main(["add", "perovskite"])
    validate_sample_id("fkf-perovskite-20260828-01")


def test_add_without_a_file_configured_says_where_to_put_one(monkeypatch, capsys):
    assert main(["add", "perovskite"]) == 2
    assert MATERIALS_FILE_ENV_VAR in capsys.readouterr().out


def test_list_filters_because_the_list_is_large(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(
        MATERIALS_FILE_ENV_VAR, str(_file(tmp_path, "tio2", "au", "titania"))
    )
    reload_materials()
    main(["list", "ti"])
    out = capsys.readouterr().out
    assert "tio2" in out and "titania" in out and "\n  au" not in out
