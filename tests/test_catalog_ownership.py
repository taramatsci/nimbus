"""A deposit never overwrites a record another account created.

Kadi identifiers are unique across the whole instance, and the instance is
shared by other instruments, other labs and other users. get-or-create returns
whatever record already holds an identifier, so without a check an upsert
would rewrite someone else's record with this run's metadata.
"""

from __future__ import annotations

import pytest

from nimbus.catalog import (
    CatalogConfig,
    CatalogOwnershipError,
    CatalogRecord,
    KadiCatalog,
)

from .fake_kadi import FakeKadiManager

IDENTIFIER = "fkf-tio2-20260808-01-run-1"


def _record(title="nimbus run", extras=None):
    return CatalogRecord(
        identifier=IDENTIFIER,
        title=title,
        record_type="experiment",
        extras=extras if extras is not None else
        {"optics.defocus": {"value": 1.5e-07, "unit": "m"}},
        tags=["nimbus"],
    )


def _catalog(manager):
    return KadiCatalog(CatalogConfig(host="https://kadi.invalid"), manager=manager)


def test_a_record_another_account_created_is_refused_untouched():
    manager = FakeKadiManager()
    foreign = manager.add_foreign(IDENTIFIER, creator_name="Other Lab Talos")
    before = foreign.meta

    with pytest.raises(CatalogOwnershipError, match="Other Lab Talos"):
        _catalog(manager).upsert(_record())

    assert foreign.meta == before, "the refusal changed the other record"


def test_a_record_with_no_creator_is_refused():
    """Fails closed: an unreadable creator is not taken as permission."""
    manager = FakeKadiManager()
    foreign = manager.add_foreign(IDENTIFIER)
    foreign._meta.pop("creator")

    with pytest.raises(CatalogOwnershipError, match="did not say who created"):
        _catalog(manager).upsert(_record())

    assert foreign.meta["title"] == IDENTIFIER


def test_re_depositing_this_accounts_own_record_still_updates_it():
    """The check must not break repackaging, which is why upsert exists."""
    manager = FakeKadiManager()
    catalog = _catalog(manager)

    catalog.upsert(_record(title="first"))
    catalog.upsert(_record(title="second"))

    assert manager.records[IDENTIFIER].meta["title"] == "second"
    assert len(manager.records) == 1


def test_a_fresh_record_does_not_ask_who_the_token_is():
    """Creating a record needs no extra request; only a re-deposit does."""

    class _NoUser(FakeKadiManager):
        @property
        def pat_user(self):
            raise AssertionError("pat_user fetched for a record just created")

        @pat_user.setter
        def pat_user(self, value):
            pass

    _catalog(_NoUser()).upsert(_record())


def test_check_catalog_reports_a_record_without_a_creator(monkeypatch, capsys):
    from nimbus.catalog.config import HOST_ENV_VAR, PAT_ENV_VAR
    from nimbus.tools import check_catalog

    class _NoCreator(FakeKadiManager):
        def record(self, identifier=None, create=False, **kwargs):
            found = super().record(identifier=identifier, create=create, **kwargs)
            if found is not None:
                found._meta.pop("creator", None)
            return found

    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    monkeypatch.setenv(PAT_ENV_VAR, "not-a-real-token")
    manager = _NoCreator()
    monkeypatch.setattr(
        "nimbus.catalog.backends.kadi.KadiCatalog.manager",
        property(lambda self: manager),
    )

    assert check_catalog.main(["--write", "--keep"]) == 1
    assert "the record has no creator id" in capsys.readouterr().out
