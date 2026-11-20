"""``eval run`` refuses to wait for an unfinished eval that another glossa version started."""

from types import SimpleNamespace

import pytest

from glossa import cli
from glossa.errors import ConfigError


@pytest.fixture(autouse=True)
def current_version(monkeypatch):
    monkeypatch.setattr(cli, "DBOS", SimpleNamespace(application_version="v2"))


@pytest.mark.parametrize("status", ["PENDING", "ENQUEUED"])
def test_unfinished_eval_of_another_version_is_refused(status):
    with pytest.raises(ConfigError, match="another glossa version.*new --name"):
        cli._ensure_resumable("e1", SimpleNamespace(status=status, app_version="v1"))


@pytest.mark.parametrize(
    ("status", "version"), [("PENDING", "v2"), ("SUCCESS", "v1"), ("ERROR", "v1")]
)
def test_other_cases_are_left_alone(status, version):
    cli._ensure_resumable("e1", SimpleNamespace(status=status, app_version=version))
