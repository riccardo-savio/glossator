import importlib.metadata

from glossator.workflows.runtime import application_version, hash_sources, version_inputs


def test_hash_is_deterministic_and_order_independent():
    a = hash_sources({"m1": "x = 1", "m2": "y = 2"})
    assert a == hash_sources({"m2": "y = 2", "m1": "x = 1"})
    assert len(a) == 32


def test_hash_changes_when_a_source_changes():
    base = {"m1": "x = 1", "m2": "y = 2"}
    assert hash_sources(base) != hash_sources({**base, "m2": "y = 3"})
    assert hash_sources(base) != hash_sources({"m1": "x = 1", "m3": "y = 2"})


def test_application_version_is_stable():
    assert application_version() == application_version()


def test_version_covers_dbos_release_and_replay_modules():
    inputs = version_inputs()
    assert inputs["dbos"] == importlib.metadata.version("dbos")
    assert inputs["app"] == "glossator"
    assert {
        "glossator.workflows.agentic",
        "glossator.inference.base",
        "glossator.domain",
        "glossator.eval.workflow",
    } <= inputs.keys()


def test_version_covers_modules_run_in_workflow_bodies():
    from glossator.workflows.runtime import VERSIONED_MODULES

    assert {"glossator.strategies.base", "glossator.contextual"} <= set(VERSIONED_MODULES)
