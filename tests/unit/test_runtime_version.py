from kiwi.workflows.runtime import application_version, hash_sources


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
