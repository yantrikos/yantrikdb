"""#312: substitution_categories() reports the mode the conflict scan applies."""

import pytest

yantrikdb = pytest.importorskip("yantrikdb")


def test_seeded_category_reports_the_registry_mode():
    db = yantrikdb.YantrikDB(":memory:", 8)
    cats = {c["name"]: c for c in db.substitution_categories()}
    llm = cats["llm_providers"]
    assert llm["conflict_mode"] == "exclusive"  # the stored column, unchanged
    assert llm["effective_mode"] == "relational"  # what think() applies
    assert llm["mode_source"] == "registry"


def test_plugged_registry_changes_the_reported_mode():
    db = yantrikdb.YantrikDB(":memory:", 8)
    db.load_relation_registry_json('{"categories":[{"name":"llm_providers","mode":"multi"}]}')
    cats = {c["name"]: c for c in db.substitution_categories()}
    assert cats["llm_providers"]["effective_mode"] == "multi"
    assert cats["llm_providers"]["mode_source"] == "registry"
