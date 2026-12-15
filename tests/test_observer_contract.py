"""The observer's Python contract: dict input, validation, namespaces.

These pin the shapes a host parses, not the Rust struct's serde layout:

- `observe_batch` takes a list of plain dicts with `as_str` wire names;
- every counter comes back as an `int`, never a stringified one;
- an invalid element rejects the whole batch, names its index, and writes
  nothing;
- `observer_summary` reports one namespace, and says which one it normalised to.
"""

import itertools
import math

import pytest

import yantrikdb

DIM = 8


@pytest.fixture()
def db(tmp_path):
    return yantrikdb.YantrikDB(str(tmp_path / "observer.db"), DIM)


_IDS = itertools.count()


def opened(timestamp=1_700_000_000.0, app_id=7, event_id=None):
    return {
        "event_id": event_id if event_id is not None else f"evt-{next(_IDS)}",
        "kind": "app_opened", "timestamp": timestamp, "app_id": app_id,
    }


def test_event_id_is_required_and_validated(db):
    with pytest.raises(ValueError, match=r"events\[0\].*missing 'event_id'"):
        db.observe_batch([{"kind": "app_opened", "timestamp": 1.0, "app_id": 1}])
    with pytest.raises(ValueError, match=r"events\[0\].*event_id.*non-empty"):
        db.observe_batch([opened(event_id="  ")])
    with pytest.raises(ValueError, match=r"events\[0\].*event_id.*string"):
        db.observe_batch([{**opened(), "event_id": 4}])
    with pytest.raises(ValueError, match=r"events\[0\].*event_id.*512"):
        db.observe_batch([opened(event_id="x" * 513)])
    assert db.observer_summary()["total_events"] == 0


def test_replayed_event_is_counted_once(db):
    ev = opened(event_id="replay-1")
    assert db.observe_batch([ev]) == 1
    assert db.observe_batch([ev]) == 0
    summary = db.observer_summary()
    assert summary["total_events"] == 1
    assert summary["buffer_size"] == 1
    assert summary["kind_totals"] == {"app_opened": 1}


def test_same_event_id_with_changed_payload_conflicts(db):
    assert db.observe_batch([opened(event_id="same-1")]) == 1
    changed = opened(app_id=8, event_id="same-1")  # different payload, old id
    with pytest.raises(yantrikdb.IdempotencyConflict) as exc:
        db.observe_batch([changed])
    msg = str(exc.value)
    assert "same-1" in msg and "different payload" in msg and "old id" in msg
    assert db.observer_summary()["total_events"] == 1
    assert db.observer_summary()["buffer_size"] == 1


def test_event_ids_are_scoped_by_namespace(db):
    ev = opened(event_id="shared-id")
    assert db.observe_batch([ev], namespace="alpha") == 1
    assert db.observe_batch([ev], namespace="beta") == 1
    assert db.observer_summary("alpha")["total_events"] == 1
    assert db.observer_summary("beta")["total_events"] == 1


def test_late_observation_with_new_id_is_accepted(db):
    ev = opened(event_id="orig-1")
    assert db.observe_batch([ev]) == 1
    # A late outcome is a new observation with its own id (not an update).
    late = {
        "event_id": "late-1", "kind": "tool_call_completed",
        "timestamp": 1_700_000_001.0, "tool_name": "recall", "success": True,
        "duration_ms": 12,
    }
    assert db.observe_batch([late]) == 1
    assert db.observer_summary()["total_events"] == 2


def test_dict_input_is_accepted_and_counted(db):
    accepted = db.observe_batch([opened(), opened(app_id=8)])
    assert accepted == 2

    summary = db.observer_summary()
    assert summary["total_events"] == 2
    assert summary["buffer_size"] == 2
    # The wire name is the `as_str` one, not `AppOpened`.
    assert summary["kind_totals"] == {"app_opened": 2}
    assert summary["most_active_kind"] == "app_opened"


def test_counters_are_ints_not_strings(db):
    db.observe_batch([opened()])
    totals = db.observer_summary()["kind_totals"]
    for name, count in totals.items():
        assert isinstance(name, str)
        assert isinstance(count, int)
        assert not isinstance(count, bool)


def test_summary_echoes_the_normalised_namespace(db):
    assert db.observer_summary()["namespace"] == "default"
    assert db.observer_summary("")["namespace"] == "default"
    assert db.observer_summary("   ")["namespace"] == "default"
    assert db.observer_summary(" default ")["namespace"] == "default"
    assert db.observer_summary("alpha")["namespace"] == "alpha"


def test_namespaces_do_not_see_each_other(db):
    db.observe_batch([opened(app_id=1)], namespace="alpha")
    db.observe_batch([opened(app_id=2)], namespace="beta")

    assert db.observer_summary("alpha")["total_events"] == 1
    assert db.observer_summary("beta")["total_events"] == 1
    assert db.observer_summary()["total_events"] == 0


def test_unknown_kind_is_rejected_with_its_index(db):
    with pytest.raises(ValueError, match=r"events\[1\].*unknown event kind"):
        db.observe_batch([opened(), {"kind": "app_exploded", "timestamp": 1.0}])
    assert db.observer_summary()["total_events"] == 0


def test_pascal_case_variant_name_is_not_a_wire_name(db):
    # `AppOpened` is the serde variant; a host writes `app_opened`. Accepting
    # both would freeze the layout the review asked to keep out of the contract.
    with pytest.raises(ValueError, match="unknown event kind"):
        db.observe_batch([{"kind": "AppOpened", "timestamp": 1.0, "app_id": 1}])


def test_unknown_field_is_rejected_by_name(db):
    with pytest.raises(ValueError, match=r"events\[0\].*unknown field.*colour"):
        db.observe_batch([{**opened(), "colour": "red"}])


def test_missing_and_non_finite_timestamps_are_rejected(db):
    with pytest.raises(ValueError, match="missing 'timestamp'"):
        db.observe_batch([{"kind": "app_opened", "app_id": 1}])
    for bad in (float("nan"), float("inf"), -math.inf):
        with pytest.raises(ValueError, match="must be finite"):
            db.observe_batch([opened(timestamp=bad)])
    assert db.observer_summary()["total_events"] == 0


def test_a_bad_element_mid_list_writes_nothing(db):
    with pytest.raises(ValueError, match=r"events\[2\].*expected u16"):
        db.observe_batch(
            [opened(), opened(), {**opened(), "app_id": -1}]
        )
    # `app_id` is a u16: -1 does not fit, and the whole batch is rejected.
    assert db.observer_summary()["total_events"] == 0


def test_a_non_dict_element_is_rejected(db):
    with pytest.raises(ValueError, match=r"events\[0\].*expected a dict"):
        db.observe_batch(["app_opened"])


def test_an_empty_batch_is_legal(db):
    assert db.observe_batch([]) == 0


def test_session_duration_becomes_measurable(db):
    # Before `observer_start_session` was exported the field was always 0.0 —
    # it looked measured and could only ever be zero.
    assert db.observer_summary()["session_duration_secs"] == 0.0
    db.observer_start_session()
    assert db.observer_summary("alpha")["session_duration_secs"] == 0.0
    db.observer_start_session("alpha")
    assert db.observer_summary("alpha")["session_duration_secs"] >= 0.0
    assert db.observer_summary("beta")["session_duration_secs"] == 0.0


def test_a_new_namespace_beyond_the_cap_raises_a_typed_error(db):
    # The default ceiling is 32 scopes, and `default` occupies one of them, so
    # 31 other namespaces fit and the 32nd is refused. No config plumbing is
    # needed on the Python side to pin this.
    assert "ObserverNamespaceLimit" in dir(yantrikdb)
    for i in range(31):
        db.observe_batch([opened()], namespace=f"ns{i}")
    before = db.observer_summary("overflow")
    with pytest.raises(yantrikdb.ObserverNamespaceLimit) as caught:
        db.observe_batch([opened()], namespace="overflow")
    # A capacity refusal, not bad input: the batch itself was valid.
    assert not isinstance(caught.value, ValueError)
    assert isinstance(caught.value, RuntimeError)
    assert "max_namespaces" in str(caught.value)

    # Nothing was written for the refused scope.
    after = db.observer_summary("overflow")
    assert before["total_events"] == 0 and after["total_events"] == 0
    assert after["buffer_size"] == 0

    # Existing scopes kept their data, and `default` is still admitted.
    assert db.observer_summary("ns0")["total_events"] == 1
    db.observe_batch([opened()])
    assert db.observer_summary()["total_events"] == 1

