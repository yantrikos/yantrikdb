"""Tests for P2P sync transport and replication API."""

import asyncio
import json
import sys
import time
import types

import pytest
from yantrikdb import YantrikDB
from yantrikdb.sync import transport
from yantrikdb.sync.transport import SyncClient, SyncProtocol


class MockEmbedder:
    """Simple deterministic embedder for testing."""
    def encode(self, text):
        # Simple hash-based embedding
        h = hash(text) & 0xFFFFFFFF
        return [(h >> i & 0xFF) / 255.0 for i in range(0, 32, 1)][:8]


@pytest.fixture
def embedder():
    return MockEmbedder()


@pytest.fixture
def db_a(embedder):
    db = YantrikDB(":memory:", 8, embedder)
    return db


@pytest.fixture
def db_b(embedder):
    db = YantrikDB(":memory:", 8, embedder)
    return db


class TestReplicationAPI:
    """Test the Python replication API bindings."""

    def test_extract_ops_empty(self, db_a):
        ops = db_a.extract_ops_since()
        assert isinstance(ops, list)
        assert len(ops) == 0

    def test_extract_ops_after_record(self, db_a):
        db_a.record("test memory", embedding=[1.0] * 8)
        ops = db_a.extract_ops_since()
        assert len(ops) >= 1
        record_op = next(o for o in ops if o["op_type"] == "record")
        assert record_op["payload"]["text"] == "test memory"

    def test_extract_ops_after_relate(self, db_a):
        db_a.relate("Alice", "Bob", "knows")
        ops = db_a.extract_ops_since()
        relate_ops = [o for o in ops if o["op_type"] == "relate"]
        assert len(relate_ops) == 1

    def test_apply_ops_round_trip(self, db_a, db_b):
        """Record in A, extract ops, apply to B, verify convergence."""
        rid = db_a.record("hello from A", embedding=[1.0] * 8)
        db_a.relate("Alice", "Bob", "knows")

        ops = db_a.extract_ops_since()
        assert len(ops) >= 2

        result = db_b.apply_ops(ops)
        assert result["ops_applied"] >= 2
        assert result["ops_skipped"] == 0

        # Verify B has the memory
        mem = db_b.get(rid)
        assert mem is not None
        assert mem["text"] == "hello from A"

        # Verify B has the edge
        edges = db_b.get_edges("Alice")
        assert any(e["dst"] == "Bob" for e in edges)

    def test_apply_ops_idempotent(self, db_a, db_b):
        """Applying the same ops twice should skip duplicates."""
        db_a.record("idempotent test", embedding=[1.0] * 8)
        ops = db_a.extract_ops_since()

        result1 = db_b.apply_ops(ops)
        assert result1["ops_applied"] >= 1

        result2 = db_b.apply_ops(ops)
        assert result2["ops_applied"] == 0
        assert result2["ops_skipped"] >= 1

    def test_extract_with_exclude_actor(self, db_a):
        db_a.record("local memory", embedding=[1.0] * 8)
        actor = db_a.actor_id

        ops_all = db_a.extract_ops_since()
        ops_filtered = db_a.extract_ops_since(exclude_actor=actor)

        assert len(ops_all) >= 1
        assert len(ops_filtered) == 0

    def test_watermark_tracking(self, db_a):
        """Test get/set peer watermark."""
        wm = db_a.get_peer_watermark("peer_1")
        assert wm is None

        db_a.set_peer_watermark("peer_1", b"\x00" * 16, "op-123")
        wm = db_a.get_peer_watermark("peer_1")
        assert wm is not None
        assert wm["op_id"] == "op-123"
        assert bytes(wm["hlc"]) == b"\x00" * 16

    def test_rebuild_vec_index(self, db_a):
        db_a.record("rebuild test", embedding=[1.0] * 8)
        count = db_a.rebuild_vec_index()
        assert count >= 1

    def test_rebuild_graph_index(self, db_a):
        db_a.relate("X", "Y", "linked")
        count = db_a.rebuild_graph_index()
        assert count >= 2  # at least X and Y


class TestSyncProtocol:
    """Test the sync protocol message handling."""

    def test_hello_message(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        proto = SyncProtocol(db_a)
        resp = json.loads(proto.handle_message(json.dumps({
            "id": 1,
            "method": "HELLO",
        })))
        assert resp["result"]["actor_id"] == db_a.actor_id

    def test_pull_ops_empty(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        proto = SyncProtocol(db_a)
        resp = json.loads(proto.handle_message(json.dumps({
            "id": 1,
            "method": "PULL_OPS",
            "params": {"limit": 10},
        })))
        assert resp["result"]["ops"] == []

    def test_pull_ops_with_data(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        db_a.record("sync test", embedding=[1.0] * 8)
        proto = SyncProtocol(db_a)

        resp = json.loads(proto.handle_message(json.dumps({
            "id": 1,
            "method": "PULL_OPS",
            "params": {"limit": 100},
        })))
        ops = resp["result"]["ops"]
        assert len(ops) >= 1
        # HLCs should be hex-encoded strings
        assert isinstance(ops[0]["hlc"], str)

    def test_push_ops(self, db_a, db_b):
        from yantrikdb.sync.transport import SyncProtocol

        # Record in A, extract, serialize
        db_a.record("push test", embedding=[1.0] * 8)
        ops = db_a.extract_ops_since()
        serialized = []
        for op in ops:
            sop = dict(op)
            sop["hlc"] = bytes(sop["hlc"]).hex()
            if sop.get("embedding_hash"):
                sop["embedding_hash"] = bytes(sop["embedding_hash"]).hex()
            serialized.append(sop)

        # Push to B via protocol
        proto_b = SyncProtocol(db_b)
        resp = json.loads(proto_b.handle_message(json.dumps({
            "id": 1,
            "method": "PUSH_OPS",
            "params": {"ops": serialized},
        })))
        assert resp["result"]["ops_applied"] >= 1

    def test_ack_message(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        proto = SyncProtocol(db_a)
        resp = json.loads(proto.handle_message(json.dumps({
            "id": 1,
            "method": "ACK",
            "params": {
                "peer_actor": "remote_1",
                "hlc": "00" * 16,
                "op_id": "test-op-1",
            },
        })))
        assert resp["result"]["ok"] is True

        # Verify watermark was set
        wm = db_a.get_peer_watermark("remote_1")
        assert wm is not None
        assert wm["op_id"] == "test-op-1"

    def test_unknown_method(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        proto = SyncProtocol(db_a)
        resp = json.loads(proto.handle_message(json.dumps({
            "id": 1,
            "method": "INVALID",
        })))
        assert "error" in resp

    def test_invalid_json(self, db_a):
        from yantrikdb.sync.transport import SyncProtocol

        proto = SyncProtocol(db_a)
        resp = json.loads(proto.handle_message("not json"))
        assert "error" in resp


class FakeSocket:
    """A connection that hands each message straight to the peer's protocol."""

    def __init__(self, protocol):
        self.protocol = protocol
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, raw):
        self.sent.append(json.loads(raw))
        self._answer = self.protocol.handle_message(raw)

    async def recv(self):
        return self._answer


class OldPeer(SyncProtocol):
    """Answers as 0.30.0 does."""

    def handle_message(self, raw):
        msg = json.loads(raw)
        method, params = msg["method"], msg.get("params", {})
        assert "after_op_id" not in params
        if method == "GET_CURSOR":
            return json.dumps({"id": msg["id"], "error": "unknown_method: GET_CURSOR"})
        if method == "PUSH_OPS":
            assert not any("embedding" in op for op in params["ops"])
        answer = json.loads(super().handle_message(raw))
        if method == "HELLO":
            del answer["result"]["cursor"]
        return json.dumps(answer)


@pytest.fixture
def sync(monkeypatch):
    """sync(a, b): one SyncClient cycle from store a to store b."""
    def run(a, b, peer=SyncProtocol):
        socket = FakeSocket(peer(b))
        monkeypatch.setitem(
            sys.modules, "websockets", types.SimpleNamespace(connect=lambda url: socket)
        )
        result = asyncio.run(SyncClient(a, "ws://peer").sync_once())
        return result, socket
    return run


def _texts(db):
    return sorted(r["text"] for r in db.list_records(limit=500)["records"])


def _store():
    return YantrikDB(":memory:", 8)


class TestLateArrivals:
    """#465: a change that reaches a hub late must still reach everyone."""

    def test_the_old_calls(self):
        a, b, c, hub = (_store() for _ in range(4))

        def pull(into, source):
            at = into.get_peer_watermark(source.actor_id)
            kw = {"since_hlc": at["hlc"], "since_op_id": at["op_id"]} if at else {}
            ops = source.extract_ops_since(
                exclude_actor=into.actor_id, limit=10_000, **kw
            )
            if ops:
                into.apply_ops(ops)
                into.set_peer_watermark(source.actor_id, ops[-1]["hlc"], ops[-1]["op_id"])

        b.record("written on B first, while B is offline", embedding=[1.0] * 8)
        time.sleep(0.005)  # a later millisecond, so the order is not a tie
        a.record("written on A later", embedding=[1.0] * 8)
        pull(hub, a)
        pull(c, hub)
        pull(hub, b)
        pull(c, hub)
        assert _texts(c) == _texts(hub) and len(_texts(c)) == 2

    def test_the_client(self, sync):
        a, b, c, hub = (_store() for _ in range(4))
        b.record("first", embedding=[1.0] * 8)
        time.sleep(0.005)
        a.record("second", embedding=[1.0] * 8)
        for db in (a, c, b, c, a):
            sync(db, hub)
        for db in (a, b, c, hub):
            assert _texts(db) == ["first", "second"]
        result, socket = sync(c, hub)
        assert result == {"pushed": 0, "pulled": 0}
        assert "PUSH_OPS" not in [m["method"] for m in socket.sent]


class TestSyncClient:
    @pytest.mark.parametrize("peer", [SyncProtocol, OldPeer])
    def test_more_than_one_page_both_ways(self, sync, monkeypatch, peer):
        """The client used to push its first 1,000 ops, every time."""
        monkeypatch.setattr(transport, "PAGE", 10)
        a, b = _store(), _store()
        for i in range(35):
            a.record(f"a{i:02}", embedding=[1.0] * 8)
            b.record(f"b{i:02}", embedding=[1.0] * 8)
        result, _ = sync(a, b, peer)
        assert result["pushed"] >= 35 and result["pulled"] >= 35
        assert _texts(a) == _texts(b) and len(_texts(a)) == 70
        assert sync(a, b, peer)[0] == {"pushed": 0, "pulled": 0}

    @pytest.mark.parametrize("peer", [SyncProtocol, OldPeer])
    def test_a_correction_with_a_vector(self, sync, peer):
        """Its embedding is bytes, which could not be written as JSON."""
        a, b, c = (YantrikDB.with_default(":memory:") for _ in range(3))
        rid = a.record_text("the train leaves at nine")
        a.correct(rid, "moved", new_text="the train leaves at ten")
        ops = a.extract_ops_since()
        assert any(op["embedding"] for op in ops), "precondition"
        sync(a, b, peer)
        assert b.get(rid)["text"] == "the train leaves at ten"
        sync(c, a, peer)
        assert c.get(rid)["text"] == "the train leaves at ten"

    def test_an_upgraded_peer_is_read_again(self, sync):
        """An old peer may have skipped ops before the stored position."""
        a, b = _store(), _store()
        b.record("one", embedding=[1.0] * 8)
        sync(a, b, OldPeer)
        assert a.get_peer_watermark(b.actor_id) is not None
        assert a.get_peer_cursor(b.actor_id) is None
        _, socket = sync(a, b)
        pull = next(m for m in socket.sent if m["method"] == "PULL_OPS")
        assert pull["params"]["after_op_id"] is None
        assert a.get_peer_cursor(b.actor_id) is not None
        assert a.reset_peer_cursors() == 1

    def test_two_copies_of_one_store_are_refused(self, sync):
        a = _store()
        with pytest.raises(RuntimeError, match="actor id"):
            sync(a, a)

    def test_an_error_from_the_peer_is_raised(self, sync):
        class Broken(SyncProtocol):
            def handle_message(self, raw):
                if json.loads(raw)["method"] == "PULL_OPS":
                    return json.dumps({"error": "invalid_json"})
                return super().handle_message(raw)

        with pytest.raises(RuntimeError, match="PULL_OPS"):
            sync(_store(), _store(), Broken)
