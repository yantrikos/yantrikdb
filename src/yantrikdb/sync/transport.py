"""WebSocket sync transport for YantrikDB P2P replication.

JSON-RPC protocol over WebSocket:
  - HELLO: exchange actor_ids; "cursor": "arrival" says the peer hands out ops
    in the order they reached it, so none is skipped
  - PULL_OPS: request the next page of ops
  - GET_CURSOR: how far the server has read a peer, so the peer sends the rest
  - PUSH_OPS: send ops batch
  - ACK: acknowledge + update the position
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

PAGE = 1000
_BYTES = ("hlc", "embedding_hash", "embedding")


def _to_wire(ops: list[dict], *, legacy: bool = False) -> list[dict]:
    """Ops as JSON values (bytes as hex).

    A peer from before arrival-order cursors cannot decode "embedding", so it
    is left out for one (`legacy`): the peer embeds the text itself.
    """
    wire = []
    for op in ops:
        out = dict(op)
        if legacy:
            out.pop("embedding", None)
        for field in _BYTES:
            if out.get(field) is not None:
                out[field] = bytes(out[field]).hex()
        wire.append(out)
    return wire


def _from_wire(ops: list[dict]) -> list[dict]:
    decoded = []
    for op in ops:
        out = dict(op)
        for field in _BYTES:
            if out.get(field) is not None:
                out[field] = bytes.fromhex(out[field])
        decoded.append(out)
    return decoded


class SyncProtocol:
    """Shared protocol logic for sync client and server."""

    def __init__(self, db: Any):
        self.db = db
        self.actor_id: str = db.actor_id

    def handle_message(self, raw: str) -> str | None:
        """Process an incoming JSON-RPC message, return response or None."""
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return json.dumps({"error": "invalid_json"})

        method = msg.get("method")
        params = msg.get("params", {})
        msg_id = msg.get("id")

        if method == "HELLO":
            return json.dumps({
                "id": msg_id,
                "result": {"actor_id": self.actor_id, "cursor": "arrival"},
            })

        elif method == "PULL_OPS":
            if "after_op_id" in params:
                page = self.db.extract_ops_page(
                    after_op_id=params["after_op_id"],
                    exclude_actor=params.get("exclude_actor"),
                    limit=params.get("limit", PAGE),
                )
                following = page["next"]
                return json.dumps({"id": msg_id, "result": {
                    "ops": _to_wire(page["ops"]),
                    "next": following and {
                        "hlc": bytes(following["hlc"]).hex(),
                        "op_id": following["op_id"],
                    },
                    "has_more": page["has_more"],
                }})

            # A client from before arrival-order cursors.
            since_hlc = params.get("since_hlc")
            ops = self.db.extract_ops_since(
                since_hlc=bytes.fromhex(since_hlc) if since_hlc else None,
                since_op_id=params.get("since_op_id"),
                exclude_actor=params.get("exclude_actor"),
                limit=params.get("limit", 500),
            )
            return json.dumps({
                "id": msg_id, "result": {"ops": _to_wire(ops, legacy=True)},
            })

        elif method == "GET_CURSOR":
            return json.dumps({"id": msg_id, "result": {
                "op_id": self.db.get_peer_cursor(params["peer_actor"]),
            }})

        elif method == "PUSH_OPS":
            result = self.db.apply_ops(_from_wire(params.get("ops", [])))
            return json.dumps({"id": msg_id, "result": result})

        elif method == "ACK":
            peer_actor = params.get("peer_actor")
            hlc_hex = params.get("hlc")
            op_id = params.get("op_id")
            if peer_actor and hlc_hex and op_id:
                store = (
                    self.db.set_peer_cursor
                    if params.get("cursor") == "arrival"
                    else self.db.set_peer_watermark
                )
                store(peer_actor, bytes.fromhex(hlc_hex), op_id)
            return json.dumps({"id": msg_id, "result": {"ok": True}})

        return json.dumps({"id": msg_id, "error": f"unknown_method: {method}"})


class SyncServer:
    """WebSocket server that accepts sync connections from peers.

    Usage:
        server = SyncServer(db, host="0.0.0.0", port=8765)
        await server.start()
        # ... later ...
        await server.stop()
    """

    def __init__(self, db: Any, host: str = "0.0.0.0", port: int = 8765):
        self.db = db
        self.host = host
        self.port = port
        self.protocol = SyncProtocol(db)
        self._server = None

    async def _handler(self, websocket):
        """Handle a single WebSocket connection."""
        async for message in websocket:
            response = self.protocol.handle_message(message)
            if response:
                await websocket.send(response)

    async def start(self):
        """Start the WebSocket server."""
        try:
            import websockets
        except ImportError:
            raise ImportError(
                "websockets is required for sync. "
                "Install with: pip install yantrikdb[sync]"
            )

        self._server = await websockets.serve(
            self._handler, self.host, self.port
        )
        logger.info(f"Sync server listening on ws://{self.host}:{self.port}")

    async def stop(self):
        """Stop the WebSocket server."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


class SyncClient:
    """WebSocket client that connects to a peer and syncs bidirectionally.

    Usage:
        client = SyncClient(db, "ws://peer:8765")
        await client.sync_once()
    """

    def __init__(self, db: Any, peer_url: str):
        self.db = db
        self.peer_url = peer_url
        self.protocol = SyncProtocol(db)
        self._peer_actor: str | None = None
        self._msg_id = 0

    def _next_id(self) -> int:
        self._msg_id += 1
        return self._msg_id

    async def _send_rpc(self, ws, method: str, params: dict | None = None) -> dict:
        """Send a JSON-RPC message and return the response."""
        msg = {"id": self._next_id(), "method": method}
        if params:
            msg["params"] = params
        await ws.send(json.dumps(msg))
        raw = await ws.recv()
        response = json.loads(raw)
        if response.get("error"):
            raise RuntimeError(f"{method} failed on the peer: {response['error']}")
        return response

    async def sync_once(self) -> dict:
        """Perform one full bidirectional sync cycle.

        Returns: {"pushed": int, "pulled": int}
        """
        try:
            import websockets
        except ImportError:
            raise ImportError(
                "websockets is required for sync. "
                "Install with: pip install yantrikdb[sync]"
            )

        async with websockets.connect(self.peer_url) as ws:
            resp = await self._send_rpc(ws, "HELLO")
            peer = resp["result"]["actor_id"]
            self._peer_actor = peer
            if peer == self.db.actor_id:
                raise RuntimeError(
                    f"both stores have the actor id {peer}, as a copied store "
                    "file does; nothing was synced"
                )
            if resp["result"].get("cursor") == "arrival":
                pulled = await self._pull(ws, peer)
                pushed = await self._push(ws, peer)
            else:
                logger.warning(
                    "%s runs an older version: ops that reached it late can be "
                    "skipped, and every sync sends it all ops again",
                    self.peer_url,
                )
                pulled = await self._pull_legacy(ws, peer)
                pushed = await self._push_legacy(ws, peer)

            return {"pushed": pushed, "pulled": pulled}

    async def _pull(self, ws, peer: str) -> int:
        pulled = 0
        while True:
            resp = await self._send_rpc(ws, "PULL_OPS", {
                "after_op_id": self.db.get_peer_cursor(peer),
                "exclude_actor": self.db.actor_id,
                "limit": PAGE,
            })
            page = resp["result"]
            pulled += self.db.apply_ops(_from_wire(page["ops"]))["ops_applied"]
            # After applying: if this is interrupted, the page is read again.
            if page["next"]:
                self.db.set_peer_cursor(
                    peer, bytes.fromhex(page["next"]["hlc"]), page["next"]["op_id"],
                )
            if not page["has_more"]:
                return pulled

    async def _push(self, ws, peer: str) -> int:
        pushed = 0
        resp = await self._send_rpc(ws, "GET_CURSOR", {"peer_actor": self.db.actor_id})
        after = resp["result"]["op_id"]
        while True:
            page = self.db.extract_ops_page(
                after_op_id=after, exclude_actor=peer, limit=PAGE,
            )
            if page["ops"]:
                resp = await self._send_rpc(ws, "PUSH_OPS", {"ops": _to_wire(page["ops"])})
                pushed += resp["result"].get("ops_applied", 0)
            if page["next"]:
                after = page["next"]["op_id"]
                await self._send_rpc(ws, "ACK", {
                    "peer_actor": self.db.actor_id,
                    "hlc": bytes(page["next"]["hlc"]).hex(),
                    "op_id": after,
                    "cursor": "arrival",
                })
            if not page["has_more"]:
                return pushed

    async def _pull_legacy(self, ws, peer: str) -> int:
        pulled = 0
        while True:
            params: dict[str, Any] = {"exclude_actor": self.db.actor_id, "limit": PAGE}
            watermark = self.db.get_peer_watermark(peer)
            if watermark:
                params["since_hlc"] = bytes(watermark["hlc"]).hex()
                params["since_op_id"] = watermark["op_id"]
            resp = await self._send_rpc(ws, "PULL_OPS", params)
            ops = _from_wire(resp["result"]["ops"])
            if ops:
                pulled += self.db.apply_ops(ops)["ops_applied"]
                self.db.set_peer_watermark(peer, ops[-1]["hlc"], ops[-1]["op_id"])
            if len(ops) < PAGE:
                return pulled

    async def _push_legacy(self, ws, peer: str) -> int:
        """The peer cannot say how far it is, so it gets everything and skips
        what it has."""
        pushed, after = 0, None
        while True:
            page = self.db.extract_ops_page(
                after_op_id=after, exclude_actor=peer, limit=PAGE,
            )
            if page["ops"]:
                resp = await self._send_rpc(
                    ws, "PUSH_OPS", {"ops": _to_wire(page["ops"], legacy=True)},
                )
                pushed += resp["result"].get("ops_applied", 0)
            if not page["has_more"]:
                return pushed
            after = page["next"]["op_id"]


class SyncDaemon:
    """Background daemon that periodically syncs with known peers.

    Usage:
        daemon = SyncDaemon(db, peers=["ws://peer1:8765", "ws://peer2:8765"])
        await daemon.start()
        # ... later ...
        daemon.stop()
    """

    def __init__(
        self,
        db: Any,
        peers: list[str],
        interval: float = 30.0,
    ):
        self.db = db
        self.peers = peers
        self.interval = interval
        self._task: asyncio.Task | None = None
        self._running = False

    async def _loop(self):
        """Main sync loop."""
        while self._running:
            for peer_url in self.peers:
                try:
                    client = SyncClient(self.db, peer_url)
                    result = await client.sync_once()
                    logger.info(
                        f"Synced with {peer_url}: "
                        f"pushed={result['pushed']}, pulled={result['pulled']}"
                    )
                except Exception as e:
                    logger.warning(f"Sync with {peer_url} failed: {e}")

            await asyncio.sleep(self.interval)

    async def start(self):
        """Start the daemon."""
        self._running = True
        self._task = asyncio.create_task(self._loop())
        logger.info(
            f"Sync daemon started (interval={self.interval}s, "
            f"peers={len(self.peers)})"
        )

    def stop(self):
        """Stop the daemon."""
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None


def main():
    """CLI entry point for yantrikdb-sync."""
    import click

    @click.command()
    @click.option("--db", required=True, help="Path to YantrikDB database")
    @click.option("--port", default=8765, help="WebSocket server port")
    @click.option("--peer", multiple=True, help="Peer URLs to sync with")
    @click.option("--interval", default=30.0, help="Sync interval in seconds")
    def run(db: str, port: int, peer: tuple, interval: float):
        """Run YantrikDB sync server + daemon."""
        from yantrikdb._yantrikdb_rust import YantrikDB

        engine = YantrikDB(db)

        async def _run():
            server = SyncServer(engine, port=port)
            await server.start()

            if peer:
                daemon = SyncDaemon(engine, list(peer), interval=interval)
                await daemon.start()

            # Run forever
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                pass

        asyncio.run(_run())

    # pylint: disable=no-value-for-parameter
    # `run` is decorated with @click.command/@click.option; Click reads the
    # args from sys.argv at call time. Pylint sees the bare function
    # signature and (incorrectly) thinks we're missing args.
    run()
