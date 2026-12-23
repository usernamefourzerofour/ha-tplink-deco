"""Tests for the record of clients going online, offline and moving."""

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

from custom_components.tplink_deco import client_history
from custom_components.tplink_deco.client_history import ClientHistory
from custom_components.tplink_deco.coordinator import TpLinkDeco
from custom_components.tplink_deco.coordinator import TpLinkDecoClient
from custom_components.tplink_deco.coordinator import TpLinkDecoData

START = datetime(2026, 10, 15, 12, tzinfo=UTC)
PHONE = "AA-BB-CC-00-00-01"


class Mesh:
    """A client coordinator and history that share a clock and storage."""

    def __init__(self):
        self.now = START
        self.stored = None
        self.store = SimpleNamespace(
            async_load=AsyncMock(side_effect=lambda: self.stored),
            async_save=AsyncMock(side_effect=self._save),
            async_delay_save=MagicMock(),
        )
        decos = {}
        for mac in ("hall", "attic"):
            decos[mac] = TpLinkDeco(mac)
            decos[mac].name = mac.title()
        self.decos = SimpleNamespace(data=TpLinkDecoData(decos["hall"], decos))

    def _save(self, data):
        self.stored = data

    async def start(self):
        """Start like Home Assistant does, without knowing any client."""
        self.clients = SimpleNamespace(
            data={},
            last_update_success=True,
            has_successful_refresh=True,
            client_query_mode="per_node",
            async_add_listener=MagicMock(),
        )
        self.history = ClientHistory(self.store, self.decos, self.clients)
        with patch.object(client_history.dt_util, "utcnow", return_value=self.now):
            await self.history.async_start()

    def poll(self, online=True, deco="hall", minutes=1):
        """Poll the phone after some minutes. deco None leaves it out."""
        self.now += timedelta(minutes=minutes)
        if deco is not None:
            client = self.clients.data.setdefault(PHONE, TpLinkDecoClient(PHONE))
            client.name = "Phone"
            client.online = online
            client.deco_mac = deco
            if online:
                client.last_activity = self.now
        with patch.object(client_history.dt_util, "utcnow", return_value=self.now):
            self.clients.async_add_listener.call_args.args[0]()

    @property
    def kinds(self):
        return [event["event"] for event in self.history.events]


@pytest.fixture(name="mesh")
def _mesh():
    return Mesh()


@pytest.mark.asyncio
async def test_records_changes_after_first_poll(mesh):
    await mesh.start()
    mesh.poll()
    assert mesh.kinds == []
    mesh.poll()
    mesh.poll(deco="attic")
    mesh.poll(online=False, deco="attic")
    mesh.poll(online=False, deco="attic")
    mesh.poll()

    assert mesh.kinds == ["moved", "offline", "online"]
    moved, offline, online = mesh.history.events
    assert (moved["from_deco"], moved["deco"]) == ("Hall", "Attic")
    assert offline["deco"] == "Attic"
    assert offline["last_seen"] == (START + timedelta(minutes=3)).isoformat()
    assert (online["name"], online["deco"]) == ("Phone", "Hall")


@pytest.mark.asyncio
@pytest.mark.parametrize("attribute", ["last_update_success", "has_successful_refresh"])
async def test_ignores_polls_without_an_answer(mesh, attribute):
    await mesh.start()
    mesh.poll()
    setattr(mesh.clients, attribute, False)
    mesh.poll(online=False)
    assert mesh.kinds == []


@pytest.mark.asyncio
async def test_fallback_query_is_not_a_move(mesh):
    await mesh.start()
    mesh.poll(deco="attic")
    mesh.clients.client_query_mode = "global_fallback"
    mesh.poll(deco="hall")
    mesh.clients.client_query_mode = "per_node"
    mesh.poll(deco="attic")
    assert mesh.kinds == []


@pytest.mark.asyncio
async def test_restart_is_not_a_disconnect(mesh):
    await mesh.start()
    mesh.poll()
    await mesh.history.async_stop()

    await mesh.start()
    mesh.poll(deco=None)
    assert mesh.kinds == []
    mesh.poll()
    assert mesh.kinds == []


@pytest.mark.asyncio
async def test_client_gone_since_restart_is_reported_after_grace(mesh):
    await mesh.start()
    mesh.poll()
    await mesh.history.async_stop()

    await mesh.start()
    mesh.poll(deco=None)
    mesh.poll(deco=None, minutes=10)
    [event] = mesh.history.events
    assert (event["event"], event["name"]) == ("offline", "Phone")
    assert "last_seen" not in event


@pytest.mark.asyncio
async def test_old_events_are_dropped(mesh):
    await mesh.start()
    mesh.poll()
    mesh.poll(online=False)
    mesh.poll(minutes=31 * 24 * 60)
    assert mesh.kinds == ["online"]
