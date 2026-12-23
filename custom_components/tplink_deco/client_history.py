"""Remember when clients go online or offline and move between Decos.

Client device trackers are often disabled in Home Assistant, so its own history
can't answer this. The events come from normal client polling: a change is seen
at the first poll after it, and a client that is away for less than the
consider home time never counts as offline.
"""

from collections.abc import Callable
from datetime import datetime
from datetime import timedelta
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.core import callback
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN
from .coordinator import TplinkDecoClientUpdateCoordinator
from .coordinator import TplinkDecoUpdateCoordinator

STORAGE_VERSION = 1
SAVE_DELAY_SECONDS = 300
MAX_AGE = timedelta(days=30)
MAX_EVENTS = 5000
# After a restart, how long to wait for a client before it counts as offline.
STARTUP_GRACE = timedelta(minutes=10)

EVENT_ONLINE = "online"
EVENT_OFFLINE = "offline"
EVENT_MOVED = "moved"


def _store(hass: HomeAssistant, entry_id: str) -> Store:
    return Store(
        hass, STORAGE_VERSION, f"{DOMAIN}.{entry_id}.client_history", private=True
    )


class ClientHistory:
    """Client events of one config entry, oldest first."""

    def __init__(
        self,
        store: Store,
        decos: TplinkDecoUpdateCoordinator,
        clients: TplinkDecoClientUpdateCoordinator,
    ) -> None:
        self._store = store
        self._decos = decos
        self._clients = clients
        self._unsub: Callable[[], None] | None = None
        # The name and Deco of each online client. The Deco can be None (unknown).
        self._online: dict[str, dict[str, str | None]] = {}
        self._started: datetime | None = None
        self.since: str | None = None
        self.events: list[dict[str, Any]] = []

    async def async_start(self) -> None:
        """Load the earlier events and follow client polling."""
        if (stored := await self._store.async_load()) is not None:
            self.since = stored["since"]
            self._online = stored["online"]
            self.events = stored["events"]
        self._started = dt_util.utcnow()
        self._unsub = self._clients.async_add_listener(self._async_update)

    async def async_stop(self) -> None:
        """Stop following and save."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        if self.since is not None:
            await self._store.async_save(self._state())

    def _state(self) -> dict[str, Any]:
        return {"since": self.since, "online": self._online, "events": self.events}

    @callback
    def _async_update(self) -> None:
        # Listeners also run after a failed poll, and polls can return restored
        # clients while the router is backing off.
        if (
            not self._clients.last_update_success
            or not self._clients.has_successful_refresh
        ):
            return
        now = dt_util.utcnow()
        first_poll = self.since is None
        if first_poll:
            self.since = now.isoformat()

        events = self._online_events(now) + self._offline_events(now)
        # The first poll only shows who is here, not who just arrived.
        if first_poll:
            events = []
        elif not events:
            return

        self.events.extend(events)
        oldest = (now - MAX_AGE).isoformat()
        self.events = [e for e in self.events if e["time"] >= oldest][-MAX_EVENTS:]
        self._store.async_delay_save(self._state, SAVE_DELAY_SECONDS)

    def _online_events(self, now: datetime) -> list[dict[str, Any]]:
        # The fallback query lists every client under the master Deco.
        knows_deco = self._clients.client_query_mode == "per_node"
        events = []
        for mac, client in self._clients.data.items():
            if not client.online:
                continue
            before = self._online.get(mac)
            old_deco = before["deco"] if before is not None else None
            deco = client.deco_mac if knows_deco else old_deco
            self._online[mac] = {"name": client.name, "deco": deco}
            if before is None:
                events.append(self._event(now, EVENT_ONLINE, mac, client.name, deco))
            elif old_deco is not None and deco != old_deco:
                event = self._event(now, EVENT_MOVED, mac, client.name, deco)
                event["from_deco"] = self._deco_name(old_deco)
                events.append(event)
        return events

    def _offline_events(self, now: datetime) -> list[dict[str, Any]]:
        events = []
        for mac, before in list(self._online.items()):
            client = self._clients.data.get(mac)
            if client is not None and client.online:
                continue
            last_seen = client.last_activity if client is not None else None
            # Not seen since Home Assistant started: its Deco may be answering late.
            if last_seen is None and now - self._started < STARTUP_GRACE:
                continue
            del self._online[mac]
            event = self._event(now, EVENT_OFFLINE, mac, before["name"], before["deco"])
            if last_seen is not None:
                event["last_seen"] = last_seen.isoformat()
            events.append(event)
        return events

    def _deco_name(self, mac: str | None) -> str | None:
        deco = self._decos.data.decos.get(mac)
        return (deco.name if deco is not None else None) or mac

    def _event(
        self, now: datetime, kind: str, mac: str, name: str | None, deco: str | None
    ) -> dict[str, Any]:
        return {
            "time": now.isoformat(),
            "event": kind,
            "name": name,
            "mac": mac,
            "deco": self._deco_name(deco),
        }


async def async_setup_client_history(
    hass: HomeAssistant,
    entry_id: str,
    decos: TplinkDecoUpdateCoordinator,
    clients: TplinkDecoClientUpdateCoordinator,
) -> ClientHistory:
    """Start recording for a config entry."""
    history = ClientHistory(_store(hass, entry_id), decos, clients)
    await history.async_start()
    return history


async def async_remove_client_history(hass: HomeAssistant, entry_id: str) -> None:
    """Delete the saved events of a removed config entry."""
    await _store(hass, entry_id).async_remove()
