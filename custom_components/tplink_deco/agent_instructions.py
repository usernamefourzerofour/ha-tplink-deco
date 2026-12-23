"""The user's standing instructions for AI agents using the Deco tools.

Written by the user in the integration options and handed to agents by the
deco_get_instructions tool. Agents may change them only when the user has turned
that on (``allow_agent_edit``, off by default): log lines and client names come
from other devices, and an agent that rewrites its own instructions could be
steered by them. Every change keeps the previous version, and the options dialog can restore
the one before.
"""

import asyncio
from copy import deepcopy
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN

INSTRUCTIONS_KEY = f"{DOMAIN}.agent_instructions"
MAX_INSTRUCTIONS_LENGTH = 4000
MAX_HISTORY = 10
BY_USER = "user"
BY_AGENT = "agent"
_DATA = f"{DOMAIN}_agent_instructions"


class AgentInstructions:
    """One block of free text, who changed it last, earlier versions and a switch."""

    def __init__(self, hass: HomeAssistant, store: Any = None) -> None:
        self._hass = hass
        # A store with async_load/async_save; tests pass an in-memory one.
        self._store: Any = store or Store(
            hass, 1, INSTRUCTIONS_KEY, private=True, atomic_writes=True
        )
        self.text = ""
        self.updated: str | None = None
        self.updated_by: str | None = None
        self.agent_source: str | None = None
        self.allow_agent_edit = False
        # Earlier versions, newest last: {"text", "updated", "updated_by"}.
        self.history: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    async def async_load(self) -> None:
        data = await self._store.async_load()
        if data is None:
            return
        text = data.get("text")
        if not isinstance(text, str):
            raise ValueError("Invalid agent instructions")
        self.text = text
        self.agent_source = data.get("agent_source")
        self.updated = data.get("updated")
        self.updated_by = data.get("updated_by", BY_USER if text else None)
        self.allow_agent_edit = bool(data.get("allow_agent_edit", False))
        history = data.get("history", [])
        self.history = (
            [h for h in history if isinstance(h, dict)]
            if isinstance(history, list)
            else []
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "updated": self.updated,
            "updated_by": self.updated_by,
            "agent_source": self.agent_source,
            "allow_agent_edit": self.allow_agent_edit,
            "has_previous": bool(self.history),
        }

    async def _save(self, state: dict[str, Any]) -> None:
        await self._store.async_save(state)
        if await self._store.async_load() != state:
            raise OSError("Agent instructions could not be persisted")

    def _state(self) -> dict[str, Any]:
        return deepcopy(
            {
                "text": self.text,
                "updated": self.updated,
                "updated_by": self.updated_by,
                "agent_source": self.agent_source,
                "allow_agent_edit": self.allow_agent_edit,
                "history": self.history,
            }
        )

    async def _commit(self, state: dict[str, Any]) -> None:
        await self._save(state)
        self.text = state["text"]
        self.updated = state["updated"]
        self.updated_by = state["updated_by"]
        self.agent_source = state["agent_source"]
        self.allow_agent_edit = state["allow_agent_edit"]
        self.history = state["history"]

    async def async_set(
        self, text: str, by: str = BY_USER, agent_source: str | None = None
    ) -> None:
        """Replace the text, keeping the old one in the history."""
        text = text.strip()
        if len(text) > MAX_INSTRUCTIONS_LENGTH:
            raise ValueError(
                f"Instructions can be at most {MAX_INSTRUCTIONS_LENGTH} characters"
            )
        async with self._lock:
            if by == BY_AGENT and not self.allow_agent_edit:
                raise PermissionError(
                    "The user has not allowed agents to change instructions"
                )
            state = self._state()
            if text == state["text"]:
                return
            if state["updated"] is not None:
                state["history"] = [
                    *state["history"],
                    {
                        "text": state["text"],
                        "updated": state["updated"],
                        "updated_by": state["updated_by"],
                    },
                ][-MAX_HISTORY:]
            state.update(
                text=text,
                updated=dt_util.utcnow().isoformat(),
                updated_by=by,
                agent_source=agent_source,
            )
            await self._commit(state)

    async def async_restore_previous(self) -> None:
        """Go back one version (a user action from the page)."""
        async with self._lock:
            state = self._state()
            if not state["history"]:
                raise ValueError("There is no earlier version")
            previous = state["history"].pop()
            state.update(
                text=previous["text"],
                updated=dt_util.utcnow().isoformat(),
                updated_by=BY_USER,
                agent_source=None,
            )
            await self._commit(state)

    async def async_set_allow_agent_edit(self, allow: bool) -> None:
        async with self._lock:
            state = self._state()
            state["allow_agent_edit"] = bool(allow)
            await self._commit(state)


async def async_get_instructions(hass: HomeAssistant) -> AgentInstructions:
    """The shared, loaded instructions."""
    instructions: AgentInstructions | None = hass.data.get(_DATA)
    if instructions is None:
        instructions = AgentInstructions(hass)
        await instructions.async_load()
        instructions = hass.data.setdefault(_DATA, instructions)
    return instructions
