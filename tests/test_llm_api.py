"""Tests for the LLM tools offered to Assist and the MCP server."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch
from zoneinfo import ZoneInfo

from homeassistant.config_entries import ConfigEntryState
from homeassistant.util import dt as dt_util
import pytest

from custom_components.tplink_deco import llm_api
from custom_components.tplink_deco.const import COORDINATOR_CLIENTS_KEY
from custom_components.tplink_deco.const import COORDINATOR_DECOS_KEY
from custom_components.tplink_deco.const import DOMAIN
from custom_components.tplink_deco.coordinator import CoordinatorHealth
from custom_components.tplink_deco.coordinator import TpLinkDeco
from custom_components.tplink_deco.coordinator import TpLinkDecoClient
from custom_components.tplink_deco.coordinator import TpLinkDecoData
from custom_components.tplink_deco.exceptions import UnsupportedFirmwareException
from custom_components.tplink_deco.system_log import SystemLogLevel

LOG = """\
partial line from before the buffer
Thu Oct 15 18:00:00 2026 daemon.info udhcpd[1]: Sending ACK to 10.0.0.19
Thu Oct 15 18:05:00 2026 daemon.err hostapd: AA:BB:CC:00:00:01 disassociated
  continued output
Thu Oct 15 18:10:00 2026 user.info web: GET /;stok=abc123/admin
"""


@pytest.fixture(autouse=True)
def _copenhagen():
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(ZoneInfo("Europe/Copenhagen"))
    yield
    dt_util.set_default_time_zone(previous)


def _entry_data(log=LOG):
    deco = TpLinkDeco("AA-BB-CC-00-00-FF")
    deco.name = "Living Room"
    deco.online = True
    online = TpLinkDecoClient("AA-BB-CC-00-00-01")
    online.name = "Phone"
    online.online = True
    online.ip_address = "10.0.0.19"
    online.deco_mac = deco.mac
    offline = TpLinkDecoClient("AA-BB-CC-00-00-02")
    return {
        COORDINATOR_DECOS_KEY: SimpleNamespace(
            api=MagicMock(async_get_system_log=AsyncMock(return_value=log)),
            data=TpLinkDecoData(deco, {deco.mac: deco}),
            health=CoordinatorHealth(),
            last_update_success=True,
            paused=False,
        ),
        COORDINATOR_CLIENTS_KEY: SimpleNamespace(
            data={online.mac: online, offline.mac: offline},
            health=CoordinatorHealth(),
            last_update_success=True,
        ),
    }


async def _run_executor_job(target, *args):
    return target(*args)


def _hass(*entry_ids, log=LOG):
    entries = {
        entry_id: SimpleNamespace(
            entry_id=entry_id,
            domain=DOMAIN,
            state=ConfigEntryState.LOADED,
            title=entry_id.title(),
        )
        for entry_id in entry_ids or ("first",)
    }
    users = {
        "admin": SimpleNamespace(is_active=True, is_admin=True),
        "guest": SimpleNamespace(is_active=True, is_admin=False),
    }
    return SimpleNamespace(
        data={DOMAIN: {entry_id: _entry_data(log) for entry_id in entries}},
        auth=SimpleNamespace(async_get_user=AsyncMock(side_effect=users.get)),
        config_entries=SimpleNamespace(
            async_entries=lambda domain: list(entries.values()),
            async_get_entry=entries.get,
        ),
        async_add_executor_job=_run_executor_job,
    )


def _api(hass, entry_id="first"):
    return hass.data[DOMAIN][entry_id][COORDINATOR_DECOS_KEY].api


async def _call(hass, tool, user_id="admin", **args):
    """Return (data, is_error) on old and new Home Assistant versions."""
    result = await tool.async_call(
        hass,
        SimpleNamespace(tool_name=tool.name, tool_args=args),
        SimpleNamespace(context=SimpleNamespace(user_id=user_id)),
    )
    data = getattr(result, "data", result)
    return data, "error" in data


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", ["guest", "unknown", None])
@pytest.mark.parametrize(
    "tool",
    [llm_api.GetSystemLogTool, llm_api.GetStatusTool, llm_api.GetClientsTool],
)
async def test_tools_require_admin(tool, user_id):
    hass = _hass()
    data, error = await _call(hass, tool(), user_id=user_id)
    assert error
    assert list(data) == ["error"]
    _api(hass).async_get_system_log.assert_not_awaited()


@pytest.mark.asyncio
async def test_log_defaults_to_everything_and_masks_session_token():
    hass = _hass()
    data, error = await _call(hass, llm_api.GetSystemLogTool())
    assert not error
    _api(hass).async_get_system_log.assert_awaited_once_with(SystemLogLevel.ALL)
    assert data["lines"] == LOG.replace("abc123", "REDACTED").splitlines()
    assert data["next_offset"] is None


@pytest.mark.asyncio
async def test_log_passes_level_to_router():
    hass = _hass()
    await _call(hass, llm_api.GetSystemLogTool(), level="ERROR")
    _api(hass).async_get_system_log.assert_awaited_once_with(SystemLogLevel.ERROR)


@pytest.mark.asyncio
@pytest.mark.parametrize("mac", ["aa:bb:cc:00:00:01", "AA-BB-CC-00-00-01"])
async def test_log_finds_mac_in_either_notation(mac):
    data, _ = await _call(_hass(), llm_api.GetSystemLogTool(), contains=mac)
    assert data["matching_lines"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "+02:00"])
async def test_log_time_window_keeps_continuation_lines(suffix):
    data, _ = await _call(
        _hass(),
        llm_api.GetSystemLogTool(),
        start_time=f"2026-10-15T18:05:00{suffix}",
        end_time=f"2026-10-15T18:06:00{suffix}",
    )
    assert data["lines"] == LOG.splitlines()[2:4]


def test_log_pages_cover_every_line_once():
    text = "\n".join(str(n) for n in range(25))
    offset, pages = 0, []
    while offset is not None:
        page = llm_api.select_log_lines(text, limit=10, offset=offset)
        pages = page["lines"] + pages
        offset = page["next_offset"]
    assert pages == text.splitlines()
    assert llm_api.select_log_lines(text, offset=99)["lines"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"level": "LOUD"},
        {"limit": 0},
        {"start_time": "yesterday"},
        {"start_time": "2026-13-45T00:00:00"},
        {"start_time": "2026-10-16T00:00:00", "end_time": "2026-10-15T00:00:00"},
        {"config_entry_id": "missing"},
    ],
)
async def test_log_rejects_bad_arguments_before_download(args):
    hass = _hass()
    _, error = await _call(hass, llm_api.GetSystemLogTool(), **args)
    assert error
    _api(hass).async_get_system_log.assert_not_awaited()


@pytest.mark.asyncio
async def test_log_needs_entry_when_two_are_loaded():
    hass = _hass("first", "second")
    data, error = await _call(hass, llm_api.GetSystemLogTool())
    assert error
    assert "config_entry_id" in data["error"]
    _, error = await _call(hass, llm_api.GetSystemLogTool(), config_entry_id="second")
    assert not error
    _api(hass, "first").async_get_system_log.assert_not_awaited()


@pytest.mark.asyncio
async def test_log_explains_empty_log():
    data, error = await _call(_hass(log=""), llm_api.GetSystemLogTool())
    assert not error
    assert "empty log" in data["note"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "err",
    [
        UnsupportedFirmwareException("not supported"),
        OSError("http://deco/cgi-bin/luci/;stok=abc123/admin not reachable"),
    ],
)
async def test_log_failure_is_reported_without_session_token(err):
    hass = _hass()
    _api(hass).async_get_system_log.side_effect = err
    data, error = await _call(hass, llm_api.GetSystemLogTool())
    assert error
    assert type(err).__name__ in data["error"]
    assert "abc123" not in data["error"]


@pytest.mark.asyncio
async def test_status_lists_entries_and_decos():
    data, error = await _call(_hass("first", "second"), llm_api.GetStatusTool())
    assert not error
    assert [e["config_entry_id"] for e in data["entries"]] == ["first", "second"]
    assert data["entries"][0]["clients_online"] == 1
    assert data["entries"][0]["decos"][0]["name"] == "Living Room"


@pytest.mark.asyncio
async def test_clients_filters():
    hass = _hass()
    data, _ = await _call(hass, llm_api.GetClientsTool())
    assert [c["name"] for c in data["clients"]] == ["Phone"]
    assert data["clients"][0]["deco"] == "Living Room"
    data, _ = await _call(hass, llm_api.GetClientsTool(), include_offline=True)
    assert data["count"] == 2
    data, _ = await _call(
        hass,
        llm_api.GetClientsTool(),
        search="aa:bb:cc:00:00:02",
        include_offline=True,
    )
    assert [c["mac"] for c in data["clients"]] == ["AA-BB-CC-00-00-02"]


def test_time_without_offset_is_local():
    parsed = llm_api._parse_time({"start_time": "2026-10-15T18:00:00"}, "start_time")
    assert parsed == datetime(2026, 10, 15, 18, tzinfo=ZoneInfo("Europe/Copenhagen"))


def test_api_is_registered_once_and_removed():
    hass = SimpleNamespace(data={})
    unregister = MagicMock()
    with patch.object(
        llm_api.llm, "async_register_api", return_value=unregister
    ) as register:
        llm_api.async_setup_llm_api(hass)
        llm_api.async_setup_llm_api(hass)
        register.assert_called_once()
    llm_api.async_remove_llm_api(hass)
    llm_api.async_remove_llm_api(hass)
    unregister.assert_called_once()
