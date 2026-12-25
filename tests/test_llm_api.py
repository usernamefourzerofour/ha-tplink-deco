"""Tests for the LLM tools offered to Assist and the MCP server."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch
from zoneinfo import ZoneInfo

from homeassistant.config_entries import ConfigEntryState
from homeassistant.exceptions import Unauthorized
from homeassistant.helpers import llm
from homeassistant.util import dt as dt_util
import pytest

from custom_components.tplink_deco import llm_api
from custom_components.tplink_deco.agent_instructions import AgentInstructions
from custom_components.tplink_deco.const import CLIENT_HISTORY_KEY
from custom_components.tplink_deco.const import CONF_AGENT_CONTROL
from custom_components.tplink_deco.const import COORDINATOR_CLIENTS_KEY
from custom_components.tplink_deco.const import COORDINATOR_DECOS_KEY
from custom_components.tplink_deco.const import COORDINATOR_WIRELESS_KEY
from custom_components.tplink_deco.const import DOMAIN
from custom_components.tplink_deco.coordinator import CoordinatorHealth
from custom_components.tplink_deco.coordinator import TpLinkDeco
from custom_components.tplink_deco.coordinator import TpLinkDecoClient
from custom_components.tplink_deco.coordinator import TpLinkDecoData
from custom_components.tplink_deco.exceptions import UnsupportedFirmwareException
from custom_components.tplink_deco.log_analysis import CONTEXT_LINES
from custom_components.tplink_deco.log_analysis import LogFilter
from custom_components.tplink_deco.log_analysis import select_log_lines
from custom_components.tplink_deco.log_analysis import summarize_log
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


def _event(time, kind, name, number):
    mac = f"AA-BB-CC-00-00-0{number}"
    return {"time": time, "event": kind, "name": name, "mac": mac, "deco": "Hall"}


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
            client_query_mode="per_node",
        ),
        COORDINATOR_WIRELESS_KEY: SimpleNamespace(
            data={"main": True, "guest": False},
            ssids={"main": {"band2_4": "Home"}},
            last_update_success=True,
        ),
        CLIENT_HISTORY_KEY: SimpleNamespace(
            since="2026-10-15T00:00:00+00:00",
            events=[
                _event("2026-10-15T10:00:00+00:00", "offline", "Phone", 1),
                _event("2026-10-15T11:00:00+00:00", "online", "Phone", 1),
                _event("2026-10-15T12:00:00+00:00", "offline", "Phone", 1),
                _event("2026-10-15T13:00:00+00:00", "offline", None, 2),
            ],
        ),
    }


async def _run_executor_job(target, *args):
    return target(*args)


def _hass(*entry_ids, log=LOG, control=False):
    entries = {
        entry_id: SimpleNamespace(
            entry_id=entry_id,
            domain=DOMAIN,
            state=ConfigEntryState.LOADED,
            title=entry_id.title(),
            data={CONF_AGENT_CONTROL: control},
        )
        for entry_id in entry_ids or ("first",)
    }
    users = {
        "admin": SimpleNamespace(id="admin", is_active=True, is_admin=True),
        "guest": SimpleNamespace(id="guest", is_active=True, is_admin=False),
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


@pytest.fixture(name="instructions", autouse=True)
def _instructions():
    store = SimpleNamespace(data=None)
    store.async_load = AsyncMock(side_effect=lambda: store.data)
    store.async_save = AsyncMock(side_effect=lambda data: setattr(store, "data", data))
    instructions = AgentInstructions(MagicMock(), store)
    with patch.object(
        llm_api, "async_get_instructions", AsyncMock(return_value=instructions)
    ):
        yield instructions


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
    [
        llm_api.GetInstructionsTool,
        llm_api.GetLogSummaryTool,
        llm_api.GetSystemLogTool,
        llm_api.GetStatusTool,
        llm_api.GetClientsTool,
        llm_api.GetClientHistoryTool,
        llm_api.GetWifiTool,
        llm_api.SetInstructionsTool,
        llm_api.RebootTool,
        llm_api.SetPollingTool,
    ],
)
async def test_tools_require_admin_on_older_versions(monkeypatch, tool, user_id):
    monkeypatch.setattr(llm_api, "_API_REQUIRES_ADMIN", False)
    hass = _hass()
    data, error = await _call(hass, tool(), user_id=user_id)
    assert error
    assert list(data) == ["error"]
    _api(hass).async_get_system_log.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not llm_api._API_REQUIRES_ADMIN, reason="Home Assistant cannot require it"
)
async def test_api_requires_admin():
    """Home Assistant refuses other users when the API is chosen directly."""
    hass = _hass()
    api = llm_api.DecoAPI(hass)
    assert api.requires_admin is True
    for user_id, allowed in (("admin", True), ("guest", False), (None, False)):
        context = SimpleNamespace(context=SimpleNamespace(user_id=user_id))
        if allowed:
            assert (await llm.async_get_authorized_api_instance(api, context)).tools
        else:
            with pytest.raises(Unauthorized):
                await llm.async_get_authorized_api_instance(api, context)


@pytest.mark.asyncio
@pytest.mark.skipif(
    not llm_api._API_REQUIRES_ADMIN, reason="Home Assistant cannot require it"
)
async def test_tools_leave_the_user_to_whoever_hands_them_out():
    _, error = await _call(_hass(), llm_api.GetSystemLogTool(), user_id="guest")
    assert not error


@pytest.mark.asyncio
async def test_users_chosen_in_an_earlier_version_are_dropped():
    store = SimpleNamespace(data={"text": "Hi", "users": ["guest"]})
    store.async_load = AsyncMock(side_effect=lambda: store.data)
    store.async_save = AsyncMock(side_effect=lambda data: setattr(store, "data", data))
    instructions = AgentInstructions(MagicMock(), store)
    await instructions.async_load()
    assert instructions.text == "Hi"
    await instructions.async_set("Hello")
    assert "users" not in store.data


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
        page = select_log_lines(text, LogFilter(), limit=10, offset=offset)
        pages = page["lines"] + pages
        offset = page["next_offset"]
    assert pages == text.splitlines()
    assert select_log_lines(text, LogFilter(), offset=99)["lines"] == []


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


def test_summary_groups_messages_that_differ_in_variable_parts():
    text = "\n".join(
        [
            "Thu Oct 15 18:00:00 2026 daemon.err hostapd: AA:BB:CC:00:00:01 left",
            "Thu Oct 15 18:01:00 2026 daemon.err hostapd: AA:BB:CC:00:00:02 left",
            "  continued",
            "Thu Oct 15 18:02:00 2026 daemon.info dhcp[9]: ACK 10.0.0.1 stok=abc123",
        ]
    )
    data = summarize_log(text, LogFilter())
    assert data["by_severity"] == {"error": 2, "info": 1}
    assert data["by_process"] == {"hostapd": 2, "dhcp": 1}
    assert data["lines_without_timestamp"] == 1
    assert data["different_messages"] == 2
    [problem] = data["top_problems"]
    assert (problem["count"], problem["message"]) == (2, "<mac> left")
    assert problem["latest_example"] == "AA:BB:CC:00:00:02 left"
    assert problem["first"] == "2026-10-15T18:00:00+02:00"
    [other] = data["top_other_messages"]
    assert other["message"] == "ACK <ip> stok=REDACTED"
    assert "abc123" not in str(data)


def _severe_log():
    return "\n".join(
        [
            *["Thu Oct 15 18:00:00 2026 daemon.err dhcp: Sending ACK"] * 3,
            *["Thu Oct 15 18:00:30 2026 daemon.warn upnp: unsupported"] * 5,
            "Thu Oct 15 18:01:00 2026 user.crit : ntp check",
            "Thu Oct 15 18:01:30 2026 user.crit : ntp check",
            "Thu Oct 15 18:02:00 2026 user.emerg : tp215,22[1020]:",
            "",
            "Thu Oct 15 18:03:00 2026 daemon.err uhttpd[1]: GET /;stok=abc123/admin",
            "  continued",
            "Thu Oct 15 18:03:01 2026 user.emerg : tp215,22[1175]:",
        ]
    )


def test_summary_lists_severe_messages_first():
    data = summarize_log(_severe_log(), LogFilter())
    assert [(p["severity"], p["count"]) for p in data["top_problems"]] == [
        ("emergency", 2),
        ("critical", 2),
        ("warning", 5),
        ("error", 3),
        ("error", 1),
    ]
    [top] = summarize_log(_severe_log(), LogFilter(), top=1)["top_problems"]
    assert top["severity"] == "emergency"


def test_summary_shows_lines_before_severe_messages():
    # The filter leaves the lines before out of the counts, not of the context.
    data = summarize_log(_severe_log(), LogFilter(contains="emerg"))
    assert data["matching_lines"] == 2
    [emergency] = data["top_problems"]
    before = emergency["lines_before_latest"]
    assert len(before) == CONTEXT_LINES
    assert before[-2:] == [
        "Thu Oct 15 18:03:00 2026 daemon.err uhttpd[1]: GET /;stok=REDACTED/admin",
        "  continued",
    ]

    data = summarize_log(_severe_log(), LogFilter(contains="dhcp"))
    assert "lines_before_latest" not in data["top_problems"][0]

    first = "Thu Oct 15 18:00:00 2026 user.emerg : tp215,22[1]:"
    [emergency] = summarize_log(first, LogFilter())["top_problems"]
    assert emergency["lines_before_latest"] == []


@pytest.mark.asyncio
async def test_summary_tool_uses_filters():
    data, error = await _call(_hass(), llm_api.GetLogSummaryTool(), contains="hostapd")
    assert not error
    assert data["by_process"] == {"hostapd": 1}


@pytest.mark.asyncio
async def test_client_history_filters_and_counts():
    tool = llm_api.GetClientHistoryTool()
    data, error = await _call(_hass(), tool, search="aa:bb:cc:00:00:01")
    assert not error
    assert data["matching_events"] == 3
    assert data["most_often_offline"] == [
        {"name": "Phone", "mac": "AA-BB-CC-00-00-01", "times": 2}
    ]
    data, _ = await _call(
        _hass(), tool, start_time="2026-10-15T13:00:00", end_time="2026-10-15T14:30:00"
    )
    assert [e["time"] for e in data["events"]] == [
        "2026-10-15T13:00:00+02:00",
        "2026-10-15T14:00:00+02:00",
    ]
    data, _ = await _call(_hass(), tool, limit=1)
    assert (data["events"][0]["name"], data["next_offset"]) == (None, 1)


@pytest.mark.asyncio
async def test_wifi():
    data, error = await _call(_hass(), llm_api.GetWifiTool())
    assert not error
    assert data["networks"] == [
        {"network": "main", "enabled": True, "names_by_band": {"band2_4": "Home"}},
        {"network": "guest", "enabled": False},
    ]


async def _tool_names(hass):
    with patch.object(llm_api.llm, "APIInstance", side_effect=SimpleNamespace):
        api = await llm_api.DecoAPI(hass).async_get_api_instance(MagicMock())
    return {tool.name for tool in api.tools}


@pytest.mark.asyncio
async def test_changing_tools_are_offered_only_when_allowed(instructions):
    control = {"deco_reboot", "deco_set_polling"}
    names = await _tool_names(_hass())
    assert not names & {*control, "deco_set_instructions"}
    await instructions.async_set_allow_agent_edit(True)
    names = await _tool_names(_hass(control=True))
    assert {*control, "deco_set_instructions"} <= names


@pytest.mark.asyncio
async def test_instructions_change_only_when_allowed(instructions):
    await instructions.async_set("old")
    tool = llm_api.SetInstructionsTool()
    _, error = await _call(_hass(), tool, text="new")
    assert error
    assert instructions.text == "old"
    await instructions.async_set_allow_agent_edit(True)
    data, error = await _call(_hass(), tool, text="new")
    assert not error
    assert data["previous"] == "old"
    data, _ = await _call(_hass(), llm_api.GetInstructionsTool())
    assert (data["instructions"], data["written_by_user"]) == ("new", False)


@pytest.mark.asyncio
async def test_reboot_needs_permission_and_known_unit():
    tool = llm_api.RebootTool()
    mac = "aa:bb:cc:00:00:ff"
    for hass, macs in (
        (_hass(), [mac]),
        (_hass(control=True), [mac, "00:00:00:00:00:00"]),
        (_hass(control=True), []),
    ):
        _api(hass).async_reboot_decos = AsyncMock()
        _, error = await _call(hass, tool, macs=macs)
        assert error
        _api(hass).async_reboot_decos.assert_not_awaited()

    hass = _hass(control=True)
    _api(hass).async_reboot_decos = AsyncMock()
    _, error = await _call(hass, tool, macs=[mac, mac])
    assert not error
    _api(hass).async_reboot_decos.assert_awaited_once_with(["AA-BB-CC-00-00-FF"])


@pytest.mark.asyncio
async def test_polling_needs_permission():
    hass = _hass()
    _, error = await _call(hass, llm_api.SetPollingTool(), paused=True)
    assert error
    assert not hass.data[DOMAIN]["first"][COORDINATOR_DECOS_KEY].paused

    hass = _hass(control=True)
    data, error = await _call(hass, llm_api.SetPollingTool(), paused=True)
    assert not error
    assert data == {"paused": True}
    assert hass.data[DOMAIN]["first"][COORDINATOR_DECOS_KEY].paused
