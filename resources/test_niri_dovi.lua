-- Offline: lua resources/test_niri_dovi.lua (also works with LuaJIT).
-- With mpv: mpv --no-config --vo=null --ao=null --script=resources/test_niri_dovi.lua clip.mkv
local script = (debug.getinfo(1, "S").source:match("^@(.*/)") or "") .. "niri-dovi.lua"

local function load_script(player, utils)
    local modules = {mp = player, ["mp.utils"] = utils}
    assert(loadfile(script, "t", {
        require = function(name) return assert(modules[name]) end,
        os = {getenv = function(key) assert(key == "NIRI_SOCKET"); return "mock" end},
        string = string, table = table, type = type, ipairs = ipairs, pairs = pairs,
    }))()
end

-- Exercise real properties, events and timers without contacting a compositor.
if mp then
    local utils = require "mp.utils"
    local windows = utils.format_json({{pid = mp.get_property_number("pid"), id = 17}})
    local function execute(cmd)
        assert(cmd.name == "subprocess" and cmd.args[1] == "niri")
        if cmd.args[4] == "windows" then return {status = 0, stdout = windows} end
        assert(cmd.args[4] == "set-window-hdr-content" and cmd.args[6] == "17")
        print("hint " .. cmd.args[7])
        return {status = 0}
    end
    load_script(setmetatable({
        command_native = execute,
        command_native_async = function(cmd, fn)
            return mp.add_timeout(0, function() fn(true, execute(cmd)) end)
        end,
        abort_async_command = function(timer) timer:kill() end,
    }, {__index = mp, __newindex = mp}), utils)
    return
end

local dv = {colormatrix = "dolbyvision", gamma = "pq"}
local hdr = {colormatrix = "bt.2020-ncl", gamma = "pq"}
local sdr = {colormatrix = "bt.709", gamma = "bt.1886"}
local own = {pid = 42, id = 17}
local replacement = {pid = 42, id = 18}
local other = {pid = 43, id = 99, is_focused = true, app_id = "mpv"}

local function player()
    local mp, utils, timers, pending = {}, {}, {}, nil
    local p = {
        events = {}, messages = {}, watch = {}, windows = {other, own}, queries = 0, actions = {},
        now = 0, visible_at = 0, target = "17",
        props = {
            ["current-tracks/video/id"] = 1,
            ["current-tracks/video/dolby-vision-profile"] = 8,
            ["video-target-params"] = {colormatrix = "rgb", gamma = "pq"},
        },
    }
    function mp.get_property_number(key) assert(key == "pid"); return 42 end
    function mp.get_property_native(key) return p.props[key] end
    function mp.register_event(name, fn) p.events[name] = fn end
    function mp.register_script_message(name, fn) p.messages[name] = fn end
    function mp.add_hook(name, _, fn) p.events[name] = fn end
    function mp.observe_property(key, format, fn)
        assert(format == "native" and (key:find("/") or key == "display-names"
            or key == "vo-configured"), "avoid observing whole metadata maps")
        p.watch[key] = fn
    end
    function mp.add_timeout(delay, fn, disabled)
        assert(delay > 0)
        local timer = {}
        function timer:kill() timers[self] = nil end
        function timer:resume() timers[self] = p.now + delay end
        function timer:is_enabled() return timers[self] ~= nil end
        timer.fn = fn
        if not disabled then timer:resume() end
        return timer
    end

    -- Snapshot at query time so a late callback can contain a stale window ID.
    local snapshot
    local function execute(cmd)
        assert(cmd.name == "subprocess" and cmd.playback_only == false)
        assert(cmd.capture_stdout and cmd.capture_stderr)
        if table.concat(cmd.args, " ") == "niri msg --json windows" then
            p.queries = p.queries + 1
            snapshot = p.now < p.visible_at and {} or p.windows
            return {status = 0, stdout = "mock windows"}
        end
        assert(#cmd.args == 7 and table.concat(cmd.args, " ", 1, 5) ==
            "niri msg action set-window-hdr-content --id")
        assert(cmd.args[6] == p.target, "wrong window ID")
        table.insert(p.actions, cmd.args[7])
        return {status = p.status or 0}
    end
    function utils.parse_json(value) assert(value == "mock windows"); return snapshot end
    function mp.command_native_async(cmd, fn)
        assert(not pending, "overlapping subprocesses")
        local result = execute(cmd)
        pending = function() fn(true, result) end
        return pending
    end
    function mp.abort_async_command(handle) assert(handle == pending); pending = nil end
    function mp.command_native(cmd) assert(p.closing); return execute(cmd) end
    function p.step(deadline)
        if pending then
            local reply = pending
            pending = nil
            reply()
        else
            local timer, at
            for t, time in pairs(timers) do
                if not at or time < at then timer, at = t, time end
            end
            if not timer or (deadline and at > deadline) then return false end
            timer:kill()
            p.now = at
            timer.fn()
        end
        return true
    end
    function p.expect(actions, seconds)
        local deadline = seconds and p.now + seconds
        for _ = 1, 30 do
            if not p.step(deadline) then
                p.now = deadline or p.now
                local got = table.concat(p.actions, " ")
                assert(got == actions, "expected [" .. actions .. "], got [" .. got .. "]")
                return
            end
        end
        error("unbounded retries")
    end
    function p.video(input, filtered)
        p.props["video-params"] = input
        p.props["video-out-params"] = filtered or input
        for name, fn in pairs(p.watch) do
            local map, field = name:match("^(video.-params)/(.+)$")
            local values = map and p.props[map]
            fn(name, values and values[field] or p.props[name])
        end
    end
    function p.property(name, value)
        p.props[name] = value
        p.watch[name](name, value)
    end
    function p.shutdown()
        p.closing = true
        p.events.shutdown()
    end
    function p.unload()
        p.closing = true
        p.messages["niri-dovi-unload"]()
        assert(mp.keep_running == false)
    end

    function p.loaded()
        p.events["file-loaded"]()
        p.events["playback-restart"]()
    end

    load_script(mp, utils)
    return p
end

-- A profile and a PQ target say nothing about which pixels reached the filters.
local p = player()
p.video(dv)
p.expect("dolby-vision")
p.video(dv, hdr)
p.expect("dolby-vision hdr10")
p.video(hdr)
p.expect("dolby-vision hdr10")
p.video({colormatrix = "bt.2020-ncl", gamma = "pq", ["scene-max-r"] = 1783, ["max-pq-y"] = 0.79})
p.expect("dolby-vision hdr10")
p.video(sdr)
p.expect("dolby-vision hdr10 sdr")
p.video(sdr, hdr)
p.expect("dolby-vision hdr10 sdr")
p.video({gamma = "hlg"})
p.expect("dolby-vision hdr10 sdr auto")
p.video(nil)
p.expect("dolby-vision hdr10 sdr auto")

-- mpv can inherit the RPU from a separate enhancement track after decoding
-- the HDR10 base layer. The selected base track has no DV profile in this case.
p = player()
p.props["current-tracks/video/dolby-vision-profile"] = nil
p.video(hdr, dv)
p.expect("dolby-vision")
p.video(hdr, hdr) -- stripping DV also prevents inheritance from the enhancement track
p.expect("dolby-vision hdr10")
p.video(hdr, {colormatrix = "dolbyvision", gamma = "hlg"})
p.expect("dolby-vision hdr10 auto")

p = player()
p.props["current-tracks/video/dolby-vision-profile"] = nil
p.video(dv)
p.expect("dolby-vision")
p.props["current-tracks/video/id"] = nil
p.watch["current-tracks/video/id"]()
p.expect("dolby-vision auto")
p.props["current-tracks/video/id"] = 2
p.props["current-tracks/video/albumart"] = true
p.video(dv)
p.expect("dolby-vision auto")

-- Bursts coalesce, and dynamic metadata never starts another subprocess.
p = player()
p.video(sdr)
p.video(hdr)
p.video(dv)
p.expect("dolby-vision")
for i = 1, 100 do
    p.video({colormatrix = "dolbyvision", gamma = "pq", ["max-pq-y"] = i})
    p.expect("dolby-vision")
end
assert(p.queries == 1)

-- The filtered pixels changed while the window lookup was in flight.
p = player()
p.video(dv)
p.step()
p.video(dv, hdr)
p.expect("hdr10")
assert(p.queries == 2)

for _, list in ipairs({
    false, {}, {other}, {own, {pid = 42, id = 18}}, {{pid = 42}, own},
    {own, nil, {pid = 42, id = 18}},
    {{id = 17}}, {{pid = "42", id = 17}}, {{pid = 42, id = 2^53}},
    {{pid = 42, id = 3.5}}, {{pid = 42, id = "17"}},
}) do
    p = player()
    p.windows = list
    p.video(dv)
    p.expect("")
    assert(p.queries > 0 and p.queries <= 8)
    local count = p.queries
    p.video(dv)
    p.expect("")
    assert(p.queries == count)

    -- A new file gets a fresh budget even if it has the same content type.
    p.events["start-file"]()
    p.windows = {own}
    p.loaded()
    p.expect("dolby-vision")
end

-- A slow startup can outlast the initial burst of retries.
p = player()
p.visible_at = 4.3
p.video(dv)
p.expect("dolby-vision")
assert(p.now >= p.visible_at and p.queries <= 8)

-- Window creation races playback. A failed action also needs a fresh lookup.
p = player()
p.windows = {}
p.video(hdr)
p.step() -- debounce
p.step() -- no match
p.windows = {own}
p.status = 1
p.step() -- retry
p.step() -- action fails
p.status = 0
p.expect("hdr10 hdr10")
assert(p.queries == 3)

local function playing_dv()
    local p = player()
    p.video(dv)
    p.expect("dolby-vision")
    return p
end

-- A stale windows reply can still match the cached ID and content. No more
-- display events are guaranteed after a remap on the same output.
for _, trigger in ipairs({"next file", "recreate VO"}) do
    p = playing_dv()
    if trigger == "next file" then
        p.events.on_unload()
        p.events["start-file"]()
        p.loaded()
    else
        p.property("vo-configured", false)
        p.property("vo-configured", true)
    end
    assert(p.step() and p.queries == 2) -- snapshot of 17
    p.windows, p.target = {replacement}, "18"
    p.expect("dolby-vision dolby-vision", 0.5)
    assert(p.queries == 3)
    for _ = 1, 10 do
        p.events["playback-restart"]()
        p.video(hdr, dv)
        p.expect("dolby-vision dolby-vision")
    end
    assert(p.queries == 3)
end

-- For the same mapping and type there is only one bounded confirmation read.
p = playing_dv()
p.events["start-file"]()
p.loaded()
p.expect("dolby-vision")
assert(p.queries == 3)

-- The old ID expires between a successful lookup and the IPC action.
p = playing_dv()
p.video(hdr)
assert(p.step() and p.queries == 2)
p.status = 1
assert(p.step()) -- the action on 17 fails
p.status = 0
p.windows, p.target = {replacement}, "18"
p.expect("dolby-vision hdr10 hdr10")
assert(p.queries == 3)

-- A short dropout, including recovery just before expiry, keeps the signal.
p = playing_dv()
p.video(nil)
p.expect("dolby-vision", 0.75)
p.video(dv)
p.expect("dolby-vision")
assert(p.queries == 1)

-- Repeated missing properties cannot push back the original deadline.
p.video(nil)
for _ = 1, 7 do
    p.expect("dolby-vision", 0.1)
    p.video(nil)
end
p.expect("dolby-vision auto", 0.11)
p.video(dv)
p.expect("dolby-vision auto dolby-vision")

-- A known SDR source supersedes DV while the filters are still reconfiguring.
p = playing_dv()
p.props["video-out-params"] = nil
p.watch["video-out-params/colormatrix"]()
p.expect("dolby-vision", 0.4)
p.props["video-params"] = sdr
p.watch["video-params/gamma"]()
p.expect("dolby-vision sdr", 0.16)
p.expect("dolby-vision sdr")

-- The clear lookup must re-read the current input, even before notification.
p = playing_dv()
p.video(nil)
p.expect("dolby-vision", 0.79)
assert(p.step() and p.queries == 2)
p.props["video-params"], p.props["video-out-params"] = dv, dv
p.expect("dolby-vision")

-- Crossing the grace deadline must neither clear nor restart the debounce.
for _, case in ipairs({
    {dv, "dolby-vision"}, {hdr, "dolby-vision hdr10"},
    {sdr, "dolby-vision sdr"}, {{gamma = "hlg"}, "dolby-vision auto"},
}) do
    p = playing_dv()
    p.events.on_unload()
    p.events["end-file"]()
    p.expect("dolby-vision", 0.75)
    p.events["start-file"]()
    p.video(case[1])
    p.loaded()
    p.expect("dolby-vision", 0.14)
    p.expect(case[2], 0.02)
    p.expect(case[2])
end

-- file-loaded may only provide dimensions while the VO retains the last clip.
-- Even a decoded PQ input can precede the new output during buffering.
p = player()
p.video(sdr)
p.expect("sdr")
p.events.on_unload()
p.events["end-file"]()
p.events["start-file"]()
p.expect("sdr auto", 1.1)
p.video({w = 256, h = 144}, sdr)
p.events["file-loaded"]()
p.expect("sdr auto", 0.3)
p.video(dv, sdr)
p.expect("sdr auto", 0.3)
p.video(dv)
p.events["playback-restart"]()
p.expect("sdr auto dolby-vision")

-- An old DV output paired with the next HDR10 input looks like dual-track DV.
p.events.on_unload()
p.events["start-file"]()
p.video(hdr, dv)
p.events["file-loaded"]()
p.expect("sdr auto dolby-vision auto", 0.81)
p.video(hdr)
p.events["playback-restart"]()
p.expect("sdr auto dolby-vision auto hdr10")

-- A restart without input color tags cannot make a retained SDR output current.
p = player()
p.video({w = 256, h = 144}, sdr)
p.loaded()
p.expect("")
p.video(sdr, dv)
p.expect("sdr")

-- Unload, end and start without usable video share one grace period.
p = playing_dv()
p.events.on_unload()
p.expect("dolby-vision", 0.4)
p.events["end-file"]()
p.events["start-file"]()
p.video(nil)
p.events["file-loaded"]()
p.expect("dolby-vision", 0.39)
p.expect("dolby-vision auto", 0.02)

-- A real end still clears, with bounded retries on failure.
p = playing_dv()
p.status = 1
p.events["end-file"]()
local failed = "dolby-vision" .. string.rep(" auto", 8)
p.expect(failed)
p.status = 0
p.property("display-names", {"DP-1"})
p.expect(failed .. " auto")

-- A retry for an empty window list must not clear a resumed video.
p = playing_dv()
p.windows = {}
p.events["end-file"]()
p.expect("dolby-vision", 0.81)
p.windows = {own}
p.video(hdr)
p.loaded()
p.expect("dolby-vision hdr10")

-- An obsolete lookup must not set a hint. Late properties cannot revive a file.
p = player()
p.video(dv)
p.step()
p.events["end-file"]()
p.video(sdr)
p.expect("")
p.loaded()
p.expect("sdr")
p.events.on_unload()
p.events["end-file"]()
p.expect("sdr auto")

-- A write is still in flight when the next file starts.
p = player()
p.video(dv)
p.step()
p.step()
p.events["start-file"]()
p.loaded()
p.expect("dolby-vision")
-- The fullscreen PQ surface survives until after mpv shuts down its scripts.
-- Clearing the hint here would select HDR10 before returning to the desktop.
p.events["end-file"]()
local before_shutdown = p.queries
p.shutdown()
p.expect("dolby-vision")
assert(p.queries == before_shutdown)

-- Quitting can interrupt an outstanding write before the end-file notification.
p = player()
p.video(dv)
p.step()
p.step()
p.props["playback-abort"] = true
p.shutdown()
p.expect("dolby-vision")
assert(p.queries == 1)

-- A shutdown of just the script during live playback still needs to clear.
p = playing_dv()
p.props["playback-abort"] = false
p.shutdown()
p.expect("dolby-vision auto")

-- Explicit unload also covers idle playback before the grace timer fires.
p = playing_dv()
p.events.on_unload()
p.props["playback-abort"] = true
p.unload()
p.expect("dolby-vision auto")

-- Removal during a pending lookup must not apply a hint afterwards.
p = player()
p.video(dv)
assert(p.step())
p.unload()
p.expect("")

p = player()
p.video(dv)
p.step()
p.step()
p.windows = {{pid = 42, id = 18}}
p.unload()
p.expect("dolby-vision")

-- Restart can wake a sleeping retry or try once after exhaustion, never loop.
for _, when in ipairs({0.2, 20}) do
    p = player()
    p.windows = {}
    p.video(dv)
    p.expect("", when)
    local count = p.queries
    p.windows = {own}
    p.events["playback-restart"]()
    p.expect("dolby-vision", 0.16)
    p.events["playback-restart"]()
    p.expect("dolby-vision")
    assert(p.queries == count + 1)
end

p = player()
p.windows = {}
p.video(dv)
p.expect("")
local exhausted = p.queries
for _ = 1, 3 do
    p.events["playback-restart"]()
    p.expect("")
end
assert(p.queries == exhausted + 1)

-- A mapping event can restart discovery after all startup attempts were used.
p = player()
p.windows = {}
p.video(dv)
p.expect("")
p.windows = {own}
p.property("display-names", {"DP-1"})
p.expect("dolby-vision")
local count = p.queries
for _ = 1, 100 do
    p.property("display-names", {"DP-1"})
    p.expect("dolby-vision")
end
assert(p.queries == count)
p.property("display-names", {"HDMI-A-1"})
p.expect("dolby-vision") -- same window, no duplicate action
p.windows, p.target = {replacement}, "18"
p.property("vo-configured", false)
p.property("vo-configured", true)
p.expect("dolby-vision dolby-vision")
p.unload()
p.expect("dolby-vision dolby-vision auto")

-- Rebuilding the window invalidates an outstanding query for its predecessor.
p = player()
p.video(dv)
p.step()
p.windows, p.target = {replacement}, "18"
p.property("display-names", {"DP-1"})
p.expect("dolby-vision")

-- The same protection applies to a late lookup for auto during a file change.
p = playing_dv()
p.events["end-file"]()
assert(p.step() and p.queries == 2)
p.windows, p.target = {replacement, {pid = 43, id = 17}}, "18"
p.property("display-names", {"HDMI-A-1"})
p.video(hdr)
p.loaded()
p.expect("dolby-vision hdr10")

p = playing_dv()
p.events["start-file"]()
p.windows, p.target = {replacement}, "18"
p.loaded()
p.expect("dolby-vision dolby-vision")
print("niri-dovi offline tests passed")
