-- mpv content hints for niri. The compositor decides when a hint applies.
local mp = require "mp"
local utils = require "mp.utils"
local pid = mp.get_property_number("pid")
if not os.getenv("NIRI_SOCKET") or not pid or pid <= 0 then return end

local sdr = {
    ["bt.1886"] = true, srgb = true, ["gamma1.8"] = true, ["gamma2.0"] = true,
    ["gamma2.2"] = true, ["gamma2.4"] = true, ["gamma2.6"] = true, ["gamma2.8"] = true,
}

local active = true
-- A script loaded during playback may have missed file-loaded and playback-restart.
local waiting_for_vo = mp.get_property_native("seeking") == true

-- nil means the next frame's colors aren't available yet. An explicit non-DV
-- transfer such as HLG can clear the hint without waiting for missing data.
local function content()
    if not active or not mp.get_property_native("current-tracks/video/id") then return end
    if mp.get_property_native("current-tracks/video/albumart") then return "auto" end

    -- A PQ render target can contain SDR. Track profiles describe the container.
    local input = mp.get_property_native("video-params")
    if not input or not input.gamma then return end
    if sdr[input.gamma] then return "sdr" end

    -- mpv can retain the previous file's VO parameters through file-loaded,
    -- even after it starts reporting the new decoder's dimensions and colors.
    if waiting_for_vo then return end
    local filtered = mp.get_property_native("video-out-params")
    if not filtered or not filtered.gamma then return end
    if sdr[filtered.gamma] then return "sdr" end

    -- A paired enhancement track can add the RPU after the HDR10 base layer
    -- was decoded. A filter can also strip it before the frame reaches the VO.
    if input.gamma == "pq" and filtered.gamma == "pq" then
        if filtered.colormatrix == "dolbyvision" then return "dolby-vision" end
        return "hdr10"
    end
    return "auto"
end

local function subprocess(args)
    return {
        name = "subprocess", args = args, playback_only = false,
        capture_stdout = true, capture_stderr = true,
    }
end

local windows = subprocess({"niri", "msg", "--json", "windows"})
local function action(id, hint)
    return subprocess({"niri", "msg", "action", "set-window-hdr-content", "--id", id, hint})
end

local function unique_window(result)
    if not result or result.status ~= 0 or type(result.stdout) ~= "string" then return end
    local list = utils.parse_json(result.stdout)
    if type(list) ~= "table" then return end
    local id
    for index, w in pairs(list) do
        if type(index) ~= "number" or type(w) ~= "table" then return end
        if w.pid == pid then
            -- mpv's Lua numbers may be doubles. Never round a u64 into another ID.
            if id or type(w.id) ~= "number" or w.id < 0 or w.id >= 2^53 or w.id % 1 ~= 0 then
                return
            end
            id = string.format("%.0f", w.id)
        end
    end
    return id
end

local window, applied, target
local running, retry, closed
local changed, debounce
local delays = {0.25, 0.5, 1, 2, 2, 4, 8}

local function run(command, callback)
    running = mp.command_native_async(command, function(ok, result)
        running = nil
        if not closed then callback(ok and result) end
    end)
end

-- Invalidate outstanding lookups without forgetting what the window received.
local function invalidate()
    if retry then retry:kill() end
    retry, target = nil, nil
end

local function send()
    retry = nil
    if running or closed or not target then return end
    local job, hint = target, target.hint
    if hint == "auto" and not window then return end

    local function done(ok)
        if job ~= target then return send() end
        job.failures = ok and 0 or job.failures + 1
        local delay = delays[job.failures]
        if delay then retry = mp.add_timeout(delay, send) end
    end

    run(windows, function(result)
        if job ~= target then return send() end
        -- Playback may have recovered while the clear was looking up its window.
        if hint ~= (content() or "auto") then
            invalidate()
            if not debounce:is_enabled() then changed() end
            return
        end
        local id = unique_window(result)
        if not id then return done(false) end
        if hint == "auto" and id ~= window then
            window, applied = nil, nil
            return done(true)
        end
        if id == window and hint == applied then
            -- The first snapshot after a file or mapping change may predate
            -- unmap. Confirm once without rewriting an unchanged window.
            if not job.confirming then
                job.confirming = true
                retry = mp.add_timeout(delays[1], send)
                return
            end
            return done(true)
        end

        window, applied = id, nil
        run(action(id, hint), function(reply)
            if not reply or reply.status ~= 0 then return done(false) end
            if hint == "auto" then window = nil else applied = hint end
            done(true)
        end)
    end)
end

local function request(hint)
    if target and target.hint == hint then return end
    invalidate()
    target = {hint = hint, failures = 0}
    send()
end

-- One deadline spans unload, playlist advance and decoder reconfiguration.
-- Never extend it on repeated reports of missing parameters.
local grace = mp.add_timeout(0.8, function()
    if not content() then
        request("auto")
    elseif not debounce:is_enabled() then
        debounce:resume()
    end
end, true)
debounce = mp.add_timeout(0.15, function()
    local hint = content()
    if not hint then return changed() end
    grace:kill()
    request(hint)
end, true)
changed = function()
    debounce:kill()
    if content() then
        debounce:resume()
    elseif not target or target.hint ~= "auto" then
        if target and target.hint ~= applied then invalidate() end
        if window and not grace:is_enabled() then grace:resume() end
    end
end

-- Whole parameter maps can change on every frame due to dynamic HDR metadata.
for _, name in ipairs({
    "current-tracks/video/id", "current-tracks/video/albumart",
    "video-params/colormatrix", "video-params/gamma",
    "video-out-params/colormatrix", "video-out-params/gamma",
}) do
    mp.observe_property(name, "native", changed)
end

-- A new mapping may have identical video properties. Display names only trigger
-- rediscovery. The unique PID match remains the sole source of window IDs.
local last = {}
local function mapping_changed(name, value)
    if type(value) == "table" then value = table.concat(value, "\0") end
    if last[name] == value then return end
    last[name] = value
    invalidate()
    changed()
end
mp.observe_property("display-names", "native", mapping_changed)
mp.observe_property("vo-configured", "native", mapping_changed)

local function reset()
    if not active then return end
    active = false
    invalidate()
    changed()
end

mp.register_event("start-file", reset)
mp.register_event("file-loaded", function()
    active = true
    waiting_for_vo = true
    changed()
end)
mp.register_event("playback-restart", function()
    if not active then return end
    waiting_for_vo = false
    -- Wake a failed lookup once without renewing its retry budget on every seek.
    if target and target.failures > 0 and not target.restarted and not running
        and target.hint == content() then
        target.restarted = true
        if retry then retry:kill() end
        send()
    else
        changed()
    end
end)
mp.add_hook("on_unload", 50, reset)
mp.register_event("end-file", reset)

local function close(clear)
    if closed then return end
    closed = true
    grace:kill()
    debounce:kill()
    invalidate()
    if running then mp.abort_async_command(running) end
    -- The script will no longer dispatch async replies.
    if clear and window and unique_window(mp.command_native(windows)) == window then
        mp.command_native(action(window, "auto"))
    end
end

mp.register_event("shutdown", function()
    -- mpv shuts scripts down before destroying the VO. Let the mapping expire
    -- with its PQ surface to avoid an intermediate HDR10 request on exit.
    close(active and not mp.get_property_native("playback-abort"))
end)

-- mpv 0.42 supports load-script but has no unload-script command.
-- Use script-message-to niri_dovi niri-dovi-unload to leave the player running.
mp.register_script_message("niri-dovi-unload", function()
    close(true)
    mp.keep_running = false
end)
