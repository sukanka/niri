You can communicate with the running niri instance over an IPC socket.
Check `niri msg --help` for available commands.

The `--json` flag prints the response in JSON, rather than formatted.
For example, `niri msg --json outputs`.

> [!TIP]
> If you're getting parsing errors from `niri msg` after upgrading niri, make sure that you've restarted niri itself.
> You might be trying to run a newer `niri msg` against an older `niri` compositor.

### Rendering Status

Use these read-only commands to inspect rendering diagnostics for mapped outputs (those present in niri's layout):

```sh
niri msg render-status
niri msg --json render-status
```

The response reports the composition render node, the DRM node driving the output, and whether composition would cross GPUs.
`vrr_enabled` reports VRR for the last successfully submitted DRM frame. `hdr_enabled` reports the committed connector state.
`cross_gpu_composition` describes the composition topology; it does not identify the GPU that produced a game's buffer or imply that a directly scanned-out frame was copied.

`last_frame` describes the most recent frame successfully submitted to DRM, including direct scanout and the actual submitted presentation mode (`VSync` or `Async`, which allows tearing), rather than a requested tearing hint.
It may precede a configuration change and need not have been presented yet.
`last_frame.mode` gives the DRM mode at that submission. Compare its width, height and `refresh_rate` in millihertz with `niri msg --json outputs`, which may already reflect a pending change.
Older versions omit the mode. A successful monitor power-off clears the frame until the next submission.
`scanout_failures` contains distinct failures observed for any render element, not just the main window; it is not an exhaustive explanation of composition, and an empty list does not prove direct scanout.
`last_frame`, `vrr_enabled` and `hdr_enabled` are `null` before the first successful submission and on nested or headless backends.
This is a status snapshot, not an FPS or latency measurement.

For [HDR outputs](./Configuration:-Outputs.md#checking-hdr-output), `hdr_details` can report two independent booleans.

- `linear_blending_requested` reflects the current config and is omitted when `hdr` isn't configured.
- `linear_blending_active` reports whether the GPU used linear blending on the last successfully submitted frame. It's omitted before the first submission and when that frame wasn't PQ.

The two can differ during a config change or after a fallback to PQ blending. A `false` value for `linear_blending_active` alone doesn't mean the GPU lacks FP16 support.
Similarly, `dither_requested` tracks the configuration and `dither_active` describes the final encode on the last submitted PQ frame. Dithering requires active linear blending and a 10-bit composition buffer.

For a committed [LLDV signal](./Configuration:-Outputs.md#low-latency-dolby-vision), `hdr_details.hdmi_link_mode` reports how niri requested the HDMI link.

- `explicit` means niri requested `hdmi_requested_format` and `hdmi_requested_bpc` through the NVIDIA connector properties.
- `automatic` means niri sent the Dolby Vision InfoFrame and left format and depth to the driver. Both request fields are `null`.

`hdr_details.hdmi_link_fallback_reason` can explain why an automatic request replaced an explicit one. It is omitted during a transition or when the reason is unknown.
The separate `fallback_reason` describes an HDR signal change, for example from LLDV to HDR10.
Neither mode measures the physical HDMI format or bit depth.

On a committed LLDV output, `hdr_details.dolby_vision_gamut_advertised` reports whether niri publishes validated display primaries to Wayland clients. This works in both blend spaces. The compositor applies a final gamut limit only with linear blending.

`hdr_details.fullscreen_hdr_input` describes the HDR surface selected in the active fullscreen window when it contributed to the last submitted PQ frame. It can come from a subsurface.
The fields `transfer`, `primaries`, `reference_luminance` and `peak_luminance` describe the input to niri after any player processing. Luminances are in cd/m². A null peak means no peak was used for tone mapping.
`tone_mapping` reports whether the compositor's color transform calls for tone mapping after adjusting for reference white. It says nothing about tone mapping inside the player or display.
Windowed playback, a locked session or an always-on HDR desktop without a fullscreen HDR surface can all leave this object absent. See [Checking Dolby Vision playback](./Development:-Developing-niri.md#checking-dolby-vision-playback).

With [automatic signal selection](./Configuration:-Outputs.md#automatic-signal-selection), `hdr_details.content_hint` records the applicable player hint on the last submitted frame. `auto` means that no override applied. `requested_signal` gives the resolved HDR transport.

Players can run `niri msg action set-window-hdr-content --id 42 dolby-vision` or send the equivalent request below.

```json
{ "Action": { "SetWindowHdrContent": { "id": 42, "content": "dolby-vision" } } }
```

Replace `42` with the mapped window ID from `niri msg --json windows`. Allowed hints are `auto` (clear), `sdr`, `hdr10` and `dolby-vision`.
The hint belongs to the window mapping and can be updated while the window is in the background. It expires on unmap. An expired ID returns an error so a player can locate its new window.
Only applications with access to the niri IPC socket can submit a hint. It conveys a content type and contains no RPU data.

Older JSON clients can ignore the new fields. When reading older replies, treat missing fields or a missing `hdr_details` object as unknown.

### Event Stream

<sup>Since: 0.1.9</sup>

While most niri IPC requests return a single response, the event stream request will make niri continuously stream events into the IPC connection until it is closed.
This is useful for implementing various bars and indicators that update as soon as something happens, without continuous polling.

The event stream IPC is designed to give you the complete current state up-front, then follow up with updates to that state.
This way, your state can never "desync" from niri, and you don't need to make any other IPC information requests.

Where reasonable, event stream state updates are atomic, though this is not always the case.
For example, a window may end up with a workspace id for a workspace that had already been removed.
This can happen if the corresponding workspaces-changed event arrives before the corresponding window-changed event.

To get a taste of the events, run `niri msg event-stream`.
Though, this is more of a debug function than anything.
You can get raw events from `niri msg --json event-stream`, or by connecting to the niri socket and requesting an event stream manually.

You can find the full list of events along with documentation [here](https://niri-wm.github.io/niri/niri_ipc/enum.Event.html).

### Programmatic Access

`niri msg --json` is a thin wrapper over writing and reading to a socket.
When implementing more complex scripts and modules, you're encouraged to access the socket directly.

Connect to the UNIX domain socket located at `$NIRI_SOCKET` in the filesystem.
Write your request encoded in JSON on a single line, followed by a newline character, or by flushing and shutting down the write end of the connection.
Read the reply as JSON, also on a single line.

You can use `socat` to test communicating with niri directly:

```sh
$ socat STDIO "$NIRI_SOCKET"
"FocusedWindow"
{"Ok":{"FocusedWindow":{"id":12,"title":"t socat STDIO /run/u ~","app_id":"Alacritty","workspace_id":6,"is_focused":true}}}
```

The reply is an `Ok` or an `Err` wrapping the same JSON object as you get from `niri msg --json`.

<sup>Since: next release</sup>
For more complex requests, you can pass `--print-request` to `niri msg` to see how the request should be formatted:

```sh
$ niri msg --print-request action focus-workspace 2
{"Action":{"FocusWorkspace":{"reference":{"Index":2}}}}
```

This is the format that you should use for communicating with the niri socket directly.
You can also use `niri msg raw-request` to send a raw JSON request without `socat`:

```sh
$ echo '{"Action":{"FocusWorkspace":{"reference":{"Id":8}}}}' | niri msg raw-request
"Handled"
```

You can find all available requests and response types in the [niri-ipc sub-crate documentation](https://niri-wm.github.io/niri/niri_ipc/).

### Backwards Compatibility

The JSON output *should* remain stable, as in:

- existing fields and enum variants should not be renamed
- non-optional existing fields should not be removed

However, new fields and enum variants will be added, so you should handle unknown fields or variants gracefully where reasonable.

The formatted/human-readable output (i.e. without `--json` flag) is **not** considered stable.
Please prefer the JSON output for scripts, since I reserve the right to make any changes to the human-readable output.

The `niri-ipc` sub-crate (like other niri sub-crates) is *not* API-stable in terms of the Rust semver; rather, it follows the version of niri itself.
In particular, new struct fields and enum variants will be added.
