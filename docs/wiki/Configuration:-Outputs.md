### Overview

By default, niri will attempt to turn on all connected monitors using their preferred modes.
You can disable or adjust this with `output` sections.

Here's what it looks like with all properties written out:

```kdl
output "eDP-1" {
    // off
    mode "1920x1080@120.030"
    scale 2.0
    transform "90"
    position x=1280 y=0
    variable-refresh-rate // on-demand=true
    allow-tearing "fullscreen"
    focus-at-startup
    backdrop-color "#001100"
    // max-bpc 8
    // hdr

    hot-corners {
        // off
        top-left
        // top-right
        // bottom-left
        // bottom-right
    }

    layout {
        // ...layout settings for eDP-1...
    }

    // Custom modes. Caution: may damage your display.
    // mode custom=true "1920x1080@100"
    // modeline 173.00  1920 2048 2248 2576  1080 1083 1088 1120 "-hsync" "+vsync"
}

output "HDMI-A-1" {
    // ...settings for HDMI-A-1...
}

output "Some Company CoolMonitor 1234" {
    // ...settings for CoolMonitor...
}
```

Outputs are matched by connector name (i.e. `eDP-1`, `HDMI-A-1`), or by monitor manufacturer, model, and serial, separated by a single space each.
You can find all of these by running `niri msg outputs`.

Usually, the built-in monitor in laptops will be called `eDP-1`.

<sup>Since: 0.1.6</sup> The output name is case-insensitive.

<sup>Since: 0.1.9</sup> Outputs can be matched by manufacturer, model, and serial.
Before, they could be matched only by the connector name.

### `off`

This flag turns off that output entirely.

```kdl
// Turn off that monitor.
output "HDMI-A-1" {
    off
}
```

### `mode`

Set the monitor resolution and refresh rate.

The format is `<width>x<height>` or `<width>x<height>@<refresh rate>`.
If the refresh rate is omitted, niri will pick the highest refresh rate for the resolution.

If the mode is omitted altogether or doesn't work, niri will try to pick one automatically.

Run `niri msg outputs` while inside a niri instance to list all outputs and their modes.
The refresh rate that you set here must match *exactly*, down to the three decimal digits, to what you see in `niri msg outputs`.

```kdl
// Set a high refresh rate for this monitor.
// High refresh rate monitors tend to use 60 Hz as their preferred mode,
// requiring a manual mode setting.
output "HDMI-A-1" {
    mode "2560x1440@143.912"
}

// Use a lower resolution on the built-in laptop monitor
// (for example, for testing purposes).
output "eDP-1" {
    mode "1280x720"
}
```

#### `mode custom=true`

<sup>Since: 25.11</sup>

You can configure a custom mode (not offered by the monitor) by setting `custom=true`.
In this case, the refresh rate is mandatory.

Custom modes are not guaranteed to work.
Niri is asking the monitor to run in a mode that is not supported by the manufacturer.
Use at your own risk.

> [!CAUTION]
> Custom modes may damage your monitor, especially if it's a CRT.
> Follow the maximum supported limits in your monitor's instructions.

```kdl
// Use a custom mode for this display.
output "HDMI-A-1" {
    mode custom=true "2560x1440@143.912"
}
```

### `modeline`

<sup>Since: 25.11</sup>

Directly configures the monitor's mode via a modeline, overriding any configured `mode`.
The modeline can be calculated via utilities such as [cvt](https://man.archlinux.org/man/cvt.1.en) or [gtf](https://man.archlinux.org/man/gtf.1.en).

Modelines are not guaranteed to work.
Niri is asking the monitor to run in a mode not supported by the manufacturer.
Use at your own risk.

> [!CAUTION]
> Out of spec modelines may damage your monitor, especially if it's a CRT.
> Follow the maximum supported limits in your monitor's instructions.

```kdl
// Use a modeline for this display.
output "eDP-3" {
    modeline 173.00  1920 2048 2248 2576  1080 1083 1088 1120 "-hsync" "+vsync"
}
```

### `scale`

Set the scale of the monitor.

<sup>Since: 0.1.6</sup> If scale is unset, niri will guess an appropriate scale based on the physical dimensions and the resolution of the monitor.

<sup>Since: 0.1.7</sup> You can use fractional scale values, for example `scale 1.5` for 150% scale.

<sup>Since: 0.1.7</sup> Dot is no longer needed for integer scale, for example you can write `scale 2` instead of `scale 2.0`.

<sup>Since: 0.1.7</sup> Scale below 0 and above 10 will now fail during config parsing. Scale was previously clamped to these values anyway.

```kdl
output "eDP-1" {
    scale 2.0
}
```

### `transform`

Rotate the output counter-clockwise.

Valid values are: `"normal"`, `"90"`, `"180"`, `"270"`, `"flipped"`, `"flipped-90"`, `"flipped-180"` and `"flipped-270"`.
Values with `flipped` additionally flip the output.

```kdl
output "HDMI-A-1" {
    transform "90"
}
```

### `position`

Set the position of the output in the global coordinate space.

This affects directional monitor actions like `focus-monitor-left`, and cursor movement.
The cursor can only move between directly adjacent outputs.

> [!NOTE]
> Output scale and rotation has to be taken into account for positioning: outputs are sized in logical, or scaled, pixels.
> For example, a 3840×2160 output with scale 2.0 will have a logical size of 1920×1080, so to put another output directly adjacent to it on the right, set its x to 1920.
> If the position is unset or results in an overlap, the output is instead placed automatically.

```kdl
output "HDMI-A-1" {
    position x=1280 y=0
}
```

#### Automatic Positioning

Niri repositions outputs from scratch every time the output configuration changes (which includes monitors disconnecting and connecting).
The following algorithm is used for positioning outputs.

1. Collect all connected monitors and their logical sizes.
1. Sort them by their name. This makes it so the automatic positioning does not depend on the order the monitors are connected. This is important because the connection order is non-deterministic at compositor startup.
1. Try to place every output with explicitly configured `position`, in order. If the output overlaps previously placed outputs, place it to the right of all previously placed outputs. In this case, niri will also print a warning.
1. Place every output without explicitly configured `position` by putting it to the right of all previously placed outputs.

### `variable-refresh-rate`

<sup>Since: 0.1.5</sup>

This flag enables variable refresh rate (VRR, also known as adaptive sync, FreeSync, or G-Sync), if the output supports it.

You can check whether an output supports VRR in `niri msg outputs`.

While the session is locked, niri temporarily disables VRR and uses fixed-refresh, VSync presentation.
This avoids refresh-rate fluctuations on lock screens that update infrequently.
Unlocking restores the configured VRR policy, including on-demand mode.

> [!NOTE]
> Some drivers have various issues with VRR.
>
> If the cursor moves at a low framerate with VRR, try setting the [`disable-cursor-plane` debug flag](./Configuration:-Debug-Options.md#disable-cursor-plane) and reconnecting the monitor.
>
> If a monitor is not detected as VRR-capable when it should, sometimes unplugging a different monitor fixes it.
>
> Some monitors will continuously modeset (flash black) with VRR enabled; I'm not sure if there's a way to fix it.

```kdl
output "HDMI-A-1" {
    variable-refresh-rate
}
```

<sup>Since: 0.1.9</sup> You can also set the `on-demand=true` property, which will only enable VRR when this output shows a window matching the `variable-refresh-rate` window rule.
This is helpful to avoid various issues with VRR, since it can be disabled most of the time, and only enabled for specific windows, like games or video players.

```kdl
output "HDMI-A-1" {
    variable-refresh-rate on-demand=true
}
```

### `allow-tearing`

<sup>Since: next release</sup>

Controls which windows are allowed to present with screen tearing (an immediate, non-vblank-synced
page flip) on this output.

This setting only *gates* tearing, it never requests it. A window still has to ask for a tearing
presentation before anything tears, either by using the tearing-control protocol (most games and
emulators do this, sometimes behind a "disable vsync" option), or by matching an
[`allow-tearing` window rule](./Configuration:-Window-Rules.md#allow-tearing). What this setting
decides is whose requests niri will honor.

Lock screens always use VSync, regardless of desktop window requests or the `force-tearing` debug option.

| Value | Behavior |
| --- | --- |
| `"fullscreen"` (default) | Honor tearing requests from the focused fullscreen window only. |
| `true` / `"yes"` / `"always"` | Honor tearing requests from any window visible on the output. |
| `false` / `"no"` / `"never"` | Never tear on this output. |

The default is `"fullscreen"` because a tearing page flip updates the *whole* output, not just the
window that asked for it. A tearing request from a window that doesn't cover the output — or that
you aren't looking at — would tear your bar, your other tiles, and any animation running at the
time. Restricting it to the focused fullscreen window gives games the latency benefit exactly where
it's visible, and keeps the rest of the desktop tear-free.

```kdl
// Default: only a focused fullscreen game tears.
output "DP-1" {
    allow-tearing "fullscreen"
}

// Honor every tearing request on this output, fullscreen or not.
output "DP-2" {
    allow-tearing true
}

// Never tear here, no matter what a window asks for.
output "eDP-1" {
    allow-tearing false
}
```

Note that the [`force-tearing` debug flag](./Configuration:-Debug-Options.md#force-tearing) bypasses
this setting entirely, as it bypasses the window-side check too.

### `focus-at-startup`

<sup>Since: 25.05</sup>

Focus this output by default when niri starts.

If multiple outputs with `focus-at-startup` are connected, they are prioritized in the order that they appear in the config.

When none of the connected outputs are explicitly `focus-at-startup`, niri will focus the first one sorted by name (same output sorting as used elsewhere in niri).

```kdl
// Focus HDMI-A-1 by default.
output "HDMI-A-1" {
    focus-at-startup
}

// ...if HDMI-A-1 wasn't connected, focus DP-2 instead.
output "DP-2" {
    focus-at-startup
}
```

### `background-color`

<sup>Since: 0.1.8</sup>

Set the background color that niri draws for workspaces on this output.
This is visible when you're not using any background tools like swaybg.

<sup>Until: 25.05</sup> The alpha channel for this color will be ignored.

<sup>Since: 25.11</sup> This setting is deprecated, set `background-color` in the [output `layout {}` block](#layout-config-overrides) instead.

```kdl
output "HDMI-A-1" {
    background-color "#003300"
}
```

### `backdrop-color`

<sup>Since: 25.05</sup>

Set the backdrop color that niri draws for this output.
This is visible between workspaces or in the overview.

The alpha channel for this color will be ignored.

```kdl
output "HDMI-A-1" {
    backdrop-color "#001100"
}
```

### `max-bpc`

<sup>Since: next release</sup>

Set the maximum bits per channel for a connector that exposes the DRM `max bpc` property.
Valid values are `6`, `8`, `10`, `12`, `14`, `16`.
Usually you can leave this unset. Lowering the limit may help if a display mode needs too much bandwidth.

With [`hdr`](#hdr) configured, niri requests a limit of at least 10, even while the output is in SDR.
Niri clamps the limit to the connector's supported range.
The driver can use fewer bits. Setting `max-bpc 12` neither selects a 12-bit framebuffer nor forces a 12-bit HDMI link.

```kdl
// Limit the link to 8 bits per channel on an SDR output.
output "HDMI-A-1" {
    max-bpc 8
}
```

### `hdr`

<sup>Since: next release</sup>

> [!CAUTION]
> HDR output is experimental and requires the TTY backend.
> The display must advertise PQ in its EDID and the driver must expose `Colorspace` with `BT2020_RGB` and `HDR_OUTPUT_METADATA`.

Add `hdr` to enable HDR on an output. Use `niri msg outputs` to find its name.

```kdl
output "eDP-1" {
    hdr mode="auto"
}

output "DP-1" {
    hdr mode="on" {
        reference-luminance 203
        linear-blending true
    }
}
```

- `hdr mode="auto"` (or just `hdr`) keeps the desktop in SDR.
  Niri tells the active fullscreen window to prefer HDR and switches the output to HDR only while that window supplies HDR content.
  A surface or subsurface tagged with PQ, HLG or extended linear light can trigger the switch. Fullscreen alone won't do it.
  The display may briefly go blank when entering or leaving HDR.
- `hdr mode="on"` requests HDR continuously and tells applications to prefer HDR from the start.
  Use it for windowed HDR or games that only check for HDR support at startup.

Niri always advertises `wp-color-management-v1`. Without `hdr`, it tells applications to prefer SDR.
Reloading the config updates these preferences. A preference can change before the driver accepts a new signal.

Both modes use PQ and BT.2020 for HDR output. Niri converts SDR and HDR content to the output color space and tone maps it as needed.
Niri accepts BT.2100 HLG input through `wp-color-management-v1`. It always composites HLG surfaces and converts them to PQ for HDR output.

On supported outputs configured with `hdr`, niri tries 10-bit composition buffers and falls back to 8-bit if necessary.
The default `signal "hdr10"` sends static HDR10 metadata.
In `auto` mode, niri takes this metadata from the content that triggered HDR, limits it to the display's capabilities and keeps it until HDR ends.
In `on` mode, the metadata describes the display and stays the same as windows come and go.

#### `linear-blending`

By default, `linear-blending` is `false` and niri blends HDR frames in PQ.
Set `linear-blending true` inside `hdr` to blend the scene and its effects in linear BT.2020 on an FP16 buffer (RGBA16F).
A value of 1.0 represents 100 nits (100 cd/m²). Niri encodes the result to PQ once, after blending.
If the buffer is unavailable, niri logs a warning and uses PQ blending.
If rendering fails, niri discards the incomplete frame and redraws in PQ.

`dither true` inside `hdr` enables ordered dithering when this linear pass encodes a 10-bit output. It defaults to `false`.
The 8×8 pattern stays fixed on the screen and uses the same threshold for all channels. This reduces banding without adding temporal noise.
It has no effect with PQ blending, on an 8-bit framebuffer, or on screenshots and screencasts.

Normally, HDR10 allows direct scanout when the hardware can apply the required color transform.
Linear blending and [LLDV](#low-latency-dolby-vision) each force composition of the whole frame, including the cursor.
While either is active, niri disables direct scanout, overlay and cursor planes, and [`scanout-post-blend-encode`](./Configuration:-Debug-Options.md#scanout-post-blend-encode).

#### Low-latency Dolby Vision

Use the `signal` child to request experimental low-latency Dolby Vision (LLDV) signalling on HDMI.

```kdl
output "HDMI-A-1" {
    hdr mode="on" {
        signal "ll-dv"
        linear-blending true
    }
}
```

`linear-blending` is optional for LLDV. To check the example in a standalone `hdr.kdl`, run `niri validate -c hdr.kdl`.
This checks the config without testing the HDMI connection.

In addition to the [HDR requirements](#hdr), LLDV needs all of the following.

- An HDMI-A connection to a display whose Dolby Vision v2 EDID block advertises HDMI low latency and 10-bit or 12-bit RGB 4:4:4.
- A 10-bit composition framebuffer, even for a 12-bit link request.
- The `NV_HDMI_VSIF_METADATA` connector property, which carries a vendor-specific InfoFrame (VSIF) in place of HDR10 metadata.

If a requirement is missing, niri tries HDR10. Otherwise it requests RGB 4:4:4 at 10 bpc when advertised, or 12 bpc on a display that only advertises 12-bit 4:4:4.
Niri uses `NV_CONNECTOR_COLOR_FORMAT` and `NV_CONNECTOR_OUTPUT_BPC` for this explicit request.
If either property is unavailable or DRM rejects the request, niri retries LLDV with the same Dolby Vision InfoFrame and leaves the HDMI format and depth to the driver.
The driver settings may differ from what the display advertises for Dolby Vision.
If this attempt also fails, niri tries HDR10. If HDR10 fails too, the last accepted state remains in effect.

The separate [`max-bpc`](#max-bpc) limit is optional. When present, niri raises it as needed for both LLDV attempts, provided the connector's range allows the requested depth.
Switching back to HDR10 or SDR clears the Dolby Vision InfoFrame and restores the original HDMI format and depth settings.
Changing only `signal` preserves the Wayland output and its layer surfaces.

Niri remembers rejected settings separately for fixed refresh and VRR. This allows one state to use an explicit link while the other uses automatic settings.
Changing the display mode, `hdr` or `max-bpc`, reactivating a session, or waking a successfully powered-off monitor allows a fresh attempt.
A busy device or a VT switch defers the current attempt.

Once an LLDV frame is committed, niri advertises the display's Dolby Vision target primaries to Wayland clients in both PQ and [linear blending](#linear-blending) modes.
A player can then map colors to the display's gamut inside the BT.2020 container.
Switching to HDR10 or SDR clears this target. Missing or invalid primaries, including a gamut that excludes the D65 white point, leave LLDV available without a custom gamut.

With linear blending, niri also limits the composited scene to that gamut and peak just before PQ encoding.
It leaves colors inside the target unchanged and moves colors outside it toward gray at the same luminance.
PQ blending skips this final step.

The player must decode the video, apply any Dolby Vision processing and describe the resulting pixels to niri.
Niri neither processes nor forwards RPU metadata and doesn't decode enhancement layers.
See [Checking Dolby Vision playback](./Development:-Developing-niri.md#checking-dolby-vision-playback).

#### Automatic signal selection

Use `signal "auto"` with a [player that sends content hints](./Development:-Developing-niri.md#automatic-signal-selection-with-mpv) to switch between SDR, HDR10 and LLDV on one output.

```kdl
output "HDMI-A-1" {
    hdr mode="auto" {
        signal "auto"
        linear-blending true
        dither true
    }
}
```

`mode` controls when HDR is active. `signal` selects the transport while HDR is active.
Niri requests LLDV only when the active fullscreen window supplies both a Dolby Vision hint and a mapped PQ surface, possibly on a subsurface. The normal capability checks and [fallback sequence](#low-latency-dolby-vision) still apply.
Other HDR content, including unhinted PQ, uses HDR10. A hint alone cannot turn SDR pixels into HDR.

In `mode="auto"`, an SDR hint keeps the output in SDR even when the player initially converted that video to PQ. The player receives an SDR preference.
In `mode="on"`, HDR stays enabled and the baseline signal is HDR10. Leaving fullscreen, locking the session or removing the window ends the automatic LLDV selection.
Fixed `signal "hdr10"` and `signal "ll-dv"` settings ignore player hints.

#### Luminance

`reference-luminance` sets the brightness of SDR white in HDR. It defaults to 203 cd/m² (BT.2408).
Raise it if the SDR desktop looks too dim.

For HDR10, niri uses the luminance values from the static HDR block in the display's EDID. A missing peak defaults to 500 cd/m².
For LLDV, niri uses the Dolby Vision target minimum and peak if both are valid.
If either is invalid or the output falls back to HDR10, niri uses the static HDR values again.

Set `peak-luminance` inside `hdr` to override the peak for either signal, for example `peak-luminance 800` for an 800 cd/m² TV.
The override takes precedence over both EDID blocks. Niri uses the resulting peak for tone mapping and caps the frame-average luminance at that peak.
The Wayland output description follows the last successfully committed frame, even if a later change fails.

#### Checking HDR output

```sh
niri msg render-status
niri msg --json render-status
```

Compare **Requested HDR signal** with **Committed HDR signal**. For example, a request for LLDV can result in HDR10.
Check **HDR fallback** for the reason when available. In `auto` mode, SDR is expected until a fullscreen window supplies HDR content.

For the [HDMI example](#low-latency-dolby-vision), check that the committed signal is **LLDV (experimental)** and both GPU linear blending lines say **yes**.
**Dolby Vision target gamut advertised** reports whether valid EDID primaries are available to clients.
**Committed HDMI request** shows the requested RGB format and depth or `automatic` if niri left both to the driver.
**HDMI link fallback** explains a rejected explicit request when the signal stayed in LLDV.

In mpv, **Display** can show RGB with BT.2020 and PQ while niri is sending LLDV signalling.
Check **Video** for the player input and **Fullscreen Wayland HDR input** for the color description received by niri.
With `mode="on"`, the desktop can already be in LLDV before playback starts.

In JSON, `hdr_enabled` reports the current DRM state. `hdr_signal` is `hdr10` or `ll-dv` and is omitted for SDR or an unknown signal.
When available, `hdr_details` includes the following fields.

| Fields                                               | What to check                                                 |
| ---------------------------------------------------- | ------------------------------------------------------------- |
| `requested_signal`, `fallback_reason`                | Selected HDR transport and reason for a signal fallback       |
| `content_hint`                                       | Player hint resolved for the last frame in automatic mode     |
| `linear_blending_requested`                          | Whether the current HDR config requests linear blending       |
| `linear_blending_active`                             | Whether the submitted PQ frame used linear blending           |
| `dither_requested`, `dither_active`                  | Configured and submitted 10-bit PQ dithering                  |
| `framebuffer_format`                                 | The compositor's buffer format, independent of direct scanout |
| `reference_luminance`, `target_peak_luminance`       | The committed SDR white and tone mapping target in cd/m²      |
| `edid_peak_luminance`, `dolby_vision_peak_luminance` | The peaks advertised by the two EDID blocks                   |
| `hdmi_requested_format`, `hdmi_requested_bpc`        | The exact HDMI request accepted by DRM                        |
| `hdmi_link_mode`                                     | `explicit` or `automatic` for a committed LLDV signal         |
| `hdmi_link_fallback_reason`                          | Why an explicit request led to automatic LLDV                 |
| `dolby_vision_gamut_advertised`                      | Whether clients receive the validated DV target gamut         |
| `fullscreen_hdr_input`                               | Fullscreen input color tags and compositor tone mapping       |

In `automatic` mode, `hdmi_requested_format` and `hdmi_requested_bpc` are `null`.
The actual HDMI wire format and bit depth remain unknown in both modes. See [Rendering Status](./IPC.md#rendering-status) for per-frame diagnostics.

Screenshots and screencasts default to SDR with tone mapping.
For HDR capture, see [`screenshot-screen-hdr`](./Configuration:-Key-Bindings.md#screenshot-screen-hdr) and [HDR screencasts](./Screencasting.md#hdr-screencasts).

### `hot-corners`

<sup>Since: 25.11</sup>

Customize the hot corners for this output.
By default, hot corners [in the gestures settings](./Configuration:-Gestures.md#hot-corners) are used for all outputs.

Hot corners toggle the overview when you put your mouse at the very corner of a monitor.

`off` will disable the hot corners on this output, and writing specific corners will enable only those hot corners on this output.

```kdl
// Enable the bottom-left and bottom-right hot corners on HDMI-A-1.
output "HDMI-A-1" {
    hot-corners {
        bottom-left
        bottom-right
    }
}

// Disable the hot corners on DP-2.
output "DP-2" {
    hot-corners {
        off
    }
}
```

### Layout config overrides

<sup>Since: 25.11</sup>

You can customize layout settings for an output with a `layout {}` block:

```kdl
output "SomeCompany VerticalMonitor 1234" {
    transform "90"

    // Layout config overrides just for this output.
    layout {
        default-column-width { proportion 1.0; }

        // ...any other setting.
    }
}

output "SomeCompany UltrawideMonitor 1234" {
    // Narrower proportions and more presets for an ultrawide.
    layout {
        default-column-width { proportion 0.25; }

        preset-column-widths {
            proportion 0.2
            proportion 0.25
            proportion 0.5
            proportion 0.75
            proportion 0.8
        }
    }
}
```

It accepts all the same options as [the top-level `layout {}` block](./Configuration:-Layout.md).

In order to unset a flag, write it with `false`, e.g.:

```kdl
layout {
    // Enabled globally.
    always-center-single-column
}

output "eDP-1" {
    layout {
        // Unset on this output.
        always-center-single-column false
    }
}
```
