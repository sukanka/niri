## Running a Local Build

The main way of testing niri during development is running it as a nested window. The second step is usually switching to a different TTY and running niri there.

Once a feature or fix is reasonably complete, you generally want to run a local build as your main compositor for proper testing. The easiest way to do that is to install niri normally (from a distro package for example), then overwrite the binary with `sudo cp ./target/release/niri /usr/bin/niri`. Do make sure that you know how to revert to a working version in case everything breaks though.

If you use an RPM-based distro, you can generate an RPM package for a local build with `cargo generate-rpm`.

## Logging Levels

Niri uses [`tracing`](https://lib.rs/crates/tracing) for logging. This is how logging levels are used:

- `error!`: programming errors and bugs that are recoverable. Things you'd normally use `unwrap()` for. However, when a Wayland compositor crashes, it brings down the entire session, so it's better to recover and log an `error!` whenever reasonable. If you see an `ERROR` in the niri log, that always indicates a *bug*.
- `warn!`: something bad but still *possible* happened. Informing the user that they did something wrong, or that their hardware did something weird, falls into this category. For example, config parsing errors should be indicated with a `warn!`.
- `info!`: the most important messages related to normal operation. Running niri with `RUST_LOG=niri=info` should not make the user want to disable logging altogether.
- `debug!`: less important messages related to normal operation. Running niri with `debug!` messages hidden should not negatively impact the UX.
- `trace!`: everything that can be useful for debugging but is otherwise too spammy or performance intensive. `trace!` messages are *compiled out* of release builds.

## Tests

We have some unit tests, most prominently for the layout code and for config parsing.

When adding new operations to the layout, add them to the `Op` enum at the bottom of `src/layout/mod.rs` (this will automatically include it in the randomized tests), and if applicable to the `every_op` arrays below.

When adding new config options, include them in the config parsing test.

### Running Tests

Make sure to run `cargo test --all` to run tests from sub-crates too.

Some tests are a bit too slow to run normally, like the randomized tests of the layout code, so they are normally skipped. Set the `RUN_SLOW_TESTS` variable to run them:

```
env RUN_SLOW_TESTS=1 cargo test --all
```

It also usually helps to run the randomized tests for a longer period, so that they can explore more inputs. You can control this with environment variables. This is how I usually run tests before pushing:

```
env RUN_SLOW_TESTS=1 PROPTEST_CASES=200000 PROPTEST_MAX_GLOBAL_REJECTS=200000 RUST_BACKTRACE=1 cargo test --release --all
```

### Shader Tests

`src/tests/shader_runtime.rs` runs niri's shaders on a real renderer: it creates a GLES renderer on a surfaceless EGL display and a Vulkan renderer on the first available device, then draws the render elements the compositor draws (borders, shadows, the animation shaders, blur and the background effects, the HDR texture shaders, whole scenes assembled by the layout) and fails on any renderer error.

This catches what compiling a shader cannot: uniforms that were renamed, retyped or never bound. For the GLES renderer the tests additionally check every draw against the linked program, and fail if the shader uses a uniform the draw did not set — GL leaves such a uniform at its previous value instead of reporting an error.

Some tests also read pixels back to check color conversions and HDR gradients across blend space changes.
You can run them with a software driver.

```
env LIBGL_ALWAYS_SOFTWARE=1 cargo test --lib shader_runtime
env VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json cargo test --lib shader_runtime
```

Without any usable driver, the tests print a message and pass. Set `NIRI_TEST_REQUIRE_GPU=1` to turn those skips into failures:

```
env NIRI_TEST_REQUIRE_GPU=1 cargo test --lib shader_runtime
```

### Checking Dolby Vision playback

Use `resources/dovi_probe.py` to inspect a local clip with `ffprobe` and optionally compare it with [niri's output status](./Configuration:-Outputs.md#checking-hdr-output).
Run these commands from the repository root.

```sh
python3 resources/dovi_probe.py clip.mkv
niri msg --json render-status | python3 resources/dovi_probe.py clip.mkv --render-status -
```

The probe accepts MP4, MOV, MKV, TS and HEVC files. For offline checks, pass `--ffprobe-json probe.json` and optionally `--render-status status.json`.
It reports the declared profile, base layer (BL), enhancement layer (EL) and RPU flags, color tags and sampled frame metadata.
It samples up to 32 frames per video stream by default. `--frames` accepts 0 to 256. A short sample can miss metadata.

#### Comparing mpv with niri

In mpv's statistics, **Video** can show color tags after video filters (`video-out-params`). The probe compares these with `video-params` and shows both if they differ.
**Display** describes the player's render target (`video-target-params`).
A Dolby Vision input can produce an RGB target with BT.2020 primaries and PQ transfer. The HDMI Dolby Vision InfoFrame is set separately by niri.
With `hdr mode="on"`, starting the video may leave the monitor's existing LLDV indicator unchanged.

For a live comparison, start a known clip fullscreen on the LLDV output. Using `target` from startup lets mpv adapt to the display's advertised capabilities from the first frame.
The example uses mpv 0.42. Check `mpv --list-options` for `target-colorspace-hint-mode` if you use an older build.
Keep the IPC socket in a private directory because anyone who can access it can control the player.

```sh
mpv --fullscreen --vo=gpu-next --target-colorspace-hint=yes \
    --target-colorspace-hint-mode=target \
    --input-ipc-server="$XDG_RUNTIME_DIR/niri-dv.sock" clip.mkv
```

While it plays, run this in another terminal or over SSH in the same session, keeping the player fullscreen and active on its output.

```sh
niri msg --json render-status | python3 resources/dovi_probe.py \
    --mpv-socket "$XDG_RUNTIME_DIR/niri-dv.sock" --render-status -
```

The probe reads the selected track's Dolby Vision profile and level, color parameters, hint mode and display names. The media path is optional with `--mpv-socket`.
A declared profile identifies the track. A `dolbyvision` input matrix describes mpv's current handling of the frames. Other matrices alone cannot establish how the player handled the RPU.
For a single matching `display-names` entry, the probe shows that niri output. If the name is unavailable, differs from niri's connector name or spans multiple outputs, it shows all outputs separately.
On the player's output, compare the PQ target with **Fullscreen Wayland input** and look for the committed `ll-dv` signal.
If the player reports an SDR target, check the player settings and Wayland color management even if the monitor shows a Dolby Vision badge.
A lower input peak can be intentional. For example, an input peak of 391 cd/m² at a reference white of 203 cd/m² becomes about 578 cd/m² at an output white of 300 cd/m². Niri can then skip further tone mapping.

Check the player logs to see whether the player applied the RPU metadata and which color description it sent to Wayland.
Profile 5 requires Dolby Vision color processing. Profile 8.1 has an HDR10-compatible base layer that can play without RPU processing.

For **Profile 7**, the EL flag can't distinguish a minimal enhancement layer (MEL) from a full enhancement layer (FEL).
Applying the RPU alone doesn't establish FEL reconstruction. Use a known FEL clip, verify that the player decodes and combines both layers, and compare the result with a reference.

A Dolby Vision badge on the TV or a committed `ll-dv` request can't verify player processing.
Measure the HDMI signal separately to confirm the wire format and bit depth.

#### Automatic signal selection with mpv

Enable [automatic signal selection](./Configuration:-Outputs.md#automatic-signal-selection) in niri. From this repository, start mpv with the optional script.

```sh
mpv --fullscreen --vo=gpu-next --target-colorspace-hint=yes \
    --target-colorspace-hint-mode=target --script=resources/niri-dovi.lua clip.mkv
```

Use a matching `niri` executable on `PATH` and run the player in a session with `NIRI_SOCKET` available.
The script requires a unique niri window with mpv's PID. It reads the input and filtered video parameters and sends a [window hint](./IPC.md#rendering-status) when the content type changes.
The script waits for playback to restart before using the new file's filtered parameters. With PQ on both sides, `video-out-params/colormatrix=dolbyvision` selects DV. A paired Profile 7 enhancement track can supply the RPU after decoding an HDR10 base layer. A filter that strips the metadata can leave PQ video with an ordinary HDR10 matrix.
The script waits 150 ms for updated parameters and coalesces brief gaps of up to 800 ms between clips. A player that retains the last frame may retain the hint until it unloads the file.
On exit the window disappears and niri drops its hint. To stop the script while keeping the player open, run `script-message-to niri_dovi niri-dovi-unload` in the mpv console.

Check `niri msg render-status` on the player's output. Compare the fullscreen player hint, Wayland transfer function, requested signal and committed signal. The hint describes the player's reported content and cannot verify RPU or enhancement-layer processing.

#### Read-only HDMI checks

`resources/hdmi_probe.py` checks one output without changing any settings. It needs the niri CLI, read access to the scanout DRM card and `modetest` from libdrm. `edid-decode` adds advertised capabilities when available.

```sh
python3 resources/hdmi_probe.py --output HDMI-A-1
python3 resources/hdmi_probe.py --output HDMI-A-1 --json
```

The probe follows the connector's `CRTC_ID` to check `ACTIVE` and `VRR_ENABLED` and compares the connector properties with niri's submitted signal.
LLDV requires BT.2020 RGB, a 27-byte Dolby VSIF with both signal bits set and cleared HDR10 metadata. HDR10 requires static PQ metadata with a cleared VSIF. SDR clears both blobs.
Exit code 0 means the signalling checks passed, 1 means a mismatch and 2 means the state was unverified or the probe failed. These checks cannot certify Dolby Vision or measure a cable.

On supported NVIDIA drivers the probe matches the DRM EDID to a display and active mode in `/proc/driver/nvidia-modeset/{dpys,heads}`. It requires an unambiguous match on a single NVIDIA GPU.
Some 4K 240 Hz modes use two matching half-width heads. The probe verifies the pair before reporting the combined mode.
The driver can report bpc, chroma subsampling, FRL and DSC. A 4:4:4 readout alone leaves RGB versus YCbCr unknown. The NVKMS `vrr mode` string is independent of DRM `VRR_ENABLED`.
On AMD, current bpc requires readable per-CRTC debugfs state. Unavailable readouts stay unknown.

For LLDV, `dv_444_check` compares the 4:4:4 depth in the Dolby Vision v2 EDID block with the active link when both are available. A monitor can advertise 12 bpc while the driver reports 10 bpc. In that case `check.status` can be `ok` for DRM signalling and `dv_444_check.status` will be `mismatch`. A matching depth alone cannot establish RGB encoding, source precision or Dolby Vision compliance.

#### Checking repeated transitions

`resources/hdr_matrix.py` samples one 3840×2160 output. It never switches modes. Start a recording and change the mode, VRR or content during the capture.

```sh
python3 resources/hdr_matrix.py --output HDMI-A-1 --readback --capture \
    --samples 120 --interval 0.5 > run.json
python3 resources/hdr_matrix.py --output HDMI-A-1 --readback --evaluate run.json \
    --sequence 119.88/on/ll-dv 240/on/ll-dv 119.88/on/ll-dv
```

For `--sequence all`, the order is 59.94, 119.88 and 240 Hz, each with VRR off then on, each combination cycling through SDR, HDR10 and LLDV. Use `--cycles 2` to check two rounds.
A stable step needs two consecutive consistent samples in one recording. Multiple files passed to `--evaluate` are checked in order, with no assumptions about transitions during gaps.
`--readback` includes DRM and driver checks. For older compositors without `last_frame.mode`, this also provides independent confirmation of the output mode.
With `--sequence`, exit code 0 means all expected steps passed, 1 indicates an unverified step, signal fallback or mismatch, and 2 indicates invalid input or a sampling failure.
The separate DV 4:4:4 depth summary leaves the signalling exit code unchanged. Older recordings without the Dolby Vision EDID fields count as unverified for depth.

### Visual Tests

The `niri-visual-tests` sub-crate is a GTK application that runs hard-coded test cases so that you can visually check that they look right. It uses mock windows with the real layout and rendering code. It is especially helpful when working on animations.

## Profiling

We have integration with the [Tracy](https://github.com/wolfpld/tracy) profiler which you can enable by building niri with a feature flag:

```
cargo build --release --features=profile-with-tracy-ondemand
```

Before starting Tracy-integrated niri, run the following commands to give Tracy access to CPU scheduling and context switches (can be very useful for diagnosing slowdowns):

```
sudo mount -o remount,gid=$(id -g),mode=750 /sys/kernel/tracing; echo -1 | sudo tee /proc/sys/kernel/perf_event_paranoid
```

Then you can open Tracy (you will need the latest stable release) and attach to a running niri instance to collect profiling data. Profiling data is collected "on demand"—that is, only when Tracy is connected. You can run a niri build like this as your main compositor if you'd like.

> [!NOTE]
> If you need to profile niri startup or the niri CLI, you can opt for "always on" profiling instead, using this feature flag:
>
> ```
> cargo build --release --features=profile-with-tracy
> ```
>
> When compiled this way, niri will **always** collect profiling data, so you can't run a build like this as your main compositor.

To make a niri function show up in Tracy, instrument it like this:

```rust
pub fn some_function() {
    let _span = tracy_client::span!("some_function");

    // Code of the function.
}
```

You can also enable Rust memory allocation profiling with `--features=profile-with-tracy-allocations`.
