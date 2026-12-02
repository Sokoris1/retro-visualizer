# AGENTS.md

Windows-focused retro audio visualizer: Tkinter UI, moderngl/GLSL GPU rendering (OpenGL 3.3), ffmpeg export. UI labels, choice values, comments and README are Russian — keep them Russian. Choice strings are compared by exact equality in `gpu.py`, so never reword `opts`, presets or saved values without updating every comparison.

## Run and verify

- GUI starts only with zero arguments: `python visualizer.py` (needs a display and OpenGL 3.3).
- Setup: `pip install -r requirements.txt`; `start.bat` checks/installs missing packages and launches.
- `pygame-ce` enables preview audio. Exported audio (when enabled) is muxed by ffmpeg from the source file.
- Any argument, even `--help`, bypasses the GUI and calls `gpu.main_cli`: `--preset`, `--config`, `--audio`, `--start`, `--len`, `--res`, `--out`, `--png <seconds>`.
- Frame smoke test (uses the built-in demo beat, no audio): `python visualizer.py --png 0 --out frame.png`
- Clip render: `python visualizer.py --preset "Analog horror: VHS" --audio input.mp4 --start 10 --len 5 --out out.mp4`
- There are no tests, linter or CI. For renderer changes render a PNG and a short clip and inspect them; for syntax, run `python -m py_compile core.py gpu.py visualizer.py`.

## Layout

- `core.py` — `P()` builds the global `SPEC` registry; `DEFAULTS`, `SPEC_BY_KEY` and `RENDER_KEYS` derive from it. Also presets, audio analysis (`AudioFeatures`), keyframe interpolation (`eval_keys`), palettes, meshes and resolution helpers.
- `gpu.py` — GLSL shaders at the top, `GPURenderer` frame pipeline, `VideoJob` ffmpeg pipe, `render_png`, `main_cli`.
- `visualizer.py` — Tkinter `App`; widgets are generated from `SPEC`. `tick()` renders preview frames; `VideoJob.step(0.05)` is pumped from the UI thread, while ffmpeg encoding runs in its own thread.
- `theme.py` — palette, fonts and ttk/tk styles for the «Пульт вещания» theme, plus the Windows dark title bar.
- UI groups are `GroupCard` objects; `make_control()` registers every control's widgets in `param_widgets`, and `_apply_search()` filters them across tabs with `grid`/`grid_remove`. Keep that mapping when adding custom controls.
- The transport timeline is `Timeline`: waveform + clip + beat ticks + key lane. Wheel/zoom changes `view_start/view_end` in seconds; key drag edits relative key times and commits through `_commit_snapshot()`.

## Changing parameters

- Register new knobs with `P(key, ...)` in `core.py` under the right tab/group. The UI, defaults and keyframe scopes are automatic. Implement the key in `gpu.py`; drawing code often indexes `p["key"]` directly, so an unregistered key can raise `KeyError`.
- Never rename existing keys or choice values: saved JSON, presets and keyframes reference them. Text layer 1 uses legacy `text_*` names; layers 2–3 use `t2_*`/`t3_*` via `C.TK()`.
- `render`-tab keys are not keyframeable (`RENDER_KEYS`) and are preserved across preset loads by `preset_params`.
- Keyframes live in the special `keyframes` dict with times relative to `clip_start`; `GPURenderer.render()` applies `C.eval_keys()` itself, so new drawing code should not pre-apply keys. Numbers and colors interpolate; bools and choices step.
- `random_params` deliberately preserves render keys, text values and file paths; keep that behavior when extending it.
- `App` caches panel values in `_panel_params`: `_changed()` updates one key, `apply_params()` refreshes all once. Undo history stores `{params, keys, ease, anim}`; use `_schedule_snapshot()` for slider edits and `_commit_snapshot()` for discrete actions such as key add/delete.
- With keyframes, paused preview may intentionally show unsaved panel edits while playback/export follows the keys (`key_edit_dirty`); this mismatch is by design.

## Rendering notes

- Pixelation is intentional: scene passes render at roughly `min(ref_w / pixel_size, out_w)`, then the final pass upscales and applies VHS/CRT at output resolution. Don't raise internal resolution to “fix” softness.
- `GPURenderer(preview=True)` is for the window only: it shows a checkerboard for transparency and decodes concert video at 640 px / 30 fps. Use `render_png` or `VideoJob` for final-quality checks.
- Randomness is seeded from `seed` plus frame/time. The same params, seed, time and frame index should reproduce a frame.
- `_set()` and `_write()` silently ignore uniform names missing from a shader. Renamed or typo'd uniforms compile but do nothing; verify visually.
- PIL-rendered text and ticker images are cached by explicit key tuples in `_text_tile`/`_ticker`. A new tile-rendered style input must be added to the relevant key or it won't update.
- `C.parse_res()` is the picture size; `C.canvas_res()` is the file size (they differ for the 4:3-in-16:9 preset). Use the matching one in encode/PNG code.
- ffmpeg is resolved from `imageio_ffmpeg.get_ffmpeg_exe()`; system ffmpeg is only a fallback.

## Debugging

- GUI startup/rendering errors go to `log.txt` in the repo root, truncated on each launch, including Python/OpenGL versions and tracebacks. Headless errors go to stderr.
- `README.md` is the Russian user manual; update it when adding user-visible features or presets.
