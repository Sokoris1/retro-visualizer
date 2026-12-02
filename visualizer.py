# -*- coding: utf-8 -*-
"""
Ретро-визуализатор: окно с крутилками для коротких аудиореактивных фрагментов
в духе 8-bit, analog horror и low poly. Картинка считается на видеокарте (gpu.py),
окно — обычный tkinter. Запуск: python visualizer.py   (без окна: python visualizer.py --help)
"""
import os
import sys
import json
import copy
import time
import threading
import traceback
import platform
import faulthandler

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core as C          # noqa: E402

if len(sys.argv) > 1:     # режим без окна
    import gpu as G
    G.main_cli(sys.argv[1:])
    sys.exit(0)

# --- журнал запуска: всё пишется в консоль и в log.txt рядом с программой
LOG_PATH = os.path.join(HERE, "log.txt")
try:
    LOG = open(LOG_PATH, "w", encoding="utf-8", buffering=1)
    faulthandler.enable(LOG, all_threads=True)
except OSError:
    LOG = None


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    try:
        print(line, flush=True)
    except Exception:
        pass
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()


def _excepthook(et, ev, tb):
    log("ОШИБКА:\n" + "".join(traceback.format_exception(et, ev, tb)))


sys.excepthook = _excepthook
log(f"Старт. Python {platform.python_version()}, {platform.platform()}")

from PIL import Image, ImageTk   # noqa: E402
import tkinter as tk             # noqa: E402
from tkinter import ttk, filedialog, messagebox, colorchooser   # noqa: E402
import gpu as G                  # noqa: E402
import theme as T                # noqa: E402

# --- проигрывание звука в превью (если pygame не установлен — превью будет без звука)
try:
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame
    pygame.mixer.pre_init(C.SR, -16, 2, 1024)
    pygame.mixer.init()
    MIXER = pygame.mixer.get_init()
except Exception as _ex:
    pygame = None
    MIXER = None
    log("Звук в превью недоступен: " + str(_ex))
log(f"Звук для превью: {MIXER}")

PREVIEW_BOX = (640, 360)      # минимальный размер превью; в развёрнутом окне оно растягивается
PANEL_W = 440                 # ширина панели настроек; на больших экранах увеличивается в main()


class ScrollFrame(ttk.Frame):
    """Прокручиваемая колонка для вкладки с параметрами."""

    def __init__(self, parent):
        super().__init__(parent, style="Panel.TFrame")
        self.canvas = tk.Canvas(self, highlightthickness=0, width=PANEL_W - 30,
                                bg=T.PALETTE["panel"], bd=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="Panel.TFrame")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.bind("<Enter>", self._on)
        self.bind("<Leave>", self._off)

    def _on(self, _e):
        self.canvas.bind_all("<MouseWheel>", self._wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

    def _off(self, _e):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _wheel(self, e):
        step = -int(e.delta / 120) if abs(e.delta) >= 120 else (-1 if e.delta > 0 else 1)
        self.canvas.yview_scroll(step * 2, "units")

    @staticmethod
    def protect(widget):
        """Колёсико над полем/списком/ползунком прокручивает панель, а не меняет значение.
        Иначе при прокрутке незаметно "уезжают" длительность фрагмента, тип фона и т.п."""
        def wheel(e):
            sf = widget.master
            while sf is not None and not isinstance(sf, ScrollFrame):
                sf = sf.master
            if sf is not None:
                if e.num == 4:
                    sf.canvas.yview_scroll(-2, "units")
                elif e.num == 5:
                    sf.canvas.yview_scroll(2, "units")
                else:
                    sf._wheel(e)
            return "break"
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            widget.bind(ev, wheel)
        return widget


class GroupCard(tk.Frame):
    """Сворачиваемая группа параметров в стиле панели вещания."""

    def __init__(self, parent, title):
        super().__init__(parent, bg=T.PALETTE["panel"], bd=0,
                         highlightbackground=T.PALETTE["line"], highlightthickness=1)
        self.title = title
        self.keys = []
        self.layer = None
        self.expanded = True
        self.header = tk.Frame(self, bg=T.PALETTE["panel"], cursor="hand2")
        self.header.pack(fill="x", padx=7, pady=(5, 3))
        self.chevron = tk.Label(self.header, text="▾", bg=T.PALETTE["panel"],
                                fg=T.PALETTE["amber"], font=T.FONTS["small"], cursor="hand2")
        self.chevron.pack(side="left")
        self.label = tk.Label(self.header, text=title, bg=T.PALETTE["panel"],
                              fg=T.PALETTE["text"], font=T.FONTS["head_small"],
                              anchor="w", cursor="hand2")
        self.label.pack(side="left", padx=(5, 0), fill="x", expand=True)
        self.body = ttk.Frame(self, style="Panel.TFrame")
        self.body.pack(fill="x", padx=8, pady=(0, 6))
        self.body.columnconfigure(0, weight=1)
        for w in (self.header, self.chevron, self.label):
            w.bind("<Button-1>", self._toggle)

    def _toggle(self, _e=None):
        self.set_expanded(not self.expanded)
        return "break"

    def set_expanded(self, expanded):
        self.expanded = bool(expanded)
        if self.expanded:
            if not self.body.winfo_manager():
                self.body.pack(fill="x", padx=8, pady=(0, 6))
            self.chevron.configure(text="▾")
        else:
            self.body.pack_forget()
            self.chevron.configure(text="▸")


class Timeline(tk.Canvas):
    """Таймлайн с волной, фрагментом, ключами и зумом."""

    KEY_H = 24
    WAVE_TOP = 18

    def __init__(self, parent, app):
        super().__init__(parent, height=86, bg=T.PALETTE["surface"], bd=0,
                         highlightthickness=0)
        self.app = app
        self.view_start = 0.0
        self.view_end = max(0.1, app.feat.duration)
        self._scrub = False
        self._drag_key = None
        self._drag_moved = False
        self._drag_x0 = 0
        self._playhead = None
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Button-3>", self._rclick)
        self.bind("<Motion>", self._hover)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Button-4>", lambda e: self._wheel(e, 1))
        self.bind("<Button-5>", lambda e: self._wheel(e, -1))
        self._redraw()

    # ------------------------------------------------------------ геометрия
    def duration(self):
        return max(0.1, float(self.app.feat.duration))

    def key_top(self):
        return max(self.WAVE_TOP + 8, self.winfo_height() - self.KEY_H)

    def _x(self, t):
        w = max(2, self.winfo_width() - 2)
        span = max(1e-6, self.view_end - self.view_start)
        return 1 + (float(t) - self.view_start) / span * (w - 2)

    def _t(self, x):
        w = max(2, self.winfo_width() - 2)
        span = max(1e-6, self.view_end - self.view_start)
        return self.view_start + (float(x) - 1) / max(1, w - 2) * span

    def view_text(self):
        return f"{fmt_t(self.view_start)} – {fmt_t(self.view_end)}"

    def _clamp_view(self):
        d = self.duration()
        span = min(d, max(0.5, self.view_end - self.view_start))
        start = min(max(0.0, self.view_start), max(0.0, d - span))
        self.view_start, self.view_end = start, start + span

    # ------------------------------------------------------------ масштаб
    def fit_all(self):
        self.view_start, self.view_end = 0.0, self.duration()
        self._redraw()
        self.app._timeline_view_changed()

    def fit_clip(self):
        s, e = self.app.clip_range()
        if e - s < 0.1:
            return
        self.view_start, self.view_end = s, e
        self._clamp_view()
        self._redraw()
        self.app._timeline_view_changed()

    def zoom(self, factor, x=None):
        d = self.duration()
        span = self.view_end - self.view_start
        if span <= 0:
            return
        new_span = min(d, max(0.5, span / factor))
        if abs(new_span - span) < 1e-4:
            return
        anchor = self._t(self.winfo_width() / 2 if x is None else x)
        fraction = (anchor - self.view_start) / span
        self.view_start = anchor - fraction * new_span
        self.view_end = self.view_start + new_span
        self._clamp_view()
        self._redraw()
        self.app._timeline_view_changed()

    # ------------------------------------------------------------ отрисовка
    def refresh(self):
        self._redraw()

    def refresh_keys(self):
        self._draw_keys()
        self.app._update_key_label()

    def _redraw(self):
        self.delete("all")
        self._playhead = None
        self._draw_background()
        self._draw_keys()
        self.set_playhead(self.app.t)

    def _draw_background(self):
        w = max(2, self.winfo_width())
        h = max(2, self.winfo_height())
        top = self.WAVE_TOP
        kt = self.key_top()
        p = T.PALETTE
        clip_s, clip_e = self.app.clip_range()
        x0, x1 = self._x(clip_s), self._x(clip_e)

        self.create_rectangle(0, 0, w, h, fill=p["surface"], outline="")
        self.create_rectangle(x0, 0, x1, h, fill="#1D3036", outline="")
        self.create_rectangle(0, kt, w, h, fill="#0F1113", outline="")
        self.create_line(0, kt, w, kt, fill=p["line"], width=1)
        self.create_line(x0, 0, x0, h, fill="#4C6B78", width=1)
        self.create_line(x1, 0, x1, h, fill="#4C6B78", width=1)
        self.create_line(0, top - 3, w, top - 3, fill=p["line"], width=1)

        # сетка времени
        span = max(1e-6, self.view_end - self.view_start)
        steps = (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600)
        target = max(3, min(6, int(max(2, self.winfo_width()) / 90)))
        step = next((s for s in steps if span / s <= target), 3600)
        t = np.ceil(self.view_start / step) * step
        while t <= self.view_end + 1e-9:
            x = self._x(t)
            self.create_line(x, top - 3, x, kt - 1, fill="#223035", width=1)
            self.create_text(x + 3, 2, text=fmt_t(t), anchor="nw",
                             fill=p["muted"], font=T.FONTS["mono_small"])
            t += step

        vol = np.asarray(self.app.feat.vol, dtype=float)
        if len(vol):
            mid = (top + kt - 7) / 2
            amp = max(1.0, (kt - top - 9) / 2)
            last_beat = -999
            for x in range(2, w - 2):
                t0, t1 = self._t(x), self._t(x + 1)
                i0 = max(0, min(len(vol) - 1, int(t0 * C.FEAT_RATE)))
                i1 = max(i0 + 1, min(len(vol), int(t1 * C.FEAT_RATE) + 1))
                a = float(vol[i0:i1].max()) if i1 > i0 else 0.0
                if a > 0.005:
                    self.create_line(x, mid - a * amp, x, mid + a * amp,
                                     fill="#42636E", width=1)
            onsets = np.asarray(self.app.feat.onset_times)
            if len(onsets):
                lo = np.searchsorted(onsets, self.view_start)
                hi = np.searchsorted(onsets, self.view_end)
                for beat in onsets[lo:hi]:
                    x = self._x(beat)
                    if x - last_beat >= 3:
                        self.create_line(x, kt - 7, x, kt - 1, fill="#6D5B35", width=1)
                        last_beat = x

    def _draw_keys(self):
        self.delete("keys")
        p = T.PALETTE
        kt = self.key_top()
        h = max(2, self.winfo_height())
        cy = (kt + h) / 2
        clip_s = self.app.clip_range()[0]
        for key in self.app.keys:
            t = clip_s + float(key["t"])
            if not (self.view_start <= t <= self.view_end):
                continue
            x = self._x(t)
            sc = C.key_scopes(key)
            if len(sc) == 1:
                color = C.KEY_SCOPE_COLOR.get(sc[0], p["amber"])
                self.create_polygon(x, kt + 3, x + 6, cy, x, h - 3, x - 6, cy,
                                    fill=color, outline=p["ink"], tags="keys")
            else:
                self.create_polygon(x, kt + 3, x, h - 3, x - 6, cy,
                                    fill=C.KEY_SCOPE_COLOR.get(sc[0], "#fff"),
                                    outline="", tags="keys")
                self.create_polygon(x, kt + 3, x + 6, cy, x, h - 3,
                                    fill=C.KEY_SCOPE_COLOR.get(sc[1], "#fff"),
                                    outline="", tags="keys")
                self.create_polygon(x, kt + 3, x + 6, cy, x, h - 3, x - 6, cy,
                                    fill="", outline=p["ink"], tags="keys")
        if self._playhead is not None:
            self.tag_raise(self._playhead)

    def set_playhead(self, t):
        h = max(2, self.winfo_height())
        if self._playhead is None:
            self._playhead = self.create_line(0, 0, 0, h, fill=T.PALETTE["signal"], width=2)
        x = self._x(t)
        if self.view_start <= t <= self.view_end:
            self.coords(self._playhead, x, 0, x, h)
            self.itemconfigure(self._playhead, state="normal")
            self.tag_raise(self._playhead)
        else:
            self.itemconfigure(self._playhead, state="hidden")

    # ------------------------------------------------------------ мышь
    def _key_index(self, x, y):
        if y < self.key_top() - 4:
            return None
        clip_s = self.app.clip_range()[0]
        best = None
        for i, key in enumerate(self.app.keys):
            t = clip_s + float(key["t"])
            if not (self.view_start <= t <= self.view_end):
                continue
            d = abs(self._x(t) - x)
            if d <= 8 and (best is None or d < best[0]):
                best = (d, i)
        return best[1] if best else None

    def _press(self, e):
        i = self._key_index(e.x, e.y)
        if i is not None:
            self._drag_key = i
            self._drag_moved = False
            self._drag_x0 = e.x
            return
        self._scrub = True
        self._drag_x0 = e.x
        self.app.timeline_scrub(self._t(e.x))

    def _motion(self, e):
        if self._drag_key is not None:
            if abs(e.x - self._drag_x0) > 2:
                self._drag_moved = True
            if self._drag_moved and self._drag_key < len(self.app.keys):
                s, end = self.app.clip_range()
                rel = min(max(0.0, self._t(e.x) - s), max(0.0, end - s))
                self.app.keys[self._drag_key]["t"] = round(rel, 3)
                self.app.dirty = True
                self._draw_keys()
                self.app._update_key_label()
            return
        if self._scrub:
            self.app.timeline_scrub(self._t(e.x))

    def _release(self, e):
        if self._drag_key is not None:
            i = self._drag_key
            self._drag_key = None
            if i < len(self.app.keys):
                if self._drag_moved:
                    self.app.keys.sort(key=lambda k: k["t"])
                    self.app.status("Положение ключа изменено. Ctrl+Z — вернуть.")
                    self.app._commit_snapshot()
                    self._redraw()
                else:
                    self.app.stop()
                    self.app._load_key(i)
            self._drag_moved = False
            return
        if self._scrub:
            self._scrub = False
            self.app.timeline_scrub_end(self._t(e.x))

    def _rclick(self, e):
        i = self._key_index(e.x, e.y)
        if i is not None:
            self.app.remove_key(i)

    def _hover(self, e):
        if self._drag_key is not None or self._scrub:
            self.configure(cursor="")
        else:
            self.configure(cursor="hand2" if self._key_index(e.x, e.y) is not None else "")

    def _wheel(self, e, direction=None):
        if direction is None:
            direction = 1 if getattr(e, "delta", 0) > 0 else -1
        factor = 1.25 if direction > 0 else 0.8
        self.zoom(factor, getattr(e, "x", None))
        return "break"


class App:
    def __init__(self, root, ctx):
        self.root = root
        root.title("Ретро-визуализатор")
        self.vars = {}
        self.color_buttons = {}
        self.feat = C.AudioFeatures()          # демо-бит, пока нет трека
        self.ctx = ctx
        self.renderer = G.GPURenderer(ctx, preview=True)
        self.gl_name = ctx.info.get("GL_RENDERER", "")
        self.job = None
        self.job_t0 = 0.0
        self.first_preview = False
        self.render_ms = 0.0
        self.frame_times = []
        self.t = 0.0
        self.playing = False
        self.play_t0 = 0.0
        self.play_wall0 = 0.0
        self.sound = None
        self.dirty = True
        self.scrubbing = False
        self.photo = None
        self._loading_preset = False
        self.keys = []
        self.key_edit_dirty = False
        self._loading_key = False
        self._panel_params = {}
        self._suspend_changes = False
        self._preset_dirty = False
        self.param_widgets = {}
        self.tab_views = {}
        self._search_active = False
        self._search_saved_tab = None
        self._search_saved_expanded = {}
        self._search_counts = {}
        self.tab_hints = []
        self._hint_pack_info = {}
        self._hint_pack_anchor = {}
        self.text_selector = None
        self._text_selector_pack = None
        self._text_selector_anchor = None

        self.history, self.hist_pos = [], -1
        self._restoring = False
        self._snap_job = None
        self._resize_job = None
        self.build_ui()
        self.apply_params(C.preset_params("8-bit аркада"))
        self.preset_var.set("8-bit аркада")
        self._set_preset_dirty(False)
        self._push_snapshot()
        self.root.bind_all("<Control-KeyPress>", self._on_ctrl_key)
        self.update_timeline_range()
        self.status("Демо-бит 120 BPM. Загрузите свой звук или видео концерта — кнопка слева снизу.")
        self.tick()

    # ================================================================ UI
    def build_ui(self):
        root = self.root
        T.apply_theme(root)

        header = ttk.Frame(root, style="Header.TFrame", padding=(14, 9))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Frame(header, bg=T.PALETTE["amber"], width=3, height=20).pack(side="left", padx=(0, 10))
        ttk.Label(header, text="Ретро-визуализатор", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="8-bit / analog horror / low poly",
                  style="Subtitle.TLabel").pack(side="left", padx=(12, 0))
        ttk.Label(header, text="F11 — полный экран", style="Subtitle.TLabel").pack(side="right")
        ttk.Separator(root, orient="horizontal").grid(row=1, column=0, columnspan=2, sticky="ew")

        left = ttk.Frame(root, padding=(12, 10), style="App.TFrame")
        left.grid(row=2, column=0, sticky="nsew")
        right = ttk.Frame(root, padding=(0, 10, 12, 10), width=PANEL_W, style="Panel.TFrame")
        right.grid(row=2, column=1, sticky="ns")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        # --- превью в рамке монитора
        pw, ph = PREVIEW_BOX
        self.monitor = tk.Frame(left, bg=T.PALETTE["monitor"], padx=1, pady=1)
        self.monitor.grid(row=0, column=0, columnspan=6, sticky="nsew")
        self.preview_holder = tk.Frame(self.monitor, width=pw, height=ph, bg=T.PALETTE["preview"])
        self.preview_holder.pack(fill="both", expand=True)
        self.preview_holder.pack_propagate(False)
        self.preview = tk.Label(self.preview_holder, bg=T.PALETTE["preview"], bd=0)
        self.preview.place(relx=0.5, rely=0.5, anchor="center")
        self.preview_holder.bind("<Configure>", self._preview_resize)

        # --- транспорт
        self.play_btn = ttk.Button(left, text="▶  Играть", width=12, command=self.toggle_play,
                                   style="Accent.TButton")
        self.play_btn.grid(row=1, column=0, pady=(10, 2), sticky="w")
        self.timeline = Timeline(left, self)
        self.timeline.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(4, 0))
        self.time_lbl = ttk.Label(left, text="0:00.0 / 1:00.0", width=16, anchor="e",
                                  style="AppMono.TLabel")
        self.time_lbl.grid(row=1, column=5, sticky="e")

        # --- масштаб таймлайна
        zr = ttk.Frame(left, style="App.TFrame")
        zr.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(3, 0))
        ttk.Button(zr, text="Весь трек", command=self.timeline_fit_all,
                   style="Ghost.TButton").pack(side="left")
        ttk.Button(zr, text="Фрагмент", command=self.timeline_fit_clip,
                   style="Ghost.TButton").pack(side="left", padx=4)
        ttk.Button(zr, text="−", width=3, command=lambda: self.timeline.zoom(0.8),
                   style="Icon.TButton").pack(side="left")
        ttk.Button(zr, text="+", width=3, command=lambda: self.timeline.zoom(1.25),
                   style="Icon.TButton").pack(side="left")
        self.zoom_lbl = ttk.Label(zr, text="", style="AppMono.TLabel")
        self.zoom_lbl.pack(side="right")

        # --- ключевые кадры: полоса с ромбиками внутри таймлайна + кнопки
        kr = ttk.Frame(left, style="App.TFrame")
        kr.grid(row=4, column=0, columnspan=6, sticky="ew", pady=(5, 0))
        ttk.Label(kr, text="Ключи:", style="AppMuted.TLabel").pack(side="left")
        self.key_scope = tk.StringVar(value=C.KEY_SCOPE_NAMES[0])
        ScrollFrame.protect(ttk.Combobox(kr, textvariable=self.key_scope, values=C.KEY_SCOPE_NAMES,
                                         state="readonly", width=17)).pack(side="left", padx=(4, 2))
        ttk.Button(kr, text="◆ Ключ здесь", command=self.add_key).pack(side="left", padx=(2, 2))
        ttk.Button(kr, text="◀", width=3, command=lambda: self.goto_key(-1),
                   style="Icon.TButton").pack(side="left")
        ttk.Button(kr, text="▶", width=3, command=lambda: self.goto_key(1),
                   style="Icon.TButton").pack(side="left", padx=(2, 2))
        ttk.Button(kr, text="✕ Удалить ключ", command=self.delete_key,
                   style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Button(kr, text="Очистить", command=self.clear_keys,
                   style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Label(kr, text="Переход:", style="AppMuted.TLabel").pack(side="left", padx=(8, 2))
        self.key_ease = tk.StringVar(value=C.KEY_EASE[0])
        ScrollFrame.protect(ttk.Combobox(kr, textvariable=self.key_ease, values=C.KEY_EASE, state="readonly",
                                         width=9)).pack(side="left")
        self.key_ease.trace_add("write", lambda *_a: self._key_settings_changed())
        self.anim_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(kr, text="Анимация", variable=self.anim_var,
                        style="App.TCheckbutton",
                        command=self._key_settings_changed).pack(side="left", padx=6)
        self.key_lbl = ttk.Label(kr, text="", style="AppMuted.TLabel")
        self.key_lbl.pack(side="left", padx=4)

        row2 = ttk.Frame(left, style="App.TFrame")
        row2.grid(row=5, column=0, columnspan=6, sticky="ew", pady=(5, 0))
        ttk.Button(row2, text="⇤ К началу фрагмента", command=self.goto_clip_start,
                   style="Ghost.TButton").pack(side="left")
        ttk.Button(row2, text="Начало фрагмента = сейчас", command=self.mark_start,
                   style="Ghost.TButton").pack(side="left", padx=6)
        self.loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="Крутить только фрагмент", variable=self.loop_var,
                        style="App.TCheckbutton").pack(side="left", padx=6)
        self.safe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row2, text="Безопасная зона (9:16)", variable=self.safe_var,
                        style="App.TCheckbutton",
                        command=lambda: setattr(self, "dirty", True)).pack(side="left", padx=6)
        self.clip_lbl = ttk.Label(row2, text="", style="AppMono.TLabel")
        self.clip_lbl.pack(side="right")

        row3 = ttk.Frame(left, style="App.TFrame")
        row3.grid(row=6, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        ttk.Button(row3, text="Загрузить звук / видео…", command=self.load_audio,
                   style="Big.TButton").pack(side="left")
        self.audio_lbl = ttk.Label(row3, text="(демо-бит)", style="AppMuted.TLabel")
        self.audio_lbl.pack(side="left", padx=8)

        # громкость прослушивания (на итоговый MP4 не влияет — там своя, на вкладке «Звук и рендер»)
        self.vol_pct_lbl = ttk.Label(row3, text="80%", width=5, anchor="e",
                                     style="AppMono.TLabel")
        self.vol_pct_lbl.pack(side="right")
        self.vol_var = tk.IntVar(value=80)
        vol = tk.Scale(row3, from_=0, to=100, orient="horizontal", variable=self.vol_var, showvalue=False,
                       length=130, sliderlength=12, width=12, highlightthickness=0, bd=0,
                       command=lambda _v: self._apply_volume(from_slider=True))
        T.style_scale(vol, on_panel=False)
        vol.configure(width=12)
        vol.pack(side="right", padx=(4, 0))
        vol.bind("<MouseWheel>", lambda e: self._nudge_volume(5 if e.delta > 0 else -5))
        vol.bind("<Button-4>", lambda e: self._nudge_volume(5))
        vol.bind("<Button-5>", lambda e: self._nudge_volume(-5))
        self.muted = False
        self.mute_btn = ttk.Button(row3, text="Вкл", width=5, command=self.toggle_mute,
                                   style="Ghost.TButton")
        self.mute_btn.pack(side="right")
        ttk.Label(row3, text="Звук:", style="AppMuted.TLabel").pack(side="right", padx=(10, 2))

        row4 = ttk.Frame(left, style="App.TFrame")
        row4.grid(row=7, column=0, columnspan=6, sticky="ew", pady=(12, 0))
        self.render_btn = ttk.Button(row4, text="●  Рендер фрагмента", command=self.start_render,
                                     style="Record.TButton")
        self.render_btn.pack(side="left")
        ttk.Button(row4, text="Кадр PNG", command=self.save_png,
                   style="Ghost.TButton").pack(side="left", padx=6)
        self.cancel_btn = ttk.Button(row4, text="Отмена", command=self.cancel_render, state="disabled",
                                     style="Ghost.TButton")
        self.cancel_btn.pack(side="left")
        self.progress = ttk.Progressbar(row4, length=200, mode="determinate", style="TProgressbar")
        self.progress.pack(side="left", padx=8, fill="x", expand=True)

        self.status_lbl = ttk.Label(left, text="", style="AppMuted.TLabel", wraplength=pw)
        left.bind("<Configure>", lambda e: self.status_lbl.configure(wraplength=max(300, e.width - 24)))
        self.status_lbl.grid(row=8, column=0, columnspan=6, sticky="w", pady=(9, 0))
        self.perf_lbl = ttk.Label(left, text="", style="AppMono.TLabel")
        self.perf_lbl.grid(row=9, column=0, columnspan=6, sticky="w", pady=(3, 0))
        left.columnconfigure(1, weight=1)
        left.rowconfigure(0, weight=1)

        # --- справа: пресеты
        top = ttk.Frame(right)
        top.pack(fill="x")
        preset_head = ttk.Frame(top)
        preset_head.grid(row=0, column=0, sticky="w")
        ttk.Label(preset_head, text="Пресет:", style="Muted.TLabel").pack(side="left")
        self.preset_dirty_lbl = ttk.Label(preset_head, text="", style="Dirty.TLabel")
        self.preset_dirty_lbl.pack(side="left", padx=(4, 0))
        self.preset_var = tk.StringVar()
        cb = ttk.Combobox(top, textvariable=self.preset_var, values=list(C.PRESETS), state="readonly",
                          width=24)
        cb.grid(row=0, column=1, sticky="ew", padx=4)
        ScrollFrame.protect(cb)
        cb.bind("<<ComboboxSelected>>", lambda e: self.load_preset(self.preset_var.get()))
        ttk.Button(top, text="Случайно", command=self.randomize,
                   style="Ghost.TButton").grid(row=0, column=2)
        ttk.Button(top, text="Эта вкладка", command=self.randomize_tab,
                   style="Ghost.TButton").grid(row=0, column=3, padx=(4, 0))
        bb = ttk.Frame(right)
        bb.pack(fill="x", pady=(5, 8))
        ttk.Button(bb, text="Сохранить…", command=self.save_json,
                   style="Ghost.TButton").pack(side="left")
        ttk.Button(bb, text="Открыть…", command=self.load_json,
                   style="Ghost.TButton").pack(side="left", padx=4)
        ttk.Button(bb, text="Сброс", command=lambda: self.load_preset(self.preset_var.get()),
                   style="Ghost.TButton").pack(side="left")
        self.redo_btn = ttk.Button(bb, text="↷", width=3, command=self.redo,
                                   style="Icon.TButton")
        self.redo_btn.pack(side="right")
        self.undo_btn = ttk.Button(bb, text="↶", width=3, command=self.undo,
                                   style="Icon.TButton")
        self.undo_btn.pack(side="right", padx=(0, 2))
        ttk.Label(bb, text="Ctrl+Z / Ctrl+Y", style="Muted.TLabel").pack(side="right", padx=4)
        top.columnconfigure(1, weight=1)

        search = ttk.Frame(right)
        search.pack(fill="x", pady=(0, 5))
        ttk.Label(search, text="Поиск", style="Muted.TLabel").pack(side="left")
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(search, textvariable=self.search_var)
        self.search_entry.pack(side="left", fill="x", expand=True, padx=(6, 4))
        ttk.Button(search, text="✕", width=3, command=self.clear_search,
                   style="Icon.TButton").pack(side="left")
        self.search_lbl = ttk.Label(right, text="", style="Small.TLabel", wraplength=PANEL_W - 40)

        nb = ttk.Notebook(right, width=PANEL_W)
        self.nb = nb
        nb.pack(fill="both", expand=True)
        for tab_index, (tab_key, tab_name) in enumerate(C.TABS):
            sf = ScrollFrame(nb)
            nb.add(sf, text=tab_name)
            view = {"key": tab_key, "name": tab_name, "index": tab_index,
                    "frame": sf, "groups": []}
            self.tab_views[tab_key] = view
            groups = {}
            layer_frames = {}
            if tab_key == "text":
                # переключатель «Надпись 1 / 2 / 3»: показываем настройки только выбранной
                sel = ttk.Frame(sf.inner)
                sel.pack(fill="x", padx=4, pady=(6, 2))
                self.text_selector = sel
                ttk.Label(sel, text="Редактировать:", style="Muted.TLabel").pack(side="left", padx=(2, 6))
                self.layer_var = tk.IntVar(value=1)
                self.layer_btns = {}
                holder = ttk.Frame(sf.inner)
                for li in range(1, C.TEXT_LAYERS + 1):
                    rb = ttk.Radiobutton(sel, text=f"Надпись {li}", value=li, variable=self.layer_var,
                                         style="Toolbutton", command=self._show_layer)
                    rb.pack(side="left", padx=2)
                    self.layer_btns[li] = rb
                    layer_frames[li] = ttk.Frame(holder)
                hint = ttk.Label(sf.inner, text="Чтобы текст ехал лентами: «Движение» → «Лента по горизонтали» "
                          "и «Рядов» больше одного — соседние ряды поедут навстречу друг другу. "
                          "«Появление и уход» привязаны к началу и концу фрагмента. Поток заполняет ряд "
                          "со скоростью ленты: если ряды долго наполняются — прибавьте «Скорость».",
                          style="Small.TLabel", wraplength=PANEL_W - 60)
                hint.pack(fill="x", padx=8, pady=(0, 2))
                self.tab_hints.append(hint)
                holder.pack(fill="x")
                self.layer_frames = layer_frames
            for spec in C.SPEC:
                if spec["tab"] != tab_key:
                    continue
                gname = spec["group"] or ""
                if gname not in groups:
                    parent, title = sf.inner, gname
                    if gname.startswith("Надпись ") and " · " in gname:
                        li = int(gname.split(" ")[1])
                        parent, title = layer_frames[li], gname.split(" · ", 1)[1]
                    group = GroupCard(parent, title)
                    if gname.startswith("Надпись ") and " · " in gname:
                        group.layer = int(gname.split(" ")[1])
                    group.pack(fill="x", padx=4, pady=4)
                    groups[gname] = group
                    view["groups"].append(group)
                group = groups[gname]
                group.keys.append(spec["key"])
                self.make_control(group.body, spec)
            if tab_key == "text":
                for li in range(1, C.TEXT_LAYERS + 1):
                    self.vars[C.TK(li, "on")].trace_add("write", lambda *_a: self._update_layer_labels())
                self._show_layer()
                self._update_layer_labels()
            if tab_key == "obj2":
                hint = ttk.Label(sf.inner, text="«Садится за горизонт» обрезает солнце по линии горизонта — её высота "
                          "настраивается на вкладке «Фон». Глаз и ударные волны реагируют на найденные удары.",
                          style="Small.TLabel", wraplength=PANEL_W - 60)
                hint.pack(fill="x", padx=8, pady=4)
                self.tab_hints.append(hint)
            if tab_key == "obj":
                hint = ttk.Label(sf.inner, text="Частицы вылетают из точки, где стоит 3D-фигура (Положение X/Y).",
                          style="Small.TLabel", wraplength=PANEL_W - 60)
                hint.pack(fill="x", padx=8, pady=4)
                self.tab_hints.append(hint)
        self.search_var.trace_add("write", lambda *_a: self._apply_search())
        self.search_entry.bind("<Escape>", lambda _e: (self.clear_search(), "break")[1])
        self.root.bind_all("<Control-f>", lambda _e: (self.search_entry.focus_set(), "break")[1])
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_tab_changed())
        T.apply_dark_titlebar(root)

    def _preview_resize(self, _e):
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self._preview_resized)

    def _preview_resized(self):
        self._resize_job = None
        self.dirty = True

    def _show_layer(self):
        if getattr(self, "_search_active", False):
            for fr in self.layer_frames.values():
                fr.pack(fill="x")
            return
        cur = self.layer_var.get()
        for li, fr in self.layer_frames.items():
            if li == cur:
                fr.pack(fill="x")
            else:
                fr.pack_forget()

    def _match_spec(self, spec, parts):
        tab_name = dict(C.TABS).get(spec["tab"], "")
        hay = " ".join((spec["label"], spec["key"], spec.get("group") or "", tab_name)).casefold()
        hay = hay.replace("ё", "е")
        return all(part in hay for part in parts)

    def clear_search(self):
        if self.search_var.get():
            self.search_var.set("")
        else:
            self._apply_search()

    def _on_tab_changed(self):
        if self._search_active:
            self._update_search_label()

    def _update_search_label(self):
        if not getattr(self, "_search_active", False):
            self.search_lbl.configure(text="")
            if self.search_lbl.winfo_manager():
                self.search_lbl.pack_forget()
            return
        current = self.nb.select()
        idx = self.nb.index(current) if current else 0
        cur_key = C.TABS[idx][0] if 0 <= idx < len(C.TABS) else None
        n = self._search_counts.get(cur_key, 0)
        others = [f"{view['name']} ({self._search_counts.get(view['key'], 0)})"
                  for view in self.tab_views.values()
                  if view["key"] != cur_key and self._search_counts.get(view["key"], 0)]
        if n:
            text = f"Здесь: {n}"
            if others:
                text += " · ещё: " + ", ".join(others[:3]) + ("…" if len(others) > 3 else "")
        elif others:
            text = "Есть в: " + ", ".join(others[:3]) + ("…" if len(others) > 3 else "")
        else:
            text = "Ничего не найдено."
        self.search_lbl.configure(text=text)
        if not self.search_lbl.winfo_manager():
            self.search_lbl.pack(fill="x", pady=(0, 4), before=self.nb)

    def _set_search_ui(self, active):
        if (not active and self.text_selector is not None and self._text_selector_pack
                and not self.text_selector.winfo_manager()):
            info = self._text_selector_pack
            info.pop("in", None)
            try:
                if self._text_selector_anchor is not None and self._text_selector_anchor.winfo_manager():
                    self.text_selector.pack(before=self._text_selector_anchor, **info)
                else:
                    self.text_selector.pack(**info)
            except tk.TclError:
                self.text_selector.pack(fill="x", padx=4, pady=(6, 2))
            self._text_selector_pack = None
            self._text_selector_anchor = None
        for hint in self.tab_hints:
            if active:
                if hint.winfo_manager():
                    self._hint_pack_info[id(hint)] = hint.pack_info()
                    siblings = hint.master.pack_slaves()
                    try:
                        pos = siblings.index(hint)
                        self._hint_pack_anchor[id(hint)] = siblings[pos + 1] if pos + 1 < len(siblings) else None
                    except ValueError:
                        self._hint_pack_anchor[id(hint)] = None
                    hint.pack_forget()
            else:
                info = self._hint_pack_info.pop(id(hint), None)
                anchor = self._hint_pack_anchor.pop(id(hint), None)
                if info and not hint.winfo_manager():
                    info.pop("in", None)
                    try:
                        if anchor is not None and anchor.winfo_manager():
                            hint.pack(before=anchor, **info)
                        else:
                            hint.pack(**info)
                    except tk.TclError:
                        hint.pack(fill="x", padx=8, pady=4)
        for rb in getattr(self, "layer_btns", {}).values():
            rb.configure(state="disabled" if active else "normal")
        if active and self.text_selector is not None and self.text_selector.winfo_manager():
            self._text_selector_pack = self.text_selector.pack_info()
            siblings = self.text_selector.master.pack_slaves()
            try:
                pos = siblings.index(self.text_selector)
                self._text_selector_anchor = siblings[pos + 1] if pos + 1 < len(siblings) else None
            except ValueError:
                self._text_selector_anchor = None
            self.text_selector.pack_forget()
        text_view = self.tab_views.get("text")
        if text_view:
            for group in text_view["groups"]:
                if group.layer:
                    group.label.configure(text=(f"Надпись {group.layer} · {group.title}"
                                                if active else group.title))

    def _apply_search(self):
        if not getattr(self, "tab_views", None):
            return
        query = self.search_var.get().strip().casefold().replace("ё", "е")
        active = bool(query)
        parts = query.split()
        was_active = self._search_active
        current = self.nb.select()
        cur_index = self.nb.index(current) if current else 0

        if active and not was_active:
            self._search_saved_tab = cur_index
            self._search_saved_expanded = {
                id(group): group.expanded
                for view in self.tab_views.values() for group in view["groups"]
            }
        elif not active and was_active:
            self._search_active = False
            for view in self.tab_views.values():
                for group in view["groups"]:
                    if id(group) in self._search_saved_expanded:
                        group.set_expanded(self._search_saved_expanded[id(group)])
            if self._search_saved_tab is not None:
                self.nb.select(self._search_saved_tab)
            self._search_saved_tab = None
            self._search_saved_expanded = {}

        self._search_active = active
        self._set_search_ui(active)
        counts = {}
        for view in self.tab_views.values():
            for group in view["groups"]:
                group.pack_forget()
            for group in view["groups"]:
                group_match = active and query in group.title.casefold()
                if not active:
                    matched = list(group.keys)
                    show = True
                elif group_match:
                    matched = list(group.keys)
                    show = True
                else:
                    matched = [key for key in group.keys
                               if self._match_spec(C.SPEC_BY_KEY[key], parts)]
                    show = bool(matched)
                if show:
                    group.pack(fill="x", padx=4, pady=4)
                    if active:
                        group.set_expanded(True)
                for key in group.keys:
                    visible = (not active) or key in matched
                    for widget in self.param_widgets.get(key, []):
                        if visible:
                            widget.grid()
                        else:
                            widget.grid_remove()
                if active:
                    counts[view["key"]] = counts.get(view["key"], 0) + len(matched)

        if active:
            for frame in getattr(self, "layer_frames", {}).values():
                frame.pack(fill="x")
        elif "text" in self.tab_views:
            self._show_layer()

        self._search_counts = counts
        if active:
            cur_key = C.TABS[cur_index][0] if 0 <= cur_index < len(C.TABS) else None
            if not counts.get(cur_key, 0):
                candidates = [view for view in self.tab_views.values() if counts.get(view["key"], 0)]
                if candidates:
                    best = max(candidates, key=lambda view: counts[view["key"]])
                    self.nb.select(best["index"])
                    best["frame"].canvas.yview_moveto(0)
        self._update_search_label()

    def _update_layer_labels(self):
        for li, rb in self.layer_btns.items():
            try:
                on = bool(self.vars[C.TK(li, "on")].get())
            except (tk.TclError, KeyError):
                on = False
            rb.configure(text=f"Надпись {li}" + ("  ●" if on else ""))

    def make_control(self, parent, s):
        k, kind = s["key"], s["kind"]
        before = list(parent.winfo_children())
        row = parent.grid_size()[1]
        if kind in ("float", "int"):
            var = tk.DoubleVar(value=s["default"]) if kind == "float" else tk.IntVar(value=s["default"])
            box = ttk.Frame(parent)
            box.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(3, 4))
            box.columnconfigure(0, weight=1)
            head = ttk.Frame(box)
            head.grid(row=0, column=0, sticky="ew")
            head.columnconfigure(0, weight=1)
            ttk.Label(head, text=s["label"], wraplength=max(180, PANEL_W - 145),
                      justify="left").grid(row=0, column=0, sticky="w")
            value_lbl = ttk.Label(head, text="", style="Mono.TLabel", anchor="e")
            value_lbl.grid(row=0, column=1, sticky="e", padx=(8, 0))
            step = float(s["step"] or 0.01)
            dec = 0 if step >= 1 else (1 if step >= 0.1 else (2 if step >= 0.01 else 3))

            def show_value(*_a):
                try:
                    v = var.get()
                except (tk.TclError, ValueError):
                    return
                value_lbl.configure(text=(f"{v:.{dec}f}" if kind == "float" else str(int(v))))

            var.trace_add("write", show_value)
            show_value()
            sc = tk.Scale(box, from_=s["lo"], to=s["hi"], resolution=s["step"],
                          orient="horizontal", variable=var, showvalue=False, sliderlength=16, width=10,
                          highlightthickness=0, bd=0)
            T.style_scale(sc, on_panel=True)
            ScrollFrame.protect(sc)
            sc.grid(row=1, column=0, sticky="ew", pady=(1, 0))
        elif kind == "bool":
            var = tk.BooleanVar(value=s["default"])
            ttk.Checkbutton(parent, text=s["label"], variable=var).grid(row=row, column=0, columnspan=2,
                                                                        sticky="w", pady=2)
        elif kind == "choice":
            var = tk.StringVar(value=s["default"])
            opts = s["opts"] or []
            if max((len(str(o)) for o in opts), default=0) > 22:
                ttk.Label(parent, text=s["label"], wraplength=PANEL_W - 60,
                          justify="left").grid(row=row, column=0, columnspan=2, sticky="w", pady=(2, 0))
                ScrollFrame.protect(ttk.Combobox(parent, textvariable=var, values=opts, state="readonly",
                                                 width=1)).grid(row=row + 1, column=0, columnspan=2,
                                                                sticky="ew", pady=(0, 4))
            else:
                ttk.Label(parent, text=s["label"], wraplength=max(160, PANEL_W - 230),
                          justify="left").grid(row=row, column=0, sticky="w", pady=2)
                ScrollFrame.protect(ttk.Combobox(parent, textvariable=var, values=opts, state="readonly",
                                                 width=18)).grid(row=row, column=1, sticky="e", pady=2)
        elif kind == "color":
            var = tk.StringVar(value=s["default"])
            ttk.Label(parent, text=s["label"], wraplength=max(160, PANEL_W - 130),
                      justify="left").grid(row=row, column=0, sticky="w", pady=2)
            btn = tk.Button(parent, width=8, command=lambda kk=k: self.pick_color(kk))
            T.style_color_button(btn)
            T.paint_color_button(btn, s["default"])
            btn.grid(row=row, column=1, sticky="e", pady=2)
            self.color_buttons[k] = btn
            var.trace_add("write", lambda *_a, kk=k: self._sync_color(kk))
        elif kind == "text":
            var = tk.StringVar(value=s["default"])
            ttk.Label(parent, text=s["label"], wraplength=PANEL_W - 60,
                      justify="left").grid(row=row, column=0, columnspan=2, sticky="w")
            ttk.Entry(parent, textvariable=var).grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        elif kind == "file":
            var = tk.StringVar(value=s["default"])
            ttk.Label(parent, text=s["label"], wraplength=PANEL_W - 60,
                      justify="left").grid(row=row, column=0, columnspan=2, sticky="w")
            fr = ttk.Frame(parent)
            fr.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(0, 4))
            ttk.Entry(fr, textvariable=var).pack(side="left", fill="x", expand=True)
            ttk.Button(fr, text="…", width=3, command=lambda kk=k: self.pick_file(kk)).pack(side="left", padx=2)
            ttk.Button(fr, text="✕", width=3, command=lambda v=var: v.set(""),
                       style="Ghost.TButton").pack(side="left")
        elif kind == "num":
            var = tk.DoubleVar(value=s["default"])
            ttk.Label(parent, text=s["label"], wraplength=max(160, PANEL_W - 230),
                      justify="left").grid(row=row, column=0, sticky="w", pady=2)
            ScrollFrame.protect(ttk.Spinbox(parent, textvariable=var, from_=s["lo"], to=s["hi"],
                                            increment=s["step"], width=10)).grid(row=row, column=1,
                                                                                 sticky="e", pady=2)
        else:
            return
        var.trace_add("write", lambda *_a, _k=k: self._changed(_k))
        self.vars[k] = var
        self.param_widgets[k] = [w for w in parent.winfo_children() if w not in before]

    def _keyed_params(self):
        """Настройки, которые хранятся хотя бы в одном ключе (их правка требует ◆)."""
        out = set()
        for k in self.keys:
            out.update(k["p"].keys())
        return out

    def _changed(self, k=None):
        if self._suspend_changes:
            self.dirty = True
            return
        if k is not None and k in self.vars:
            try:
                self._panel_params[k] = self.vars[k].get()
            except (tk.TclError, ValueError):
                self._panel_params[k] = C.DEFAULTS.get(k)
        self.dirty = True
        if k in ("clip_start", "clip_len") and hasattr(self, "timeline"):
            self.timeline.refresh()
        if not getattr(self, "_loading_key", False) and self.keys and (k is None or k in self._keyed_params()):
            self.key_edit_dirty = True
        if self._restoring:
            return
        self._mark_preset_dirty()
        self._schedule_snapshot()

    def _schedule_snapshot(self, delay=450):
        """Отложенный снимок истории: одно перетаскивание ползунка — один шаг."""
        if self._snap_job is not None:
            try:
                self.root.after_cancel(self._snap_job)
            except tk.TclError:
                pass
        self._snap_job = self.root.after(delay, self._push_snapshot)

    def _commit_snapshot(self):
        """Сразу фиксирует шаг истории (для ключей и других дискретных действий)."""
        if self._snap_job is not None:
            try:
                self.root.after_cancel(self._snap_job)
            except tk.TclError:
                pass
            self._snap_job = None
        self._push_snapshot()

    def _key_settings_changed(self):
        self.dirty = True
        if self._restoring or self._suspend_changes:
            return
        self._mark_preset_dirty()
        self._schedule_snapshot()

    def _set_preset_dirty(self, dirty):
        self._preset_dirty = bool(dirty)
        if hasattr(self, "preset_dirty_lbl"):
            self.preset_dirty_lbl.configure(text="●" if dirty else "")

    def _mark_preset_dirty(self):
        if self.preset_var.get():
            self._set_preset_dirty(True)

    # ------------------------------------------------------------ отмена / повтор
    def _state(self):
        return {
            "params": self.params(),
            "keys": copy.deepcopy(self.keys),
            "ease": self.key_ease.get(),
            "anim": bool(self.anim_var.get()),
        }

    def _push_snapshot(self):
        self._snap_job = None
        snap = self._state()
        if self.hist_pos >= 0 and self.history[self.hist_pos] == snap:
            return
        self.history = self.history[:self.hist_pos + 1] + [snap]
        if len(self.history) > 300:
            self.history = self.history[-300:]
        self.hist_pos = len(self.history) - 1
        self._update_undo_buttons()

    def _restore(self, state):
        self._restoring = True
        try:
            self.apply_params(state["params"])
            self.keys = copy.deepcopy(state["keys"])
            self.key_ease.set(state["ease"])
            self.anim_var.set(state["anim"])
        finally:
            self._restoring = False
        self.key_edit_dirty = False
        self.preset_var.set("")
        self._set_preset_dirty(False)
        self.dirty = True
        if hasattr(self, "timeline"):
            self.timeline.refresh()

    def undo(self):
        if self._snap_job is not None:          # недописанный шаг сначала зафиксировать
            self._commit_snapshot()
        if self.hist_pos <= 0:
            self.status("Отменять больше нечего.")
            return
        self.hist_pos -= 1
        self._restore(self.history[self.hist_pos])
        self._update_undo_buttons()
        self.status(f"Отменено (шаг {self.hist_pos + 1} из {len(self.history)}). Вернуть — Ctrl+Y.")

    def redo(self):
        if self.hist_pos >= len(self.history) - 1:
            self.status("Возвращать нечего.")
            return
        self.hist_pos += 1
        self._restore(self.history[self.hist_pos])
        self._update_undo_buttons()
        self.status(f"Возвращено (шаг {self.hist_pos + 1} из {len(self.history)}).")

    def _update_undo_buttons(self):
        try:
            self.undo_btn.configure(state="normal" if self.hist_pos > 0 else "disabled")
            self.redo_btn.configure(state="normal" if self.hist_pos < len(self.history) - 1 else "disabled")
        except (AttributeError, tk.TclError):
            pass

    def _on_ctrl_key(self, e):
        ks = (e.keysym or "").lower()
        win = os.name == "nt"
        is_z = ks in ("z", "cyrillic_ya") or (win and e.keycode == 90)       # работает и на русской раскладке
        is_y = ks in ("y", "cyrillic_en") or (win and e.keycode == 89)
        if is_z and (e.state & 0x1):
            self.redo()
            return "break"
        if is_z:
            self.undo()
            return "break"
        if is_y:
            self.redo()
            return "break"
        return None

    def _sync_color(self, k):
        c = self.vars[k].get()
        if len(c) == 7 and c.startswith("#"):
            try:
                T.paint_color_button(self.color_buttons[k], c)
            except (tk.TclError, ValueError):
                pass

    def pick_color(self, k):
        res = colorchooser.askcolor(color=self.vars[k].get(), title=C.SPEC_BY_KEY[k]["label"])
        if res and res[1]:
            self.vars[k].set(res[1])

    def pick_file(self, k):
        if k == "vid_path":
            ft = [("Видео", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"), ("Все файлы", "*.*")]
        elif k == "font_path" or k.endswith("_font"):
            ft = [("Шрифты", "*.ttf *.otf"), ("Все файлы", "*.*")]
        else:
            ft = [("Картинки", "*.png *.jpg *.jpeg *.webp *.gif"), ("Все файлы", "*.*")]
        path = filedialog.askopenfilename(filetypes=ft)
        if path:
            self.vars[k].set(path)
            if k == "logo_path":
                self.vars["logo_on"].set(True)

    # ============================================================ параметры
    def _read_panel(self):
        p = {}
        for k, v in self.vars.items():
            try:
                p[k] = v.get()
            except (tk.TclError, ValueError):
                p[k] = C.DEFAULTS.get(k)
        return p

    def params(self):
        if not self._panel_params:
            self._panel_params = self._read_panel()
        return dict(self._panel_params)

    def full_params(self):
        """Настройки панели + ключевые кадры (для рендера, сохранения и проигрывания анимации)."""
        p = self.params()
        if self.keys:
            p["keyframes"] = {"on": bool(self.anim_var.get()), "ease": self.key_ease.get(),
                              "keys": [{"t": k["t"], "s": C.key_scopes(k), "p": dict(k["p"])}
                                       for k in self.keys]}
        return p

    # ------------------------------------------------------------ ключевые кадры
    def _rel_t(self):
        return self.t - self.clip_range()[0]

    def _key_at(self, tol=0.06):
        rel = self._rel_t()
        best = None
        for i, k in enumerate(self.keys):
            if abs(k["t"] - rel) <= tol and (best is None or abs(k["t"] - rel) < abs(self.keys[best]["t"] - rel)):
                best = i
        return best

    def add_key(self):
        s, e = self.clip_range()
        rel = self.t - s
        if rel < -0.01 or self.t > e + 0.01:
            self.status("Ключ ставится внутри фрагмента: передвиньте курсор в пределы «Фрагмент: …».")
            return
        rel = max(0.0, round(rel, 3))
        self._keys_from_preset = False
        scope = self.key_scope.get()
        names = C.KEY_SCOPE_PARAMS.get(scope, C.KEY_SCOPE_PARAMS["Всё"])
        snap = {k: v for k, v in self.params().items() if k in names}
        i = self._key_at()
        if i is not None:
            # в этой точке уже есть ключ — дописываем/обновляем в нём выбранную часть настроек
            key = self.keys[i]
            if scope == "Всё":
                key["p"] = snap
            else:
                key["p"].update(snap)
            key["s"] = C.scopes_for(key["p"])
            msg = f"Ключ {i + 1}: обновлено «{scope}»."
        else:
            self.keys.append({"t": rel, "s": C.scopes_for(snap), "p": snap})
            self.keys.sort(key=lambda k: k["t"])
            msg = f"Ключ «{scope}» добавлен на {rel:.2f} с от начала фрагмента."
        self.key_edit_dirty = False
        self.dirty = True
        same = [k for k in self.keys if set(snap) & set(k["p"])]
        hint = "" if len(same) > 1 else " Перейдите в другой момент, измените настройки и поставьте ещё ключ."
        self.status(msg + hint)
        self._commit_snapshot()
        if hasattr(self, "timeline"):
            self.timeline.refresh()

    def _load_key(self, i):
        k = self.keys[i]
        p = self.full_params()
        p["clip_start"] = self.clip_range()[0]
        p["keyframes"]["on"] = True
        ev = C.eval_keys(p, p["clip_start"] + k["t"])     # панель = то, что видно в этот момент
        ev = {kk: v for kk, v in ev.items() if kk in self._keyed_params()}
        sc = C.key_scopes(k)
        if len(sc) == 1:
            self.key_scope.set(sc[0])
        self._loading_key = True
        self._restoring = True
        try:
            self.apply_params(ev)
        finally:
            self._loading_key = False
            self._restoring = False
        self.key_edit_dirty = False
        self.seek_to(self.clip_range()[0] + k["t"])
        self.status(f"Ключ {i + 1} из {len(self.keys)} ({k['t']:.2f} с): {', '.join(sc)}. "
                    "Правьте настройки и жмите «◆ Ключ здесь».")

    def goto_key(self, direction):
        if not self.keys:
            self.status("Ключей пока нет — поставьте первый кнопкой «◆ Ключ здесь».")
            return
        rel = self._rel_t()
        if direction < 0:
            cand = [i for i, k in enumerate(self.keys) if k["t"] < rel - 0.02]
            i = cand[-1] if cand else 0
        else:
            cand = [i for i, k in enumerate(self.keys) if k["t"] > rel + 0.02]
            i = cand[0] if cand else len(self.keys) - 1
        self.stop()
        self._load_key(i)

    def delete_key(self):
        i = self._key_at(0.12)
        if i is None:
            self.status("Встаньте на ключ (кнопки ◀ ▶ или щелчок по ромбику), чтобы его удалить.")
            return
        key, scope = self.keys[i], self.key_scope.get()
        sc = C.key_scopes(key)
        if scope != "Всё" and sc != [scope]:
            names = C.KEY_SCOPE_PARAMS[scope]
            if not set(key["p"]) & names:
                self.status(f"В этом ключе нет «{scope}». В нём: {', '.join(sc)}.")
                return
            key["p"] = {k: v for k, v in key["p"].items() if k not in names}
            key["s"] = C.scopes_for(key["p"])
            if key["p"]:
                self.dirty = True
                self.status(f"Из ключа {i + 1} убрано «{scope}». Осталось: {', '.join(key['s'])}.")
                self._commit_snapshot()
                if hasattr(self, "timeline"):
                    self.timeline.refresh()
                return
        del self.keys[i]
        self.dirty = True
        self.status(f"Ключ удалён. Осталось: {len(self.keys)}.")
        self._commit_snapshot()
        if hasattr(self, "timeline"):
            self.timeline.refresh()

    def clear_keys(self):
        if self.keys and messagebox.askyesno("Ключи", f"Удалить все ключи ({len(self.keys)})?"):
            self.keys = []
            self.dirty = True
            self.status("Ключи удалены — снова действуют просто настройки панели.")
            self._commit_snapshot()
            if hasattr(self, "timeline"):
                self.timeline.refresh()

    def remove_key(self, index):
        if 0 <= index < len(self.keys):
            del self.keys[index]
            self.dirty = True
            self.status(f"Ключ удалён. Осталось: {len(self.keys)}.")
            self._commit_snapshot()
            if hasattr(self, "timeline"):
                self.timeline.refresh_keys()

    def _update_key_label(self):
        n = len(self.keys)
        if n == 0:
            txt = "нет ключей — настройки постоянны"
        else:
            i = self._key_at()
            txt = f"{n} шт." + (f" · сейчас ключ {i + 1}: {', '.join(C.key_scopes(self.keys[i]))}"
                                if i is not None else "")
            if self.key_edit_dirty:
                txt += " · ⚠ правки не в ключе — нажмите ◆"
        self.key_lbl.configure(text=txt)

    def seek_to(self, t):
        t = min(max(0.0, float(t)), self.feat.duration)
        if self.playing:
            self.start_at(t)
        else:
            self.t = t
            self.renderer.reset()
            self.dirty = True
            if hasattr(self, "timeline"):
                self.timeline.set_playhead(t)

    def timeline_scrub(self, t):
        t = min(max(0.0, float(t)), self.feat.duration)
        if not self.scrubbing:
            self.scrubbing = True
            if self.playing:
                self._stop_sound()
        self.t = t
        self.renderer.reset()
        self.dirty = True
        if hasattr(self, "timeline"):
            self.timeline.set_playhead(t)

    def timeline_scrub_end(self, t):
        t = min(max(0.0, float(t)), self.feat.duration)
        self.scrubbing = False
        if self.playing:
            self.start_at(t)
        else:
            self.t = t
            self.renderer.reset()
            self.dirty = True
            if hasattr(self, "timeline"):
                self.timeline.set_playhead(t)

    def timeline_fit_all(self):
        self.timeline.fit_all()

    def timeline_fit_clip(self):
        self.timeline.fit_clip()

    def _timeline_view_changed(self):
        if hasattr(self, "zoom_lbl"):
            self.zoom_lbl.configure(text=self.timeline.view_text())
        if hasattr(self, "timeline"):
            self.timeline.set_playhead(self.t)

    def apply_params(self, p):
        p = dict(p)
        res = str(p.get("out_res", ""))
        if res and res not in C.RESOLUTIONS:             # старые настройки: «1920x1080» → «1920x1080 · 16:9»
            for opt in C.RESOLUTIONS:
                if opt.startswith(res + " ") and opt != C.RES_PILLAR:
                    p["out_res"] = opt
                    break
        self._suspend_changes = True
        try:
            for k, v in p.items():
                if k in self.vars:
                    try:
                        self.vars[k].set(v)
                    except tk.TclError:
                        pass
        finally:
            self._suspend_changes = False
        self._panel_params = self._read_panel()
        self.renderer.reset()
        self.dirty = True
        if hasattr(self, "timeline"):
            self.timeline.refresh()
        if not self._restoring:
            self._schedule_snapshot()

    def load_preset(self, name):
        self.preset_var.set(name)
        self._set_preset_dirty(False)
        p = C.preset_params(name, base=self.params())
        kf = p.pop("keyframes", None)
        self.apply_params(p)
        extra = ""
        if kf:                                       # пресет с анимацией: его ключи заменяют текущие
            self.keys = [dict(k, p=dict(k["p"]), s=list(k.get("s", []))) for k in kf["keys"]]
            self.key_ease.set(kf.get("ease", C.KEY_EASE[0]))
            self.anim_var.set(True)
            self._keys_from_preset = True
            self.key_edit_dirty = False
            extra = f" В пресете есть ключи ({len(self.keys)}) — анимация идёт от начала фрагмента."
        elif getattr(self, "_keys_from_preset", False):
            self.keys = []                           # ключи прошлого пресета — убираем, свои не трогаем
            self._keys_from_preset = False
            self.key_edit_dirty = False
        self.dirty = True
        self.status(f"Пресет «{name}». Крутите что угодно — превью меняется сразу." + extra)
        self._commit_snapshot()
        self._set_preset_dirty(False)
        if hasattr(self, "timeline"):
            self.timeline.refresh()

    def randomize_tab(self):
        """Случайные значения только на открытой вкладке, остальное не трогается."""
        idx = self.nb.index(self.nb.select())
        tab_key, tab_name = C.TABS[idx]
        if tab_key == "render":
            self.status("На вкладке «Звук и рендер» случайничать нечем — выберите другую вкладку.")
            return
        cur = self.params()
        r = C.random_params(cur)
        new = {}
        if tab_key == "text":
            li = self.layer_var.get()
            for name in ("color", "glitch", "flicker", "shake", "motion", "rows", "angle", "stroke"):
                new[C.TK(li, name)] = r[C.TK(1, name)]
            new["tick_bg"] = r["tick_bg"]
            what = f"«Текст» (надпись {li})"
        else:
            for s in C.SPEC:
                if s["tab"] == tab_key and s["kind"] not in ("text", "file") and not s["key"].startswith(
                        ("transp_", "key_color")):
                    new[s["key"]] = r[s["key"]]
            what = f"«{tab_name}»"
        self.apply_params(new)
        self.preset_var.set("")
        self._set_preset_dirty(False)
        self.status(f"Случайные значения только на вкладке {what}. Не понравилось — Ctrl+Z.")
        self._commit_snapshot()

    def randomize(self):
        self.apply_params(C.random_params(self.params()))
        self.preset_var.set("")
        self._set_preset_dirty(False)
        self.status("Случайная комбинация. Понравилось — сохраните настройки в файл.")
        self._commit_snapshot()

    def save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Настройки", "*.json")],
                                            initialfile="мой_визуал.json")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.full_params(), fh, ensure_ascii=False, indent=2)
            self.status("Настройки сохранены: " + path + (f" (с ключами: {len(self.keys)})" if self.keys else ""))

    def load_json(self):
        path = filedialog.askopenfilename(filetypes=[("Настройки", "*.json")])
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                kf = data.pop("keyframes", None)
                self.apply_params(data)
                self.keys = list(kf.get("keys", [])) if kf else []
                self._keys_from_preset = False
                if kf:
                    self.key_ease.set(kf.get("ease", C.KEY_EASE[0]))
                    self.anim_var.set(bool(kf.get("on", True)))
                self.key_edit_dirty = False
                self.preset_var.set("")
                self._set_preset_dirty(False)
                self.status("Настройки загружены: " + path + (f" (ключей: {len(self.keys)})" if self.keys else ""))
                self._commit_snapshot()
                if hasattr(self, "timeline"):
                    self.timeline.refresh()
            except Exception as ex:
                messagebox.showerror("Ошибка", str(ex))

    # ================================================================ звук
    def load_audio(self):
        path = filedialog.askopenfilename(title="Звук или видео концерта", filetypes=[
            ("Аудио и видео", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.mp4 *.mov *.mkv *.avi *.webm"),
            ("Все файлы", "*.*")])
        if not path:
            return
        self.stop()
        self.status("Читаю и анализирую звук… (длинный файл может занять до минуты)")
        self.root.config(cursor="watch")

        def work():
            try:
                feat = C.AudioFeatures(C.decode_audio(path), path)
                self.root.after(0, lambda: self._audio_loaded(feat))
            except Exception as ex:
                msg = str(ex)
                self.root.after(0, lambda: self._audio_failed(msg))
        threading.Thread(target=work, daemon=True).start()

    def _audio_loaded(self, feat):
        self.root.config(cursor="")
        self.feat = feat
        self.update_timeline_range()
        self.t = 0.0
        self.vars["clip_start"].set(0.0)
        self.vars["clip_len"].set(round(min(15.0, feat.duration), 1))
        self.renderer.reset()
        self.dirty = True
        name = os.path.basename(feat.path)
        self.audio_lbl.configure(text=f"{name}  ({fmt_t(feat.duration)}, ударов найдено: {len(feat.onset_times)})")
        tip = "" if MIXER else "  (pygame не установлен — превью без звука, в MP4 звук будет)"
        self.status("Звук загружен. Найдите кусок на таймлайне и нажмите «Начало фрагмента = сейчас»." + tip)

    def _audio_failed(self, msg):
        self.root.config(cursor="")
        messagebox.showerror("Не удалось загрузить звук", msg)
        self.status("Ошибка загрузки звука.")

    def update_timeline_range(self):
        if hasattr(self, "timeline"):
            self.timeline.fit_all()

    def _start_sound(self, t0, t1):
        self._stop_sound()
        if not (MIXER and self.feat.playable):
            return
        try:
            freq, _fmt, ch = MIXER
            seg = self.feat.samples[int(t0 * C.SR):int(t1 * C.SR)]
            if len(seg) < 100:
                return
            if freq != C.SR:
                n = int(len(seg) * freq / C.SR)
                seg = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)
            s16 = (np.clip(seg, -1, 1) * 32767).astype(np.int16)
            arr = np.ascontiguousarray(np.repeat(s16[:, None], ch, axis=1)) if ch > 1 else s16
            self.sound = pygame.sndarray.make_sound(arr)
            self.sound.set_volume(self._volume())
            self.sound.play()
        except Exception as ex:
            self.status("Не получилось проиграть звук: " + str(ex))

    def _volume(self):
        if self.muted:
            return 0.0
        try:
            return max(0.0, min(1.0, int(self.vol_var.get()) / 100.0))
        except (tk.TclError, ValueError):
            return 0.8

    def _apply_volume(self, from_slider=False):
        """Меняет громкость сразу, прямо во время проигрывания."""
        try:
            v = int(self.vol_var.get())
        except (tk.TclError, ValueError):
            v = 80
        if from_slider and v > 0:           # тронули ползунок — значит, хотят слышать
            self.muted = False
        self.vol_pct_lbl.configure(text=f"{v}%")
        self.mute_btn.configure(text="Выкл" if (self.muted or v == 0) else "Вкл")
        if self.sound is not None:
            try:
                self.sound.set_volume(self._volume())
            except Exception:
                pass

    def _nudge_volume(self, d):
        self.vol_var.set(max(0, min(100, int(self.vol_var.get()) + d)))
        self._apply_volume(from_slider=True)
        return "break"

    def toggle_mute(self):
        self.muted = not self.muted
        if not self.muted and int(self.vol_var.get()) == 0:
            self.vol_var.set(50)
        self._apply_volume()

    def _stop_sound(self):
        if self.sound is not None:
            try:
                self.sound.stop()
            except Exception:
                pass
            self.sound = None

    # =========================================================== транспорт
    def clip_range(self):
        try:
            s = max(0.0, float(self._panel_params["clip_start"]))
            length = max(0.5, float(self._panel_params["clip_len"]))
        except (KeyError, TypeError, ValueError):
            try:
                p = self.params()
                s = max(0.0, float(p["clip_start"]))
                length = max(0.5, float(p["clip_len"]))
            except (KeyError, TypeError, ValueError):
                s, length = 0.0, 10.0
        e = min(self.feat.duration, s + length)
        return s, e

    def play_end(self):
        return self.clip_range()[1] if self.loop_var.get() else self.feat.duration

    def toggle_play(self):
        if self.playing:
            self.stop()
        else:
            s, e = self.clip_range()
            if self.loop_var.get() and not (s <= self.t < e):
                self.t = s
            if self.t >= self.feat.duration - 0.05:
                self.t = 0.0
            self.start_at(self.t)

    def start_at(self, t):
        self.t = t
        self.playing = True
        self.play_t0 = t
        self.play_wall0 = time.perf_counter()
        self.renderer.reset()
        self._start_sound(t, self.play_end())
        self.play_btn.configure(text="⏸  Пауза")

    def stop(self):
        self.playing = False
        self._stop_sound()
        self.play_btn.configure(text="▶  Играть")
        self.dirty = True

    def goto_clip_start(self):
        s, _ = self.clip_range()
        if self.playing:
            self.start_at(s)
        else:
            self.t = s
            self.renderer.reset()
            self.dirty = True

    def mark_start(self):
        self.vars["clip_start"].set(round(self.t, 2))
        if hasattr(self, "timeline"):
            self.timeline.refresh()
        self.status(f"Начало фрагмента: {fmt_t(self.t)}. Длительность — на вкладке «Звук и рендер».")

    # ============================================================== кадры
    def preview_size(self):
        try:
            W, H = C.parse_res(self.vars["out_res"].get())
            CW, CH = C.canvas_res(self.vars["out_res"].get())
        except Exception:
            W, H, CW, CH = 1920, 1080, 1920, 1080
        bw = max(320, self.preview_holder.winfo_width())
        bh = max(180, self.preview_holder.winfo_height())
        sc = min(bw / CW, bh / CH, 1.0)
        return max(64, int(W * sc)), max(36, int(H * sc)), W

    def _decorate_preview(self, img, p):
        """Полосы для «4:3 в 16:9» и рамка безопасной зоны для вертикального видео (только в превью)."""
        W, H = C.parse_res(p["out_res"])
        CW, CH = C.canvas_res(p["out_res"])
        if (CW, CH) != (W, H):
            sc = img.width / W
            canvas = Image.new("RGB", (int(round(CW * sc)), img.height), (0, 0, 0))
            canvas.paste(img, ((canvas.width - img.width) // 2, 0))
            img = canvas
        if self.safe_var.get() and CH > CW:
            arr = np.asarray(img).copy()
            h, w = arr.shape[:2]
            x0, x1, y0, y1 = int(w * 0.06), int(w * 0.86), int(h * 0.13), int(h * 0.77)
            mask = np.ones((h, w), bool)
            mask[y0:y1, x0:x1] = False
            arr[mask] = (arr[mask] * 0.45).astype(np.uint8)
            img = Image.fromarray(arr)
            from PIL import ImageDraw, ImageFont
            if not hasattr(self, "_ui_font"):
                self._ui_font = None
                for cand in C.FONT_CANDIDATES:
                    try:
                        self._ui_font = ImageFont.truetype(cand, 13)
                        break
                    except Exception:
                        pass
            d = ImageDraw.Draw(img)
            amber = T.hex_rgb(T.PALETTE["amber"])
            soft = T.hex_rgb(T.PALETTE["text"])
            for i in range(x0, x1, 10):
                d.line([(i, y0), (min(i + 5, x1), y0)], fill=amber)
                d.line([(i, y1), (min(i + 5, x1), y1)], fill=amber)
            for j in range(y0, y1, 10):
                d.line([(x0, j), (x0, min(j + 5, y1))], fill=amber)
                d.line([(x1, j), (x1, min(j + 5, y1))], fill=amber)
            d.text((x0 + 4, y0 + 3), "безопасная зона", fill=amber, font=self._ui_font)
            d.text((x0 + 4, y1 + 4), "подпись, ник, музыка", fill=soft, font=self._ui_font)
            d.text((x1 + 3, int(h * 0.45)), "кнопки", fill=soft, font=self._ui_font)
        return img

    def tick(self):
        t_start = time.perf_counter()
        try:
            if self.playing and not self.scrubbing:
                self.t = self.play_t0 + (t_start - self.play_wall0)
                end = self.play_end()
                if self.t >= end:
                    if self.loop_var.get():
                        self.start_at(self.clip_range()[0])
                    else:
                        self.t = end
                        self.stop()
            self.timeline.set_playhead(self.t)
            self.time_lbl.configure(text=f"{fmt_t(self.t)} / {fmt_t(self.feat.duration)}")
            s, e = self.clip_range()
            self.clip_lbl.configure(text=f"Фрагмент: {fmt_t(s)} – {fmt_t(e)}")
            self._update_key_label()

            if self.job is not None:
                self._job_tick()
            elif self.playing or self.dirty:
                self.dirty = False
                w, h, ref_w = self.preview_size()
                p = self.params()
                if self.keys and self.anim_var.get() and (self.playing or not self.key_edit_dirty):
                    p = self.full_params()          # анимация по ключам
                fps = int(p["fps"]) if str(p["fps"]).isdigit() else 30
                t0 = time.perf_counter()
                self.renderer.render(self.t, p, self.feat, w, h, ref_w=ref_w, frame_idx=int(self.t * fps))
                img = self._decorate_preview(Image.fromarray(self.renderer.read_rgb()), p)
                verr = self.renderer.vid_err if str(p.get("vid_bg", "Нет")) != "Нет" or p.get("poly_video") else None
                if verr and verr != getattr(self, "_last_vid_err", None):
                    self.status("Видео концерта: " + verr + ". Загрузите видеофайл кнопкой «Загрузить звук / видео» "
                                "или укажите его на вкладке «Фон» → «Видео концерта».")
                self._last_vid_err = verr
                ms = (time.perf_counter() - t0) * 1000
                self.render_ms = ms if not self.render_ms else self.render_ms * 0.9 + ms * 0.1
                if self.photo is None or (self.photo.width(), self.photo.height()) != img.size:
                    self.photo = ImageTk.PhotoImage(img)
                    self.preview.configure(image=self.photo)
                else:
                    self.photo.paste(img)
                if not self.first_preview:
                    self.first_preview = True
                    log(f"Первый кадр превью готов за {ms:.0f} мс ({w}×{h}). Всё работает.")
                now = time.perf_counter()
                self.frame_times = [x for x in self.frame_times if now - x < 1.0] + [now]
                fps_now = len(self.frame_times) if self.playing else 0
                self.perf_lbl.configure(text=(f"Превью: {fps_now} к/с, " if self.playing else "Превью: ")
                                        + f"кадр на видеокарте {self.render_ms:.1f} мс, {w}×{h}  |  "
                                        + self.gl_name)
        except Exception as ex:
            msg = "Ошибка отрисовки: " + str(ex)
            if self.status_lbl.cget("text") != msg:
                log("ОШИБКА отрисовки:\n" + traceback.format_exc())
            self.status(msg)
        elapsed = (time.perf_counter() - t_start) * 1000
        if self.job is not None:
            delay = 1
        elif self.playing:
            delay = max(1, int(1000 / 60 - elapsed))
        else:
            delay = 30
        self.root.after(delay, self.tick)

    def status(self, text):
        self.status_lbl.configure(text=text)

    # ============================================================== рендер
    def save_png(self):
        p = self.full_params() if (self.keys and self.anim_var.get() and not self.key_edit_dirty) else self.params()
        W, H = C.parse_res(p["out_res"])
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                            initialfile=f"кадр_{self.t:.2f}s.png")
        if not path:
            return
        G.render_png(self.ctx, p, self.feat, self.t, path)
        note = ""
        if p.get("transp_on"):
            note = ("  (с прозрачностью)" if G.is_prores(p) else
                    f"  (на хромакее: {p.get('key_color', 'Зелёный').lower()} фон)")
        self.status("Кадр сохранён: " + path + note)

    def start_render(self):
        if self.job is not None:
            return
        if self.keys and self.key_edit_dirty and self.anim_var.get():
            if not messagebox.askyesno("Ключи", "В панели есть правки, которые не сохранены ни в один ключ — "
                                       "в видео их не будет (анимация идёт по ключам).\n\nВсё равно рендерить?"):
                return
        p = self.full_params()
        s, e = self.clip_range()
        if e - s < 0.1:
            messagebox.showwarning("Фрагмент", "Начало фрагмента за пределами трека.")
            return
        p["clip_len"] = e - s
        nfr = int(round((e - s) * int(p["fps"])))
        prores = G.is_prores(p)
        if not p.get("transp_on"):
            fmt_line = "Формат: MP4 (H.264)."
        elif prores:
            fmt_line = ("Формат: MOV ProRes 4444 с прозрачностью — тяжёлый файл, "
                        f"примерно {max(1, int((e - s) * 10))} МБ.")
        else:
            fmt_line = (f"Формат: MP4 на хромакее ({p.get('key_color', 'Зелёный').lower()} фон) — "
                        "в CapCut: «Удалить фон» → «Хромакей».")
        if not messagebox.askokcancel(
                "Рендер фрагмента",
                f"Будет отрендерено: {fmt_t(s)} – {fmt_t(e)}\n"
                f"Длительность {e - s:.1f} с, {nfr} кадров, {p['out_res']}, {p['fps']} к/с.\n"
                f"{fmt_line}\n\n"
                f"Если отрезок не тот — нажмите «Отмена» и поправьте «Начало» и «Длительность» "
                f"на вкладке «Звук и рендер»."):
            return
        base = os.path.splitext(os.path.basename(self.feat.path))[0] if self.feat.path else "visual"
        ext = ".mov" if prores else ".mp4"
        suffix = "_alpha" if prores else ("_key" if p.get("transp_on") else "")
        path = filedialog.asksaveasfilename(defaultextension=ext,
                                            filetypes=[("Видео MOV" if prores else "Видео MP4", "*" + ext)],
                                            initialfile=f"{base}_{int(s)}s-{int(e)}s{suffix}{ext}")
        if not path:
            return
        if not path.lower().endswith(ext):
            path = os.path.splitext(path)[0] + ext
        self.stop()
        p["clip_start"] = s
        try:
            self.job = G.VideoJob(self.ctx, p, self.feat, path)
        except Exception as ex:
            messagebox.showerror("Ошибка рендера", str(ex))
            return
        self.job_t0 = time.perf_counter()
        self.render_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(value=0, maximum=100)
        log(f"Рендер {fmt_t(s)}–{fmt_t(e)} → {path}")

    def cancel_render(self):
        if self.job is not None:
            self.job.cancel()

    def _job_tick(self):
        """Рисует порцию кадров рендера (~50 мс), чтобы окно оставалось живым."""
        job = self.job
        try:
            i, n = job.step(0.05)
            el = time.perf_counter() - self.job_t0
            self.progress.configure(value=i * 100 / n)
            if i:
                speed = i / max(el, 1e-6) / job.fps
                self.status(f"Рендер: кадр {i} из {n}, осталось ~{fmt_t(el / i * (n - i))} "
                            f"(скорость {speed:.1f}× от реального времени)")
            if job.done:
                ok = job.finish()
                self.job = None
                el = time.perf_counter() - self.job_t0
                msg = (f"Готово за {fmt_t(el)}! Видео сохранено: " + job.path) if ok else "Рендер отменён."
                log(msg)
                self._render_done(msg)
        except Exception as ex:
            self.job = None
            try:
                job.cancel()
                job.finish()
            except Exception:
                pass
            log("ОШИБКА рендера:\n" + traceback.format_exc())
            self._render_done("Ошибка рендера.")
            messagebox.showerror("Ошибка рендера", str(ex))

    def _render_done(self, msg):
        self.progress.configure(value=0)
        self.dirty = True
        self.render_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.status(msg)


def fmt_t(s):
    s = max(0.0, float(s))
    return f"{int(s // 60)}:{s % 60:04.1f}"


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    T.enable_dark_mode()
    root = tk.Tk()
    icon_ico = os.path.join(HERE, "icon.ico")
    icon_png = os.path.join(HERE, "icon.png")
    try:
        if os.name == "nt" and os.path.exists(icon_ico):
            root.iconbitmap(icon_ico)
        elif os.path.exists(icon_png):
            root._icon_img = tk.PhotoImage(file=icon_png)
            root.iconphoto(True, root._icon_img)
    except Exception:
        pass
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    global PANEL_W
    PANEL_W = max(480, min(620, int(sw * 0.26)))          # на большом экране панель пошире
    root.minsize(PREVIEW_BOX[0] + PANEL_W + 40, min(sh - 80, 760))
    root.geometry(f"{min(sw - 60, 1500)}x{min(sh - 100, 900)}+20+20")
    try:
        ctx = G.standalone_ctx()
        info = ctx.info
        log(f"OpenGL: {info.get('GL_VERSION')} | {info.get('GL_VENDOR')} | {info.get('GL_RENDERER')}")
        t0 = time.perf_counter()
        app = App(root, ctx)
        log(f"Окно и шейдеры готовы за {time.perf_counter() - t0:.2f} с")
    except Exception as ex:
        log("ОШИБКА запуска:\n" + traceback.format_exc())
        messagebox.showerror("Ошибка запуска",
                             f"Не удалось запустить отрисовку на видеокарте (нужен OpenGL 3.3).\n\n{ex}\n\n"
                             f"Подробности в файле: {LOG_PATH}")
        root.destroy()
        return

    def on_close():
        if app.job is not None:
            app.job.cancel()
            try:
                app.job.finish()
            except Exception:
                pass
        app._stop_sound()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_close)

    # по умолчанию — развернуть на весь экран; F11 — настоящий полный экран, Esc — выйти из него
    def maximize():
        try:
            if sys.platform.startswith("win") or sys.platform == "darwin":
                root.state("zoomed")
            else:
                root.attributes("-zoomed", True)
        except tk.TclError:
            root.geometry(f"{sw}x{sh}+0+0")

    def toggle_fullscreen(_e=None):
        root.attributes("-fullscreen", not bool(root.attributes("-fullscreen")))
        return "break"

    def leave_fullscreen(_e=None):
        if root.attributes("-fullscreen"):
            root.attributes("-fullscreen", False)
            maximize()

    root.bind("<F11>", toggle_fullscreen)
    root.bind("<Escape>", leave_fullscreen)
    root.title("Ретро-визуализатор   (F11 — полный экран)")
    maximize()
    root.update_idletasks()
    T.apply_dark_titlebar(root)
    log(f"Экран {sw}×{sh}, окно развёрнуто")
    root.mainloop()
    log("Окно закрыто.")


if __name__ == "__main__":
    main()
