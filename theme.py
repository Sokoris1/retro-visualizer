# -*- coding: utf-8 -*-
"""Тёмная тема «Пульт вещания»: палитра, шрифты и стили ttk/tk."""
import os
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

PALETTE = {
    "ink": "#0B0C0D",
    "panel": "#141618",
    "surface": "#1C1F21",
    "surface_hi": "#24282B",
    "line": "#2E3337",
    "line_hi": "#3A4045",
    "text": "#E9E3D6",
    "muted": "#968F83",
    "dim": "#6F6A61",
    "amber": "#F2B544",
    "amber_hi": "#FFD37A",
    "signal": "#D9543F",
    "signal_hi": "#F26A55",
    "preview": "#000000",
    "monitor": "#202427",
}

FONTS = {}


def hex_rgb(value):
    value = str(value).lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def _pick(root, candidates):
    available = set(tkfont.families(root))
    for name in candidates:
        if name in available:
            return name
    return candidates[-1]


def apply_theme(root):
    """Настраивает палитру, шрифты и стили. Можно вызывать несколько раз."""
    p = PALETTE
    body = _pick(root, ["Segoe UI", "Tahoma", "Arial"])
    head = _pick(root, ["Bahnschrift", "Segoe UI Semibold", body])
    mono = _pick(root, ["Cascadia Mono", "Consolas", "Courier New"])
    FONTS.clear()
    FONTS.update({
        "body": (body, 9),
        "body_bold": (body, 9, "bold"),
        "small": (body, 8),
        "head": (head, 10, "bold"),
        "head_small": (head, 9, "bold"),
        "title": (head, 12, "bold"),
        "mono": (mono, 9),
        "mono_small": (mono, 8),
    })

    # Именованные шрифты Tk: их наследуют обычные виджеты.
    for name, spec in {
        "TkDefaultFont": FONTS["body"],
        "TkTextFont": FONTS["body"],
        "TkMenuFont": FONTS["body"],
        "TkHeadingFont": FONTS["head_small"],
        "TkFixedFont": FONTS["mono"],
        "TkCaptionFont": FONTS["body"],
        "TkSmallCaptionFont": FONTS["small"],
        "TkTooltipFont": FONTS["small"],
    }.items():
        try:
            tkfont.nametofont(name, root=root).configure(family=spec[0], size=spec[1])
        except tk.TclError:
            pass

    root.configure(bg=p["ink"])
    # Выпадающие списки и меню — обычные Tk-виджеты, их стилизуем через option database.
    for pattern, value in {
        "*TCombobox*Listbox.background": p["surface"],
        "*TCombobox*Listbox.foreground": p["text"],
        "*TCombobox*Listbox.selectBackground": p["amber"],
        "*TCombobox*Listbox.selectForeground": p["ink"],
        "*Menu.background": p["panel"],
        "*Menu.foreground": p["text"],
        "*Menu.activeBackground": p["surface_hi"],
        "*Menu.activeForeground": p["amber"],
        "*Menu.selectColor": p["amber"],
    }.items():
        root.option_add(pattern, value)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(
        ".", font=FONTS["body"], background=p["panel"], foreground=p["text"],
        fieldbackground=p["surface"], bordercolor=p["line"], lightcolor=p["surface_hi"],
        darkcolor=p["ink"], troughcolor=p["surface"], focuscolor=p["amber_hi"],
    )
    style.configure("TFrame", background=p["panel"])
    style.configure("App.TFrame", background=p["ink"])
    style.configure("Header.TFrame", background=p["ink"])
    style.configure("Panel.TFrame", background=p["panel"])
    style.configure("Monitor.TFrame", background=p["monitor"])
    style.configure("TLabel", background=p["panel"], foreground=p["text"])
    style.configure("App.TLabel", background=p["ink"], foreground=p["text"])
    style.configure("AppMuted.TLabel", background=p["ink"], foreground=p["muted"])
    style.configure("AppDim.TLabel", background=p["ink"], foreground=p["dim"])
    style.configure("Muted.TLabel", background=p["panel"], foreground=p["muted"])
    style.configure("Dim.TLabel", background=p["panel"], foreground=p["dim"])
    style.configure("Small.TLabel", background=p["panel"], foreground=p["muted"], font=FONTS["small"])
    style.configure("Dirty.TLabel", background=p["panel"], foreground=p["amber"], font=FONTS["small"])
    style.configure("Mono.TLabel", background=p["panel"], foreground=p["muted"], font=FONTS["mono_small"])
    style.configure("AppMono.TLabel", background=p["ink"], foreground=p["muted"], font=FONTS["mono_small"])
    style.configure("Title.TLabel", background=p["ink"], foreground=p["text"], font=FONTS["title"])
    style.configure("Subtitle.TLabel", background=p["ink"], foreground=p["muted"], font=FONTS["mono_small"])
    style.configure("Group.TLabelframe", background=p["panel"], bordercolor=p["line"],
                    lightcolor=p["panel"], darkcolor=p["line"], borderwidth=1, relief="solid",
                    padding=(8, 6))
    style.configure("Group.TLabelframe.Label", background=p["panel"], foreground=p["text"],
                    font=FONTS["head_small"], padding=(2, 0))
    style.configure("TSeparator", background=p["line"])

    style.configure("TButton", background=p["surface"], foreground=p["text"],
                    bordercolor=p["line"], lightcolor=p["surface_hi"], darkcolor=p["ink"],
                    relief="flat", padding=(8, 5), font=FONTS["body"])
    style.map("TButton",
              background=[("disabled", p["surface"]), ("pressed", p["surface_hi"]),
                          ("active", p["surface_hi"])],
              foreground=[("disabled", p["dim"]), ("active", p["amber_hi"])],
              bordercolor=[("focus", p["amber"])])
    style.configure("Big.TButton", padding=(12, 7), font=FONTS["body_bold"])
    style.configure("Accent.TButton", background=p["amber"], foreground=p["ink"],
                    bordercolor=p["amber"], lightcolor=p["amber_hi"], darkcolor=p["amber"])
    style.map("Accent.TButton",
              background=[("disabled", p["surface"]), ("pressed", p["amber"]),
                          ("active", p["amber_hi"])],
              foreground=[("disabled", p["dim"]), ("active", p["ink"])])
    style.configure("Record.TButton", background=p["signal"], foreground=p["ink"],
                    bordercolor=p["signal"], lightcolor=p["signal_hi"], darkcolor=p["signal"])
    style.map("Record.TButton",
              background=[("disabled", p["surface"]), ("pressed", p["signal"]),
                          ("active", p["signal_hi"])],
              foreground=[("disabled", p["dim"]), ("active", p["ink"])])
    style.configure("Ghost.TButton", background=p["panel"], foreground=p["muted"],
                    bordercolor=p["line"])
    style.map("Ghost.TButton",
              background=[("active", p["surface"])],
              foreground=[("active", p["text"]), ("disabled", p["dim"])])
    style.configure("Icon.TButton", padding=(4, 3), font=FONTS["mono_small"])

    style.configure("TCheckbutton", background=p["panel"], foreground=p["text"],
                    focuscolor=p["amber_hi"], padding=(2, 2),
                    indicatorbackground=p["surface"], indicatorforeground=p["amber"],
                    indicatorrelief="flat")
    style.map("TCheckbutton",
              background=[("active", p["panel"])],
              foreground=[("active", p["amber_hi"]), ("disabled", p["dim"])],
              indicatorbackground=[("selected", p["amber"])],
              indicatorforeground=[("selected", p["ink"])])
    style.configure("App.TCheckbutton", background=p["ink"], foreground=p["text"],
                    indicatorbackground=p["surface"], indicatorforeground=p["amber"],
                    indicatorrelief="flat")
    style.map("App.TCheckbutton",
              background=[("active", p["ink"])],
              foreground=[("active", p["amber_hi"]), ("disabled", p["dim"])],
              indicatorbackground=[("selected", p["amber"])],
              indicatorforeground=[("selected", p["ink"])])
    style.configure("TRadiobutton", background=p["panel"], foreground=p["text"],
                    indicatorbackground=p["surface"], indicatorforeground=p["amber"])
    style.map("TRadiobutton", background=[("active", p["panel"])],
              foreground=[("active", p["amber_hi"])],
              indicatorbackground=[("selected", p["amber"])],
              indicatorforeground=[("selected", p["ink"])])
    style.configure("Toolbutton", background=p["surface"], foreground=p["muted"],
                    relief="flat", padding=(7, 4), font=FONTS["small"])
    style.map("Toolbutton",
              background=[("selected", p["surface_hi"]), ("active", p["surface_hi"])],
              foreground=[("selected", p["amber"]), ("active", p["text"])])

    style.configure("TNotebook", background=p["panel"], borderwidth=0)
    style.configure("TNotebook.Tab", background=p["ink"], foreground=p["muted"],
                    bordercolor=p["line"], lightcolor=p["panel"], darkcolor=p["ink"],
                    padding=(9, 6), font=FONTS["small"])
    style.map("TNotebook.Tab",
              background=[("selected", p["panel"]), ("active", p["surface"])],
              foreground=[("selected", p["amber"]), ("active", p["text"])])

    style.configure("TCombobox", fieldbackground=p["surface"], background=p["surface"],
                    foreground=p["text"], arrowcolor=p["muted"], bordercolor=p["line"],
                    lightcolor=p["surface_hi"], darkcolor=p["ink"], padding=(6, 3),
                    selectbackground=p["amber"], selectforeground=p["ink"])
    style.map("TCombobox",
              fieldbackground=[("readonly", p["surface"]), ("active", p["surface_hi"])],
              foreground=[("readonly", p["text"])],
              selectbackground=[("readonly", p["surface"])],
              selectforeground=[("readonly", p["text"])])
    style.configure("TEntry", fieldbackground=p["surface"], foreground=p["text"],
                    insertcolor=p["amber"], bordercolor=p["line"],
                    lightcolor=p["surface_hi"], darkcolor=p["ink"], padding=(6, 3),
                    selectbackground=p["amber"], selectforeground=p["ink"])
    style.configure("TSpinbox", fieldbackground=p["surface"], foreground=p["text"],
                    arrowcolor=p["muted"], bordercolor=p["line"],
                    lightcolor=p["surface_hi"], darkcolor=p["ink"], padding=(6, 3),
                    selectbackground=p["amber"], selectforeground=p["ink"])
    style.configure("Vertical.TScrollbar", background=p["panel"], troughcolor=p["ink"],
                    bordercolor=p["panel"], arrowcolor=p["muted"], width=12)
    style.map("Vertical.TScrollbar", background=[("active", p["surface_hi"])])
    style.configure("Horizontal.TScrollbar", background=p["panel"], troughcolor=p["ink"],
                    bordercolor=p["panel"], arrowcolor=p["muted"])
    style.configure("TProgressbar", background=p["amber"], troughcolor=p["surface"],
                    bordercolor=p["line"], lightcolor=p["amber_hi"], darkcolor=p["amber"],
                    thickness=8)
    return PALETTE


def style_scale(scale, on_panel=True):
    p = PALETTE
    scale.configure(
        bg=p["panel"] if on_panel else p["ink"],
        fg=p["text"],
        troughcolor=p["line_hi"],
        activebackground=p["amber_hi"],
        highlightthickness=0,
        bd=0,
        sliderrelief="flat",
        sliderlength=14,
        width=10,
        font=FONTS["small"],
    )
    return scale


def style_color_button(button):
    p = PALETTE
    button.configure(
        relief="flat",
        bd=0,
        highlightthickness=1,
        highlightbackground=p["line"],
        highlightcolor=p["amber_hi"],
        cursor="hand2",
        font=FONTS.get("mono_small", ("Consolas", 8)),
        width=8,
    )
    return button


def paint_color_button(button, value):
    value = str(value)
    r, g, b = hex_rgb(value)
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    fg = PALETTE["ink"] if lum > 0.55 else PALETTE["text"]
    button.configure(bg=value, activebackground=value, fg=fg, activeforeground=fg, text=value)
    return button


def apply_dark_titlebar(root):
    """Тёмный заголовок окна Windows 10/11, чтобы он не выбивался из темы."""
    if os.name != "nt":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        try:
            uxtheme = ctypes.WinDLL("uxtheme")
            uxtheme[104](hwnd, True)          # AllowDarkModeForWindow
        except Exception:
            pass
        value = ctypes.c_int(1)
        for attr in (20, 19):          # DWMWA_USE_IMMERSIVE_DARK_MODE, старый вариант
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass


def enable_dark_mode():
    """Разрешает тёмные заголовки окон до создания Tk-окна (Windows 10/11)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.WinDLL("uxtheme")[135](2)     # SetPreferredAppMode(ForceDark)
    except Exception:
        pass
