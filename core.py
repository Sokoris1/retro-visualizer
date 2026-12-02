# -*- coding: utf-8 -*-
"""
Общее ядро ретро-визуализатора: список параметров, пресеты, анализ звука, 3D-фигуры.
Отрисовка на видеокарте — в gpu.py, окно — в visualizer.py.
"""
import os
import shutil
import subprocess

import numpy as np

# ----------------------------------------------------------------------------
# ffmpeg (идёт вместе с пакетом imageio-ffmpeg, ставить отдельно не нужно)
# ----------------------------------------------------------------------------
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = shutil.which("ffmpeg")


def _popen_kw():
    # на Windows не показывать чёрное окно консоли ffmpeg
    if os.name == "nt":
        return {"creationflags": 0x08000000}
    return {}


SR = 44100          # частота дискретизации для анализа
FEAT_RATE = 60      # сколько раз в секунду считаем характеристики звука
N_BANDS = 48        # полос в спектре


# ============================================================================
#  ПАРАМЕТРЫ (из этого списка окно само строит все крутилки)
# ============================================================================
TABS = [
    ("render", "Звук и рендер"),
    ("bg", "Фон"),
    ("obj", "Объекты"),
    ("obj2", "Ещё объекты"),
    ("obj3", "Сцены"),
    ("sky", "Небо"),
    ("text", "Текст"),
    ("color", "Цвет"),
    ("screen", "VHS / ЭЛТ"),
]

SPEC = []


def P(key, label, kind, default, lo=None, hi=None, step=None, opts=None,
      tab="bg", group=None):
    SPEC.append(dict(key=key, label=label, kind=kind, default=default, lo=lo,
                     hi=hi, step=step, opts=opts, tab=tab, group=group))


BG_TYPES = ["Градиент", "Сетка (синтвейв)", "Звёзды", "Плазма", "Low-poly горы", "Low-poly море",
            "Тестовая таблица", "ТВ-шум", "Однотонный", "Небо"]
SKY_CLOUDS = ["Мягкие", "Low-poly"]
BIRD_FORMS = ["Стая", "Клин"]
BIRD_DIRS = ["Вправо", "Влево"]
LT_MODES = ["На удары", "Случайно", "На удары и случайно"]
MB_BASES = ["Круглый подиум", "Шкатулка с зеркалом"]
MB_POSES = ["Руки над головой", "Руки в стороны", "Одна рука вверх"]
SIL_MODES = ["Мелькает на ударах", "Стоит вдали", "Приближается к концу фрагмента"]
SLATE_KINDS = ["Экстренное оповещение", "Технические неполадки", "Пожалуйста, подождите"]
SHAPES = ["Икосаэдр", "Камень", "Сфера", "Куб", "Алмаз", "Тор", "Пирамида"]
WIRE = ["Нет", "Только каркас", "Заливка + каркас"]
BAR_STYLES = ["Блоки (8-bit)", "Сплошные", "Зеркальные", "Круг"]
PALETTES = ["Нет", "NES", "Game Boy", "PICO-8", "CGA", "C64", "1-бит", "Кровь",
            "Ночное видение", "Синтвейв"]
DITHERS = ["Нет", "Bayer 2×2", "Bayer 4×4", "Bayer 8×8"]
TINTS = ["Нет", "Ч/Б", "Зелёный", "Красный", "Сепия", "Синий"]
RES_PILLAR = "1920x1080 · 4:3 с полосами по бокам"
RESOLUTIONS = ["1920x1080 · 16:9", "1280x720 · 16:9", "2560x1440 · 16:9 (2K)", "3840x2160 · 16:9 (4K)",
               "1440x1080 · 4:3", "960x720 · 4:3", "640x480 · 4:3 (размер VHS)", RES_PILLAR,
               "1080x1920 · 9:16 (Reels, TikTok, Shorts)", "1080x1350 · 4:5 (Instagram)", "1080x1080 · 1:1",
               "1920x816 · 2.35:1 (кино)"]
VID_MODES = ["Нет", "Подложка под эффектами", "Подложка чистая (визуализация поверх)", "Телевизор в комнате"]
VID_FIT = ["Заполнить кадр (обрезать края)", "Вписать целиком (с полосами)"]
FRAG_IN = ["Нет — сразу", "Мерцает (сигнал ловится)", "Плавно проявляется"]
FRAG_OUT = ["Нет — до конца", "Мерцает (сигнал пропадает)", "Плавно гаснет"]
TRANSP_FORMATS = ["Хромакей MP4 (для CapCut)", "MOV ProRes 4444 (настоящая прозрачность)"]
KEY_COLOR_NAMES = ["Зелёный", "Синий", "Пурпурный"]
SUN_STYLES = ["Клинья", "Тонкие лучи", "8-bit", "Затмение"]
TUNNEL_SHAPES = ["Квадрат", "Круг", "Шестиугольник", "Треугольник"]
TUNNEL_MODES = ["Контуры", "Заливка (шахматка)"]
RING_SHAPES = ["Круг", "Квадрат", "Ромб", "Шестиугольник"]
EYE_LOOK = ["Бегает по ударам", "Плавно блуждает", "Смотрит в камеру"]
WEATHER = ["Снег", "Дождь", "Пепел", "Искры"]
TEXT_ALIGN = ["По центру", "По левому краю", "По правому краю"]
TEXT_MOTION = ["Стоит", "Лента по горизонтали", "Лента по вертикали", "Маятник по горизонтали",
               "Маятник по вертикали", "Отскок от краёв", "Блуждание"]
TEXT_DIR = ["Влево / вверх", "Вправо / вниз"]
TEXT_IN = ["Нет — сразу весь", "Втекает потоком с края", "Проявляется на месте"]
TEXT_OUT = ["Нет — до конца", "Утекает за край", "Гаснет на месте"]
TEXT_ORDER = ["По порядку", "В обратном порядке", "От центра к краям", "Вразнобой"]
BONE_TYPES = ["Кости", "Черепа", "Игральные кости", "Всё вперемешку"]
BONE_STYLES = ["Low poly 3D", "Плоские 2D"]
BONE_MOTION = ["Падают сверху", "Летят на зрителя", "Кружат вокруг центра", "Разлетаются на удар"]

# --- Звук и рендер
g = "Звук"
P("audio_gain", "Чувствительность к звуку", "float", 1.0, 0.2, 4.0, 0.05, tab="render", group=g)
g = "Фрагмент для рендера"
P("clip_start", "Начало, сек", "num", 0.0, 0, 36000, 0.5, tab="render", group=g)
P("clip_len", "Длительность, сек", "num", 10.0, 0.5, 3600, 0.5, tab="render", group=g)
P("fps", "Кадров в секунду", "choice", "30", opts=["24", "25", "30", "50", "60"], tab="render", group=g)
P("out_res", "Разрешение", "choice", "1920x1080 · 16:9", opts=RESOLUTIONS, tab="render", group=g)
P("with_audio", "Вшить звук в MP4", "bool", True, tab="render", group=g)
P("audio_volume", "Громкость звука в MP4, %", "int", 100, 0, 200, 5, tab="render", group=g)
P("seed", "Сид случайностей (вариации)", "int", 1, 0, 999, 1, tab="render", group=g)
g = "Появление и уход всего фрагмента"
P("frag_in", "Как появляется", "choice", FRAG_IN[0], opts=FRAG_IN, tab="render", group=g)
P("frag_in_len", "Длительность появления, с", "float", 1.0, 0.1, 6.0, 0.05, tab="render", group=g)
P("frag_out", "Как уходит", "choice", FRAG_OUT[0], opts=FRAG_OUT, tab="render", group=g)
P("frag_out_len", "Длительность ухода, с", "float", 1.0, 0.1, 6.0, 0.05, tab="render", group=g)

# --- Фон
g = "Прозрачный фон"
P("transp_on", "Прозрачный фон (без фона, только объекты и текст)", "bool", False, group=g)
P("transp_format", "Формат при рендере", "choice", "Хромакей MP4 (для CapCut)", opts=TRANSP_FORMATS, group=g)
P("key_color", "Цвет хромакея", "choice", "Зелёный", opts=KEY_COLOR_NAMES, group=g)
g = "Видео концерта"
P("vid_bg", "Как использовать видео", "choice", VID_MODES[0], opts=VID_MODES, group=g)
P("vid_path", "Файл видео (пусто — загруженный кнопкой «Загрузить звук / видео»)", "file", "", group=g)
P("vid_offset", "Сдвиг видео относительно звука, с", "float", 0.0, -10.0, 10.0, 0.04, group=g)
P("vid_fit", "Кадрирование", "choice", VID_FIT[0], opts=VID_FIT, group=g)
P("vid_bright", "Яркость видео", "float", 1.0, 0.1, 1.6, 0.01, group=g)
P("vid_cam", "Движение камеры (телевизор)", "float", 1.0, 0.0, 2.5, 0.05, group=g)
P("vid_glow", "Свет экрана на комнату (телевизор)", "float", 1.0, 0.0, 2.5, 0.05, group=g)
P("vid_room", "Цвет комнаты (телевизор)", "color", "#2a2622", group=g)
g = "Фон"
P("bg_type", "Тип фона", "choice", "Градиент", opts=BG_TYPES, group=g)
P("bg_color1", "Цвет 1 (верх / небо)", "color", "#0a0014", group=g)
P("bg_color2", "Цвет 2 (низ / горизонт)", "color", "#3a0a4a", group=g)
P("bg_speed", "Скорость движения", "float", 1.0, 0.0, 5.0, 0.05, group=g)
P("bg_react", "Реакция на бас", "float", 0.5, 0.0, 2.0, 0.05, group=g)
P("horizon", "Высота горизонта", "float", 0.55, 0.2, 0.85, 0.01, group=g)
g = "Сетка и солнце"
P("grid_color", "Цвет сетки", "color", "#ff2fd0", group=g)
P("sun_on", "Солнце (для сетки и гор)", "bool", True, group=g)
P("sun_color1", "Солнце: верх", "color", "#ffd319", group=g)
P("sun_color2", "Солнце: низ", "color", "#ff2975", group=g)
g = "Low-poly горы"
P("terrain_color1", "Цвет низин", "color", "#1b3a2a", group=g)
P("terrain_color2", "Цвет вершин", "color", "#c9b37e", group=g)
P("terrain_height", "Высота гор", "float", 1.0, 0.0, 3.0, 0.05, group=g)
P("fog", "Туман", "float", 0.6, 0.0, 1.0, 0.01, group=g)
P("terrain_wire", "Каркас", "choice", "Нет", opts=WIRE, group=g)
P("terrain_wire_color", "Цвет каркаса", "color", "#000000", group=g)
P("terrain_trees", "Деревья (лес), густота", "float", 0.0, 0.0, 1.0, 0.01, group=g)
P("tree_color", "Цвет деревьев", "color", "#1f4d2b", group=g)
g = "Low-poly море"
P("sea_color1", "Цвет глубины", "color", "#0b2340", group=g)
P("sea_color2", "Цвет гребней", "color", "#4fb3cf", group=g)
P("sea_wave", "Высота волн", "float", 1.0, 0.0, 3.0, 0.05, group=g)
g = "Звёзды и плазма"
P("star_count", "Количество звёзд", "int", 300, 30, 1500, 10, group=g)
P("star_color", "Цвет звёзд", "color", "#ffffff", group=g)
P("plasma_scale", "Масштаб плазмы", "float", 1.0, 0.2, 4.0, 0.05, group=g)
P("plasma_hue", "Оттенок плазмы", "float", 0.0, 0.0, 1.0, 0.01, group=g)

# --- Объекты
g = "Спектр"
P("bars_on", "Показать спектр", "bool", False, tab="obj", group=g)
P("bars_style", "Стиль", "choice", "Блоки (8-bit)", opts=BAR_STYLES, tab="obj", group=g)
P("bars_count", "Количество столбиков", "int", 24, 6, 64, 1, tab="obj", group=g)
P("bars_height", "Высота", "float", 0.45, 0.05, 1.0, 0.01, tab="obj", group=g)
P("bars_width", "Ширина (доля экрана)", "float", 0.8, 0.1, 1.0, 0.01, tab="obj", group=g)
P("bars_y", "Положение по вертикали", "float", 0.92, 0.0, 1.0, 0.01, tab="obj", group=g)
P("bars_color1", "Цвет тихих", "color", "#00ff66", tab="obj", group=g)
P("bars_color2", "Цвет громких", "color", "#ff2040", tab="obj", group=g)
g = "Осциллограф (волна)"
P("wave_on", "Показать волну", "bool", False, tab="obj", group=g)
P("wave_color", "Цвет", "color", "#ffffff", tab="obj", group=g)
P("wave_amp", "Размах", "float", 0.25, 0.02, 1.0, 0.01, tab="obj", group=g)
P("wave_y", "Положение по вертикали", "float", 0.5, 0.0, 1.0, 0.01, tab="obj", group=g)
P("wave_thick", "Толщина", "int", 2, 1, 8, 1, tab="obj", group=g)
g = "3D-фигура (low poly)"
P("poly_on", "Показать фигуру", "bool", False, tab="obj", group=g)
P("poly_shape", "Форма", "choice", "Икосаэдр", opts=SHAPES, tab="obj", group=g)
P("poly_count", "Копий по кругу", "int", 1, 1, 6, 1, tab="obj", group=g)
P("poly_size", "Размер", "float", 0.3, 0.05, 1.0, 0.01, tab="obj", group=g)
P("poly_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj", group=g)
P("poly_y", "Положение Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj", group=g)
P("poly_spin", "Скорость вращения", "float", 0.5, 0.0, 3.0, 0.05, tab="obj", group=g)
P("poly_pulse", "Пульсация на удар", "float", 0.5, 0.0, 2.0, 0.05, tab="obj", group=g)
P("poly_spikes", "Колючесть от верхов", "float", 0.0, 0.0, 1.0, 0.01, tab="obj", group=g)
P("poly_color", "Цвет", "color", "#3fa9f5", tab="obj", group=g)
P("poly_wire", "Каркас", "choice", "Нет", opts=WIRE, tab="obj", group=g)
P("poly_wire_color", "Цвет каркаса", "color", "#ffffff", tab="obj", group=g)
P("poly_video", "Видео концерта на гранях", "bool", False, tab="obj", group=g)
g = "Частицы на удар"
P("part_on", "Показать частицы", "bool", False, tab="obj", group=g)
P("part_count", "Частиц на удар", "int", 40, 5, 200, 1, tab="obj", group=g)
P("part_speed", "Скорость разлёта", "float", 1.0, 0.1, 3.0, 0.05, tab="obj", group=g)
P("part_gravity", "Гравитация", "float", 0.5, 0.0, 2.0, 0.05, tab="obj", group=g)
P("part_size", "Размер", "int", 2, 1, 8, 1, tab="obj", group=g)
P("part_color", "Цвет", "color", "#ffe066", tab="obj", group=g)
g = "Логотип / картинка"
P("logo_on", "Показать картинку", "bool", False, tab="obj", group=g)
P("logo_path", "Файл (PNG с прозрачностью)", "file", "", tab="obj", group=g)
P("logo_size", "Размер", "float", 0.35, 0.05, 1.0, 0.01, tab="obj", group=g)
P("logo_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj", group=g)
P("logo_y", "Положение Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj", group=g)
P("logo_pulse", "Пульсация на удар", "float", 0.3, 0.0, 2.0, 0.05, tab="obj", group=g)
P("logo_shake", "Тряска на удар", "float", 0.3, 0.0, 2.0, 0.05, tab="obj", group=g)

# --- Ещё объекты
g = "Солнце с лучами"
P("sun2_on", "Показать солнце", "bool", False, tab="obj2", group=g)
P("sun2_style", "Стиль", "choice", "Клинья", opts=SUN_STYLES, tab="obj2", group=g)
P("sun2_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("sun2_y", "Положение Y", "float", 0.42, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("sun2_size", "Размер диска", "float", 0.16, 0.03, 0.5, 0.005, tab="obj2", group=g)
P("sun2_color1", "Цвет центра", "color", "#fff3b0", tab="obj2", group=g)
P("sun2_color2", "Цвет края", "color", "#ff7a2f", tab="obj2", group=g)
P("sun2_rays", "Количество лучей", "int", 16, 4, 72, 1, tab="obj2", group=g)
P("sun2_ray_len", "Длина лучей", "float", 0.7, 0.0, 3.0, 0.05, tab="obj2", group=g)
P("sun2_ray_width", "Ширина лучей", "float", 0.5, 0.05, 1.0, 0.01, tab="obj2", group=g)
P("sun2_ray_color", "Цвет лучей", "color", "#ffc94a", tab="obj2", group=g)
P("sun2_spin", "Вращение лучей", "float", 0.15, -2.0, 2.0, 0.05, tab="obj2", group=g)
P("sun2_spectrum", "Лучи от спектра", "float", 0.6, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("sun2_pulse", "Пульсация на удар", "float", 0.5, 0.0, 2.0, 0.05, tab="obj2", group=g)
P("sun2_glow", "Сияние вокруг", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("sun2_clip", "Садится за горизонт", "bool", False, tab="obj2", group=g)
g = "Туннель"
P("tun_on", "Показать туннель", "bool", False, tab="obj2", group=g)
P("tun_shape", "Форма", "choice", "Квадрат", opts=TUNNEL_SHAPES, tab="obj2", group=g)
P("tun_mode", "Вид", "choice", "Контуры", opts=TUNNEL_MODES, tab="obj2", group=g)
P("tun_count", "Колец", "int", 18, 4, 48, 1, tab="obj2", group=g)
P("tun_speed", "Скорость полёта", "float", 1.0, 0.0, 4.0, 0.05, tab="obj2", group=g)
P("tun_react", "Ускорение от баса", "float", 0.6, 0.0, 2.0, 0.05, tab="obj2", group=g)
P("tun_twist", "Закрутка", "float", 0.15, -1.0, 1.0, 0.01, tab="obj2", group=g)
P("tun_thick", "Толщина линий", "float", 0.3, 0.05, 1.0, 0.01, tab="obj2", group=g)
P("tun_x", "Центр X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("tun_y", "Центр Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("tun_color1", "Цвет 1", "color", "#29adff", tab="obj2", group=g)
P("tun_color2", "Цвет 2", "color", "#ff004d", tab="obj2", group=g)
g = "Ударные волны"
P("ring_on", "Показать волны", "bool", False, tab="obj2", group=g)
P("ring_shape", "Форма", "choice", "Круг", opts=RING_SHAPES, tab="obj2", group=g)
P("ring_x", "Центр X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("ring_y", "Центр Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("ring_speed", "Скорость расхождения", "float", 1.0, 0.2, 3.0, 0.05, tab="obj2", group=g)
P("ring_thick", "Толщина", "float", 0.5, 0.05, 1.0, 0.01, tab="obj2", group=g)
P("ring_color", "Цвет", "color", "#ffffff", tab="obj2", group=g)
g = "Глаз"
P("eye_on", "Показать глаз", "bool", False, tab="obj2", group=g)
P("eye_count", "Количество глаз", "int", 1, 1, 9, 1, tab="obj2", group=g)
P("eye_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("eye_y", "Положение Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("eye_size", "Размер", "float", 0.35, 0.05, 1.0, 0.01, tab="obj2", group=g)
P("eye_look", "Взгляд", "choice", "Бегает по ударам", opts=EYE_LOOK, tab="obj2", group=g)
P("eye_blink", "Моргание", "float", 0.3, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("eye_dilate", "Зрачок расширяется от баса", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("eye_iris", "Цвет радужки", "color", "#5a8f4e", tab="obj2", group=g)
P("eye_white", "Цвет белка", "color", "#e8e2d0", tab="obj2", group=g)
P("eye_veins", "Покраснение", "float", 0.2, 0.0, 1.0, 0.01, tab="obj2", group=g)
g = "Летающие кости"
P("bone_on", "Показать кости", "bool", False, tab="obj2", group=g)
P("bone_type", "Что летает", "choice", "Кости", opts=BONE_TYPES, tab="obj2", group=g)
P("bone_style", "Вид костей скелета", "choice", "Low poly 3D", opts=BONE_STYLES, tab="obj2", group=g)
P("bone_wire", "Каркас (для 3D)", "choice", "Нет", opts=WIRE, tab="obj2", group=g)
P("bone_motion", "Как летают", "choice", "Падают сверху", opts=BONE_MOTION, tab="obj2", group=g)
P("bone_count", "Количество (на удар — для «Разлетаются»)", "int", 24, 1, 150, 1, tab="obj2", group=g)
P("bone_size", "Размер", "float", 0.12, 0.03, 0.5, 0.005, tab="obj2", group=g)
P("bone_speed", "Скорость", "float", 1.0, 0.0, 4.0, 0.05, tab="obj2", group=g)
P("bone_spin", "Вращение", "float", 1.0, 0.0, 5.0, 0.05, tab="obj2", group=g)
P("bone_react", "Ускорение от баса", "float", 0.5, 0.0, 2.0, 0.05, tab="obj2", group=g)
P("bone_pulse", "Пульсация на удар", "float", 0.3, 0.0, 2.0, 0.05, tab="obj2", group=g)
P("bone_x", "Центр X (для полёта, кружения, взрыва)", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("bone_y", "Центр Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj2", group=g)
P("bone_color", "Цвет", "color", "#ece3c8", tab="obj2", group=g)
P("bone_outline", "Цвет контура / каркаса / глазниц", "color", "#1a1410", tab="obj2", group=g)
g = "Осадки"
P("wx_on", "Показать осадки", "bool", False, tab="obj2", group=g)
P("wx_type", "Тип", "choice", "Снег", opts=WEATHER, tab="obj2", group=g)
P("wx_count", "Количество", "int", 200, 20, 1500, 10, tab="obj2", group=g)
P("wx_speed", "Скорость", "float", 1.0, 0.1, 4.0, 0.05, tab="obj2", group=g)
P("wx_wind", "Ветер", "float", 0.2, -2.0, 2.0, 0.05, tab="obj2", group=g)
P("wx_react", "Ускорение от баса", "float", 0.3, 0.0, 2.0, 0.05, tab="obj2", group=g)
P("wx_size", "Размер", "float", 1.0, 0.3, 4.0, 0.05, tab="obj2", group=g)
P("wx_color", "Цвет", "color", "#ffffff", tab="obj2", group=g)

# --- Сцены
g = "Балерина (музыкальная шкатулка)"
P("mb_on", "Показать балерину", "bool", False, tab="obj3", group=g)
P("mb_base", "На чём стоит", "choice", MB_BASES[0], opts=MB_BASES, tab="obj3", group=g)
P("mb_pose", "Поза рук", "choice", MB_POSES[0], opts=MB_POSES, tab="obj3", group=g)
P("mb_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("mb_y", "Положение Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("mb_size", "Размер", "float", 0.8, 0.1, 2.0, 0.01, tab="obj3", group=g)
P("mb_speed", "Скорость вращения", "float", 1.0, 0.0, 3.0, 0.05, tab="obj3", group=g)
P("mb_broken", "Сломанный завод (рывки, замирания)", "float", 0.0, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("mb_bounce", "Подпрыгивает на удар", "float", 0.3, 0.0, 2.0, 0.05, tab="obj3", group=g)
P("mb_cam", "Покачивание камеры", "float", 0.5, 0.0, 2.0, 0.05, tab="obj3", group=g)
P("mb_spot", "Луч прожектора сверху", "bool", True, tab="obj3", group=g)
P("mb_lid", "Открытая крышка с зеркалом (для шкатулки)", "bool", True, tab="obj3", group=g)
P("mb_box_color", "Цвет подиума / шкатулки", "color", "#4a2a5e", tab="obj3", group=g)
P("mb_velvet", "Цвет бархата", "color", "#8c1c2e", tab="obj3", group=g)
P("mb_dancer", "Цвет платья балерины", "color", "#f4c9d6", tab="obj3", group=g)
P("mb_gold", "Цвет золотой отделки", "color", "#d8b04a", tab="obj3", group=g)
P("mb_wire", "Каркас", "choice", "Нет", opts=WIRE, tab="obj3", group=g)
g = "Low-poly череп"
P("sk_on", "Показать череп", "bool", False, tab="obj3", group=g)
P("sk_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("sk_y", "Положение Y", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("sk_size", "Размер", "float", 0.45, 0.1, 1.5, 0.01, tab="obj3", group=g)
P("sk_spin", "Вращение", "float", 0.4, 0.0, 3.0, 0.05, tab="obj3", group=g)
P("sk_jaw", "Щёлкает челюстью на удар", "float", 0.6, 0.0, 1.5, 0.05, tab="obj3", group=g)
P("sk_color", "Цвет кости", "color", "#e9e1cc", tab="obj3", group=g)
P("sk_eyes", "Цвет свечения глазниц", "color", "#ff3a10", tab="obj3", group=g)
P("sk_glow", "Глазницы светятся от баса", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("sk_wire", "Каркас", "choice", "Нет", opts=WIRE, tab="obj3", group=g)
g = "Голова-статуя"
P("bu_on", "Показать статую", "bool", False, tab="obj3", group=g)
P("bu_x", "Положение X", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("bu_y", "Положение Y", "float", 0.55, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("bu_size", "Размер", "float", 0.6, 0.1, 1.5, 0.01, tab="obj3", group=g)
P("bu_spin", "Вращение", "float", 0.3, 0.0, 3.0, 0.05, tab="obj3", group=g)
P("bu_glitch", "Срезы-глитч на удар", "float", 0.4, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("bu_color", "Цвет мрамора", "color", "#e7e2d9", tab="obj3", group=g)
P("bu_wire", "Каркас", "choice", "Нет", opts=WIRE, tab="obj3", group=g)
g = "Силуэт (analog horror)"
P("sil_on", "Показать силуэт", "bool", False, tab="obj3", group=g)
P("sil_mode", "Как появляется", "choice", SIL_MODES[0], opts=SIL_MODES, tab="obj3", group=g)
P("sil_chance", "Вероятность на удар", "float", 0.35, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("sil_x", "Положение X (вдали / приближается)", "float", 0.72, 0.0, 1.0, 0.01, tab="obj3", group=g)
P("sil_size", "Размер", "float", 0.6, 0.1, 1.5, 0.01, tab="obj3", group=g)
P("sil_color", "Цвет", "color", "#050505", tab="obj3", group=g)
P("sil_eyes", "Светящиеся глаза", "bool", False, tab="obj3", group=g)
P("sil_glitch", "Рваные помехи", "float", 0.5, 0.0, 1.0, 0.01, tab="obj3", group=g)
g = "Камера наблюдения"
P("cctv_on", "Показать интерфейс камеры", "bool", False, tab="obj3", group=g)
P("cctv_name", "Название камеры", "text", "CAM 04 — КОРИДОР", tab="obj3", group=g)
P("cctv_date", "Дата", "text", "2026-11-02", tab="obj3", group=g)
P("cctv_time", "Время начала (ЧЧ:ММ:СС)", "text", "03:14:07", tab="obj3", group=g)
P("cctv_fps", "Кадров в секунду камеры (0 — как у видео)", "int", 12, 0, 30, 1, tab="obj3", group=g)
P("cctv_mono", "Чёрно-белая картинка", "bool", True, tab="obj3", group=g)
P("cctv_motion", "«ДВИЖЕНИЕ ОБНАРУЖЕНО» на ударах", "bool", True, tab="obj3", group=g)
g = "Заставка эфира (на весь кадр)"
P("slate_on", "Показать заставку", "bool", False, tab="obj3", group=g)
P("slate_kind", "Вид", "choice", SLATE_KINDS[0], opts=SLATE_KINDS, tab="obj3", group=g)
P("slate_title", "Заголовок (пусто — стандартный)", "text", "", tab="obj3", group=g)
P("slate_text", "Текст ( | — новая строка, пусто — стандартный)", "text", "", tab="obj3", group=g)
P("slate_color", "Цвет акцента", "color", "#c40000", tab="obj3", group=g)
P("slate_blink", "Мигающий заголовок", "bool", True, tab="obj3", group=g)

# --- Небо
g = "Небо (фон «Небо» на вкладке «Фон»)"
P("sky_tod", "Время суток: 0 ночь · 0.5 закат/рассвет · 1 день", "float", 0.0, 0.0, 1.0, 0.01, tab="sky", group=g)
P("sky_cloud", "Облачность", "float", 0.5, 0.0, 1.0, 0.01, tab="sky", group=g)
P("sky_style", "Облака", "choice", SKY_CLOUDS[0], opts=SKY_CLOUDS, tab="sky", group=g)
P("sky_scale", "Размер облаков", "float", 1.0, 0.3, 3.0, 0.05, tab="sky", group=g)
P("sky_facet", "Размер граней (low-poly)", "float", 1.0, 0.3, 3.0, 0.05, tab="sky", group=g)
P("sky_wind", "Ветер (скорость облаков)", "float", 0.4, -3.0, 3.0, 0.05, tab="sky", group=g)
P("sky_react", "Реакция на музыку", "float", 0.6, 0.0, 2.0, 0.05, tab="sky", group=g)
P("sky_lum_x", "Луна / солнце: X", "float", 0.7, 0.0, 1.0, 0.01, tab="sky", group=g)
P("sky_lum_y", "Луна / солнце: Y", "float", 0.24, 0.0, 1.0, 0.01, tab="sky", group=g)
P("sky_lum_size", "Размер луны / солнца", "float", 1.0, 0.0, 3.0, 0.05, tab="sky", group=g)
P("sky_glow", "Свечение сквозь облака", "float", 1.0, 0.0, 2.5, 0.05, tab="sky", group=g)
P("sky_stars", "Звёзды", "float", 1.0, 0.0, 2.5, 0.05, tab="sky", group=g)
P("sky_moon_color", "Цвет луны", "color", "#e6ecff", tab="sky", group=g)
P("sky_sun_color", "Цвет солнца", "color", "#fff0c8", tab="sky", group=g)
P("sky_tint", "Оттенок неба", "color", "#ff3030", tab="sky", group=g)
P("sky_tint_amt", "Сила оттенка", "float", 0.0, 0.0, 1.0, 0.01, tab="sky", group=g)
P("sky_land", "Это небо и за low-poly горами / морем", "bool", False, tab="sky", group=g)
g = "Северное сияние"
P("aur_on", "Показать сияние", "bool", False, tab="sky", group=g)
P("aur_int", "Яркость", "float", 1.0, 0.0, 2.5, 0.05, tab="sky", group=g)
P("aur_y", "Высота нижнего края", "float", 0.42, 0.05, 0.95, 0.01, tab="sky", group=g)
P("aur_speed", "Скорость колыхания", "float", 1.0, 0.0, 4.0, 0.05, tab="sky", group=g)
P("aur_react", "Реакция на музыку", "float", 0.8, 0.0, 2.0, 0.05, tab="sky", group=g)
P("aur_color1", "Цвет снизу", "color", "#38ff9c", tab="sky", group=g)
P("aur_color2", "Цвет сверху", "color", "#a85cff", tab="sky", group=g)
g = "Падающие звёзды"
P("ss_on", "Показать падающие звёзды", "bool", False, tab="sky", group=g)
P("ss_rate", "Сколько за 10 секунд", "float", 4.0, 0.0, 30.0, 0.5, tab="sky", group=g)
P("ss_kick", "Ещё и на удары", "bool", False, tab="sky", group=g)
P("ss_speed", "Скорость", "float", 1.0, 0.3, 3.0, 0.05, tab="sky", group=g)
P("ss_len", "Длина хвоста", "float", 1.0, 0.2, 3.0, 0.05, tab="sky", group=g)
P("ss_color", "Цвет", "color", "#ffffff", tab="sky", group=g)
g = "Птицы"
P("bird_on", "Показать птиц", "bool", False, tab="sky", group=g)
P("bird_form", "Построение", "choice", BIRD_FORMS[0], opts=BIRD_FORMS, tab="sky", group=g)
P("bird_count", "Количество", "int", 14, 1, 80, 1, tab="sky", group=g)
P("bird_size", "Размер", "float", 1.0, 0.3, 4.0, 0.05, tab="sky", group=g)
P("bird_speed", "Скорость полёта", "float", 1.0, 0.0, 4.0, 0.05, tab="sky", group=g)
P("bird_dir", "Направление", "choice", BIRD_DIRS[0], opts=BIRD_DIRS, tab="sky", group=g)
P("bird_y", "Высота полёта", "float", 0.35, 0.0, 1.0, 0.01, tab="sky", group=g)
P("bird_react", "Взмахи крыльев от музыки", "float", 0.6, 0.0, 2.0, 0.05, tab="sky", group=g)
P("bird_color", "Цвет", "color", "#15161c", tab="sky", group=g)
g = "Молнии"
P("lt_on", "Показать молнии", "bool", False, tab="sky", group=g)
P("lt_mode", "Когда сверкают", "choice", LT_MODES[0], opts=LT_MODES, tab="sky", group=g)
P("lt_every", "На каждый N-й удар", "int", 4, 1, 16, 1, tab="sky", group=g)
P("lt_rate", "Сколько за 10 секунд (случайно)", "float", 2.0, 0.0, 20.0, 0.5, tab="sky", group=g)
P("lt_int", "Яркость вспышки", "float", 1.0, 0.0, 2.5, 0.05, tab="sky", group=g)
P("lt_bolt", "Рисовать разряд", "bool", True, tab="sky", group=g)
P("lt_color", "Цвет", "color", "#d6e2ff", tab="sky", group=g)

# --- Текст
TEXT_LAYERS = 3


def TK(i, name):
    """Ключ параметра надписи i (1..3). У первой — старые имена, чтобы открывались прежние настройки."""
    if name == "font":
        return "font_path" if i == 1 else f"t{i}_font"
    return ("text_" if i == 1 else f"t{i}_") + name


for _i, (_val, _y) in enumerate([("НАЗВАНИЕ ГРУППЫ", 0.5), ("LIVE", 0.25), ("ТРЕТЬЯ НАДПИСЬ", 0.75)], start=1):
    g = f"Надпись {_i} · Текст"
    P(TK(_i, "on"), "Показать надпись", "bool", False, tab="text", group=g)
    P(TK(_i, "value"), "Текст ( | — новая строка)", "text", _val, tab="text", group=g)
    P(TK(_i, "font"), "Свой шрифт .ttf (необязательно)" + (" — также для VHS-интерфейса и строки" if _i == 1 else ""),
      "file", "", tab="text", group=g)
    P(TK(_i, "size"), "Размер", "float", 0.08, 0.02, 0.3, 0.005, tab="text", group=g)
    P(TK(_i, "color"), "Цвет", "color", "#ffffff", tab="text", group=g)
    P(TK(_i, "stroke"), "Обводка, толщина (0 — выкл)", "int", 0, 0, 8, 1, tab="text", group=g)
    P(TK(_i, "stroke_color"), "Цвет обводки", "color", "#000000", tab="text", group=g)
    P(TK(_i, "box"), "Плашка под текстом", "bool", False, tab="text", group=g)
    P(TK(_i, "box_color"), "Цвет плашки", "color", "#000000", tab="text", group=g)
    P(TK(_i, "x"), "Положение по горизонтали", "float", 0.5, 0.0, 1.0, 0.01, tab="text", group=g)
    P(TK(_i, "y"), "Положение по вертикали", "float", _y, 0.0, 1.0, 0.01, tab="text", group=g)
    P(TK(_i, "align"), "Выравнивание", "choice", "По центру", opts=TEXT_ALIGN, tab="text", group=g)
    g = f"Надпись {_i} · Движение"
    P(TK(_i, "motion"), "Движение", "choice", "Стоит", opts=TEXT_MOTION, tab="text", group=g)
    P(TK(_i, "speed"), "Скорость", "float", 1.0, 0.0, 4.0, 0.05, tab="text", group=g)
    P(TK(_i, "dir"), "Направление", "choice", "Влево / вверх", opts=TEXT_DIR, tab="text", group=g)
    P(TK(_i, "rows"), "Рядов (для лент)", "int", 1, 1, 9, 1, tab="text", group=g)
    P(TK(_i, "alt"), "Соседние ряды — в обратную сторону", "bool", True, tab="text", group=g)
    P(TK(_i, "row_gap"), "Расстояние между рядами", "float", 1.3, 0.6, 4.0, 0.05, tab="text", group=g)
    P(TK(_i, "rep_gap"), "Промежуток между повторами", "float", 1.5, 0.0, 10.0, 0.1, tab="text", group=g)
    P(TK(_i, "angle"), "Наклон, градусы", "float", 0.0, -60.0, 60.0, 0.5, tab="text", group=g)
    P(TK(_i, "amp"), "Размах (маятник, блуждание)", "float", 0.5, 0.0, 1.0, 0.01, tab="text", group=g)
    g = f"Надпись {_i} · Появление и уход"
    P(TK(_i, "intro"), "Как появляется", "choice", TEXT_IN[0], opts=TEXT_IN, tab="text", group=g)
    P(TK(_i, "outro"), "Как уходит", "choice", TEXT_OUT[0], opts=TEXT_OUT, tab="text", group=g)
    P(TK(_i, "order"), "Очерёдность рядов", "choice", TEXT_ORDER[0], opts=TEXT_ORDER, tab="text", group=g)
    P(TK(_i, "stagger"), "Задержка между рядами, с", "float", 0.3, 0.0, 3.0, 0.05, tab="text", group=g)
    P(TK(_i, "trans_len"), "Длительность проявления / угасания, с", "float", 0.6, 0.1, 3.0, 0.05,
      tab="text", group=g)
    P(TK(_i, "in_delay"), "Появиться позже начала фрагмента на, с", "float", 0.0, 0.0, 30.0, 0.1,
      tab="text", group=g)
    P(TK(_i, "out_early"), "Уйти раньше конца фрагмента на, с", "float", 0.0, 0.0, 30.0, 0.1,
      tab="text", group=g)
    g = f"Надпись {_i} · Эффекты"
    P(TK(_i, "flicker"), "Мерцание", "float", 0.0, 0.0, 1.0, 0.01, tab="text", group=g)
    P(TK(_i, "shake"), "Тряска на удар", "float", 0.0, 0.0, 2.0, 0.05, tab="text", group=g)
    P(TK(_i, "glitch"), "Глитч букв на удар", "float", 0.0, 0.0, 1.0, 0.01, tab="text", group=g)
    P(TK(_i, "typewriter"), "Печатная машинка (символов/с, 0 — выкл)", "float", 0.0, 0.0, 30.0, 0.5,
      tab="text", group=g)
g = "Бегущая строка"
P("tick_on", "Показать бегущую строку", "bool", False, tab="text", group=g)
P("tick_text", "Текст", "text", "ЭКСТРЕННОЕ ОПОВЕЩЕНИЕ • ОСТАВАЙТЕСЬ ДОМА • НЕ СМОТРИТЕ В ОКНА",
  tab="text", group=g)
P("tick_y", "Положение по вертикали", "float", 0.88, 0.0, 1.0, 0.01, tab="text", group=g)
P("tick_size", "Размер", "float", 0.05, 0.02, 0.15, 0.005, tab="text", group=g)
P("tick_speed", "Скорость", "float", 1.0, -4.0, 4.0, 0.05, tab="text", group=g)
P("tick_color", "Цвет текста", "color", "#ffffff", tab="text", group=g)
P("tick_bg", "Цвет плашки", "color", "#b00000", tab="text", group=g)
P("tick_box", "Плашка", "bool", True, tab="text", group=g)
g = "VHS-интерфейс"
P("osd_on", "Показать VHS-интерфейс", "bool", False, tab="text", group=g)
P("osd_rec", "Мигающий REC", "bool", True, tab="text", group=g)
P("osd_time", "Таймкод", "bool", True, tab="text", group=g)
P("osd_date", "Дата (пусто — скрыть)", "text", "OCT. 29 1996", tab="text", group=g)
P("osd_corner", "Угол справа сверху", "text", "CH 03", tab="text", group=g)

# --- Цвет и пиксели
g = "Пиксели и палитра"
P("pixel_size", "Размер пикселя", "float", 4.0, 1.0, 16.0, 0.5, tab="color", group=g)
P("palette", "Палитра", "choice", "Нет", opts=PALETTES, tab="color", group=g)
P("dither", "Дизеринг", "choice", "Нет", opts=DITHERS, tab="color", group=g)
P("dither_amt", "Сила дизеринга", "float", 0.5, 0.0, 1.0, 0.01, tab="color", group=g)
g = "Цвет"
P("brightness", "Яркость", "float", 0.0, -0.5, 0.5, 0.01, tab="color", group=g)
P("contrast", "Контраст", "float", 1.0, 0.3, 2.5, 0.01, tab="color", group=g)
P("saturation", "Насыщенность", "float", 1.0, 0.0, 2.0, 0.01, tab="color", group=g)
P("hue_shift", "Сдвиг оттенка", "float", 0.0, 0.0, 1.0, 0.01, tab="color", group=g)
P("hue_react", "Оттенок плывёт от звука", "float", 0.0, 0.0, 1.0, 0.01, tab="color", group=g)
P("tint", "Тонировка", "choice", "Нет", opts=TINTS, tab="color", group=g)
P("tint_amt", "Сила тонировки", "float", 0.5, 0.0, 1.0, 0.01, tab="color", group=g)
g = "Реакции кадра"
P("trails", "Шлейф (следы движения)", "float", 0.0, 0.0, 0.95, 0.01, tab="color", group=g)
P("kick_flash", "Вспышка на удар", "float", 0.0, 0.0, 1.0, 0.01, tab="color", group=g)
P("kick_invert", "Инверсия на каждый 4-й удар", "bool", False, tab="color", group=g)
P("glitch", "Глитч-блоки на удар", "float", 0.0, 0.0, 1.0, 0.01, tab="color", group=g)

# --- VHS / ЭЛТ
g = "Плёнка VHS"
P("chroma", "Расхождение цветов (RGB)", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("chroma_react", "Расхождение от баса", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("bleed", "Размытие цвета", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("jitter", "Дрожание строк", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("tracking", "Полоса трекинга", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("dropouts", "Выпадения плёнки", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("grain", "Шум / зерно", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("grain_size", "Размер зерна", "int", 1, 1, 6, 1, tab="screen", group=g)
g = "Экран ЭЛТ"
P("scan", "Строки развёртки", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("scan_lines", "Количество строк", "int", 240, 60, 540, 10, tab="screen", group=g)
P("curve", "Изгиб экрана", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("vignette", "Виньетка", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)
P("flicker", "Мерцание яркости", "float", 0.0, 0.0, 1.0, 0.01, tab="screen", group=g)

SPEC_BY_KEY = {s["key"]: s for s in SPEC}
DEFAULTS = {s["key"]: s["default"] for s in SPEC}
RENDER_KEYS = {s["key"] for s in SPEC if s["tab"] == "render"}

# ============================================================================
#  ПРЕСЕТЫ — стартовые точки, дальше крутишь сам
# ============================================================================
def preset_keys(keys, ease="Плавно", scope="Небо"):
    """Ключевые кадры для пресета: [(время от начала фрагмента, {настройки})]."""
    return {"on": True, "ease": ease,
            "keys": [{"t": float(t), "s": [scope], "p": dict(kp)} for t, kp in keys]}


PRESETS = {
    "8-bit аркада": dict(
        bg_type="Звёзды", bg_color1="#000000", bg_color2="#000000", bg_speed=1.2, bg_react=1.0,
        bars_on=True, bars_style="Блоки (8-bit)", bars_count=20, bars_y=0.95, bars_height=0.4,
        bars_color1="#00b800", bars_color2="#f83800",
        text_on=True, text_value="НАЗВАНИЕ ГРУППЫ", text_y=0.38, text_size=0.1, text_shake=0.6,
        part_on=True, part_color="#ffe066", poly_y=0.38,
        palette="NES", pixel_size=6.0, dither="Bayer 4×4", dither_amt=0.35,
        scan=0.35, curve=0.25, vignette=0.4, kick_flash=0.15),
    "Game Boy": dict(
        bg_type="Плазма", plasma_scale=0.8, bg_speed=0.8, bg_react=0.6,
        bars_on=True, bars_style="Блоки (8-bit)", bars_count=16, bars_y=0.95, bars_height=0.35,
        wave_on=True, wave_y=0.35, wave_amp=0.18, wave_thick=2, wave_color="#ffffff",
        palette="Game Boy", pixel_size=8.0, dither="Bayer 4×4", dither_amt=0.7,
        scan=0.2, vignette=0.3),
    "Analog horror: VHS": dict(
        bg_type="Градиент", bg_color1="#030303", bg_color2="#1d1d18", bg_react=0.3,
        poly_on=True, poly_shape="Камень", poly_color="#8a8a80", poly_size=0.28,
        poly_spin=0.15, poly_pulse=0.4, poly_spikes=0.25, poly_y=0.45,
        text_on=True, text_value="НЕ ВЫКЛЮЧАЙТЕ ТЕЛЕВИЗОР", text_size=0.055, text_y=0.82,
        text_typewriter=8.0, text_glitch=0.35, text_flicker=0.15,
        osd_on=True, pixel_size=2.0, saturation=0.35, tint="Зелёный", tint_amt=0.2,
        contrast=1.15, chroma=0.45, bleed=0.6, jitter=0.3, tracking=0.55, dropouts=0.4,
        grain=0.45, grain_size=2, scan=0.35, vignette=0.65, flicker=0.3, glitch=0.35),
    "Analog horror: эфир": dict(
        bg_type="Тестовая таблица", bg_react=0.2,
        text_on=True, text_value="ПОЖАЛУЙСТА, НЕ ПЕРЕКЛЮЧАЙТЕ КАНАЛ", text_box=True,
        text_size=0.05, text_y=0.5, text_glitch=0.25, text_flicker=0.1,
        pixel_size=3.0, saturation=0.8, chroma=0.4, chroma_react=0.4, bleed=0.4, jitter=0.2,
        tracking=0.3, grain=0.35, scan=0.5, curve=0.4, vignette=0.5, kick_invert=True,
        glitch=0.5, dropouts=0.25),
    "Low poly: полёт над горами": dict(
        bg_type="Low-poly горы", bg_color1="#1a1040", bg_color2="#ff8a5c", bg_speed=1.0,
        bg_react=0.6, horizon=0.45, sun_on=True, sun_color1="#fff1a8", sun_color2="#ff5e62",
        terrain_color1="#2b1d4a", terrain_color2="#e07a5f", terrain_height=1.2, fog=0.7,
        pixel_size=3.0, contrast=1.05),
    "Low poly: кристалл": dict(
        bg_type="Градиент", bg_color1="#020414", bg_color2="#0b1c3c",
        poly_on=True, poly_shape="Алмаз", poly_size=0.32, poly_spin=0.6, poly_pulse=0.7,
        poly_spikes=0.2, poly_color="#5ad1ff", poly_wire="Заливка + каркас",
        poly_wire_color="#e8fbff",
        bars_on=True, bars_style="Круг", bars_y=0.5, bars_count=40, bars_height=0.45,
        bars_color1="#2a6cff", bars_color2="#ff4fd8",
        part_on=True, part_color="#bff4ff", part_count=30,
        pixel_size=2.5, trails=0.45, chroma=0.15, vignette=0.5),
    "Синтвейв": dict(
        bg_type="Сетка (синтвейв)", bg_color1="#0b0221", bg_color2="#5a1a7a", bg_speed=1.0,
        bg_react=0.8, horizon=0.55, grid_color="#ff2fd0", sun_on=True,
        poly_on=True, poly_shape="Икосаэдр", poly_wire="Только каркас",
        poly_wire_color="#2de2e6", poly_size=0.18, poly_y=0.3, poly_count=1,
        palette="Синтвейв", dither="Bayer 2×2", dither_amt=0.3, pixel_size=4.0,
        scan=0.3, chroma=0.3, curve=0.15, vignette=0.35),
    "Демосцена": dict(
        bg_type="Плазма", plasma_scale=1.4, bg_speed=1.5, bg_react=1.0, plasma_hue=0.6,
        bars_on=True, bars_style="Зеркальные", bars_y=0.5, bars_count=32, bars_height=0.5,
        bars_color1="#ffffff", bars_color2="#ffec27",
        text_on=True, text_value="НАЗВАНИЕ ГРУППЫ", text_y=0.15, text_size=0.09,
        palette="PICO-8", pixel_size=5.0, dither="Bayer 4×4", dither_amt=0.4,
        hue_react=0.3),
    "Солнце: рассвет": dict(
        bg_type="Сетка (синтвейв)", bg_color1="#12062e", bg_color2="#7a2a6b", sun_on=False,
        grid_color="#ff6ad5", horizon=0.62, bg_speed=0.8, bg_react=0.6,
        sun2_on=True, sun2_style="Клинья", sun2_y=0.58, sun2_size=0.2, sun2_rays=18,
        sun2_ray_len=0.9, sun2_ray_width=0.55, sun2_spin=0.08, sun2_spectrum=0.7, sun2_glow=0.7,
        sun2_clip=True, sun2_color1="#fff6c2", sun2_color2="#ff6a3d", sun2_ray_color="#ffb84a",
        wx_on=True, wx_type="Искры", wx_count=120, wx_color="#ffd27a", wx_speed=0.6,
        pixel_size=4.0, palette="Синтвейв", dither="Bayer 4×4", dither_amt=0.35,
        scan=0.25, vignette=0.4),
    "Солнце: 8-bit": dict(
        bg_type="Градиент", bg_color1="#1d2b53", bg_color2="#7e2553", bg_react=0.3,
        sun2_on=True, sun2_style="8-bit", sun2_y=0.45, sun2_size=0.17, sun2_rays=12,
        sun2_ray_len=1.0, sun2_spin=0.1, sun2_spectrum=0.8, sun2_pulse=0.8, sun2_glow=0.0,
        sun2_color1="#ffec27", sun2_color2="#ffa300", sun2_ray_color="#ffec27",
        ring_on=True, ring_shape="Квадрат", ring_y=0.45, ring_color="#ffccaa", ring_thick=0.4,
        palette="PICO-8", pixel_size=8.0, dither="Bayer 4×4", dither_amt=0.6, scan=0.2),
    "Analog horror: затмение": dict(
        bg_type="Градиент", bg_color1="#020202", bg_color2="#120607", bg_react=0.2,
        sun2_on=True, sun2_style="Затмение", sun2_y=0.42, sun2_size=0.16, sun2_rays=64,
        sun2_ray_len=1.2, sun2_ray_width=0.25, sun2_spin=0.03, sun2_spectrum=0.8, sun2_glow=0.6,
        sun2_color1="#000000", sun2_color2="#ffe9d6", sun2_ray_color="#f2e3d5",
        tick_on=True, tick_text="ЭТО НЕ УЧЕБНАЯ ТРЕВОГА • НЕ СМОТРИТЕ НА СОЛНЦЕ • ОСТАВАЙТЕСЬ ДОМА",
        tick_bg="#000000", tick_color="#e8e8e8", tick_y=0.86, tick_speed=0.6,
        wx_on=True, wx_type="Пепел", wx_count=160, wx_color="#9a9690", wx_speed=0.4,
        pixel_size=2.5, saturation=0.4, contrast=1.15, chroma=0.35, bleed=0.5, jitter=0.2,
        tracking=0.3, grain=0.4, grain_size=2, scan=0.3, vignette=0.7, flicker=0.25),
    "Analog horror: глаз": dict(
        bg_type="ТВ-шум", bg_color1="#050505", bg_color2="#202020", bg_react=0.3,
        eye_on=True, eye_size=0.45, eye_look="Бегает по ударам", eye_blink=0.35,
        eye_dilate=0.7, eye_veins=0.45, eye_iris="#6b7f3a",
        text_on=True, text_value="ОН ВИДИТ ТЕБЯ", text_y=0.85, text_size=0.06, text_glitch=0.4,
        text_flicker=0.2, osd_on=True,
        pixel_size=2.5, saturation=0.5, tint="Красный", tint_amt=0.15, chroma=0.4, bleed=0.5,
        jitter=0.25, tracking=0.4, dropouts=0.3, grain=0.35, grain_size=2, scan=0.35,
        vignette=0.65, flicker=0.2, glitch=0.3),
    "Analog horror: кости": dict(
        bg_type="Градиент", bg_color1="#050303", bg_color2="#1e0b08", bg_react=0.3,
        bone_on=True, bone_type="Кости", bone_motion="Летят на зрителя", bone_count=50,
        bone_size=0.32, bone_speed=1.0, bone_spin=1.0, bone_react=0.8, bone_color="#d8cfb4",
        ring_on=True, ring_color="#8a1a12", ring_thick=0.3,
        text_on=True, text_value="ВСЕ МЫ ТАМ БУДЕМ", text_x=0.06, text_y=0.12, text_align="По левому краю",
        text_size=0.06, text_glitch=0.35, text_flicker=0.15,
        pixel_size=3.0, saturation=0.6, contrast=1.15, chroma=0.35, bleed=0.4, jitter=0.2, tracking=0.3,
        grain=0.35, grain_size=2, scan=0.3, vignette=0.7, flicker=0.2, glitch=0.25),
    "Low poly: кости": dict(
        bg_type="Градиент", bg_color1="#0b1320", bg_color2="#3a4a63", bg_react=0.4,
        bone_on=True, bone_type="Кости", bone_motion="Кружат вокруг центра", bone_count=12,
        bone_size=0.3, bone_speed=0.8, bone_spin=0.9, bone_react=0.6, bone_pulse=0.4,
        bone_color="#efe6cf", bone_wire="Нет", bone_outline="#2a2420",
        wx_on=True, wx_type="Пепел", wx_count=120, wx_color="#c9c3b6", wx_speed=0.4,
        pixel_size=3.0, vignette=0.55, scan=0.15),
    "8-bit: бросок костей": dict(
        bg_type="Однотонный", bg_color1="#1d2b53", bg_react=0.4,
        bone_on=True, bone_type="Игральные кости", bone_motion="Разлетаются на удар", bone_count=6,
        bone_size=0.1, bone_spin=1.5, bone_color="#fff1e8", bone_outline="#000000",
        bars_on=True, bars_style="Блоки (8-bit)", bars_count=24, bars_y=0.97, bars_height=0.3,
        bars_color1="#00e436", bars_color2="#ff004d",
        text_on=True, text_value="НАЗВАНИЕ ГРУППЫ", text_y=0.14, text_size=0.08, text_shake=0.5,
        palette="PICO-8", pixel_size=6.0, scan=0.25, curve=0.2),
    "Текст: встречные ленты (прозрачный фон)": dict(
        transp_on=True,
        text_on=True, text_value="НАЗВАНИЕ ГРУППЫ  •  LIVE  •", text_motion="Лента по горизонтали",
        text_rows=7, text_alt=True, text_angle=-8.0, text_size=0.075, text_speed=1.6, text_row_gap=1.2,
        text_intro="Втекает потоком с края", text_outro="Утекает за край", text_stagger=0.25,
        t2_intro="Проявляется на месте", t2_outro="Гаснет на месте", t2_in_delay=1.5, t2_out_early=1.0,
        text_rep_gap=1.0, text_color="#ffffff", text_stroke=3, text_stroke_color="#000000",
        t2_on=True, t2_value="LIVE", t2_size=0.17, t2_color="#ff004d", t2_stroke=4,
        t2_stroke_color="#ffffff", t2_y=0.5, t2_shake=0.6,
        pixel_size=2.0, scan=0.15),
    "Балерина на подиуме": dict(
        bg_type="Градиент", bg_color1="#0b0510", bg_color2="#2b1028", bg_react=0.2,
        mb_on=True, mb_speed=0.7, mb_size=0.8, mb_y=0.5,
        wx_on=True, wx_type="Снег", wx_count=90, wx_speed=0.25, wx_size=0.6, wx_color="#ffe9c9", wx_wind=0.05,
        pixel_size=2.5, tint="Сепия", tint_amt=0.15, grain=0.12, vignette=0.6, scan=0.12),
    "Analog horror: сломанная балерина": dict(
        bg_type="Градиент", bg_color1="#020202", bg_color2="#141010", bg_react=0.2,
        mb_on=True, mb_broken=0.85, mb_speed=0.9, mb_size=0.8, mb_y=0.5, mb_cam=0.8, mb_pose="Одна рука вверх",
        sil_on=True, sil_mode="Мелькает на ударах", sil_chance=0.25, sil_size=0.75, sil_glitch=0.7,
        pixel_size=2.5, saturation=0.35, contrast=1.15, chroma=0.35, bleed=0.5, jitter=0.25, tracking=0.35,
        dropouts=0.25, grain=0.4, grain_size=2, scan=0.3, vignette=0.7, flicker=0.25),
    "Analog horror: камера наблюдения": dict(
        bg_type="ТВ-шум", bg_color1="#080808", bg_color2="#1a1a1a", bg_react=0.15,
        sil_on=True, sil_mode="Приближается к концу фрагмента", sil_x=0.68, sil_size=0.7, sil_eyes=True,
        cctv_on=True, pixel_size=2.5, contrast=1.2, grain=0.35, grain_size=2, scan=0.25, vignette=0.55,
        jitter=0.1, flicker=0.15),
    "Analog horror: экстренное оповещение": dict(
        slate_on=True, slate_kind="Экстренное оповещение", pixel_size=2.0, chroma=0.3, bleed=0.4, jitter=0.15,
        tracking=0.25, grain=0.25, scan=0.35, curve=0.25, vignette=0.45, flicker=0.15),
    "Analog horror: технические неполадки": dict(
        slate_on=True, slate_kind="Технические неполадки", pixel_size=2.0, chroma=0.35, bleed=0.4, jitter=0.2,
        tracking=0.4, dropouts=0.3, grain=0.3, scan=0.4, curve=0.3, vignette=0.45),
    "Low poly: череп": dict(
        bg_type="Градиент", bg_color1="#080204", bg_color2="#3a0a12", bg_react=0.5,
        sk_on=True, sk_size=0.5, sk_spin=0.5, sk_jaw=0.8, sk_glow=0.7,
        ring_on=True, ring_color="#ff3a10", ring_thick=0.25,
        pixel_size=3.0, vignette=0.55, scan=0.15, chroma=0.15),
    "Low poly: статуя (вейпорвейв)": dict(
        bg_type="Сетка (синтвейв)", bg_color1="#1a0b3d", bg_color2="#ff71ce", grid_color="#01cdfe", horizon=0.62,
        sun_on=True, sun_color1="#fffb96", sun_color2="#ff71ce",
        bu_on=True, bu_size=0.62, bu_y=0.52, bu_spin=0.35, bu_glitch=0.5,
        text_on=True, text_value="V A P O R", text_y=0.12, text_size=0.07, text_color="#01cdfe", text_stroke=2,
        pixel_size=3.0, chroma=0.25, scan=0.2, vignette=0.35),
    "Low poly: море": dict(
        bg_type="Low-poly море", bg_color1="#130b33", bg_color2="#ff8a5c", horizon=0.5, bg_speed=0.6,
        bg_react=0.6, sun_on=False, sea_color1="#08152e", sea_color2="#2d6a94", sea_wave=1.0, fog=0.55,
        sun2_on=True, sun2_style="Клинья", sun2_y=0.47, sun2_size=0.15, sun2_clip=True, sun2_glow=0.6,
        sun2_color1="#fff1c1", sun2_color2="#ff7a4a", sun2_ray_color="#ffb070", sun2_ray_len=0.8,
        pixel_size=3.0, vignette=0.4, scan=0.12),
    "Low poly: лес": dict(
        bg_type="Low-poly горы", bg_color1="#0e1a2b", bg_color2="#c9d6e3", horizon=0.42, bg_speed=0.7,
        bg_react=0.4, sun_on=False, terrain_color1="#22301f", terrain_color2="#9aa58c", terrain_height=0.8,
        terrain_trees=0.55, tree_color="#1d3b26", fog=0.85,
        wx_on=True, wx_type="Снег", wx_count=250, wx_speed=0.5, wx_size=0.8,
        pixel_size=3.0, vignette=0.4),
    "Демосцена: туннель": dict(
        bg_type="Однотонный", bg_color1="#000000",
        tun_on=True, tun_shape="Квадрат", tun_mode="Заливка (шахматка)", tun_count=22, tun_twist=0.25,
        tun_speed=1.2, tun_color1="#29adff", tun_color2="#1d2b53",
        ring_on=True, ring_shape="Ромб", ring_color="#fff1e8",
        text_on=True, text_value="НАЗВАНИЕ ГРУППЫ", text_y=0.5, text_size=0.09, text_shake=0.6,
        palette="PICO-8", pixel_size=5.0, dither="Bayer 4×4", dither_amt=0.3, scan=0.2, curve=0.2),
    "Небо: зимняя ночь": dict(
        bg_type="Небо", sky_tod=0.0, sky_cloud=0.5, sky_wind=0.35, sky_lum_x=0.68, sky_lum_y=0.24, sky_glow=1.1,
        ss_on=True, ss_rate=2.0,
        wx_on=True, wx_type="Снег", wx_count=160, wx_speed=0.35, wx_size=0.7, wx_wind=0.15, wx_color="#e8eeff",
        pixel_size=2.0, grain=0.08, vignette=0.45, scan=0.08),
    "Небо: зимняя ночь над лесом": dict(
        bg_type="Low-poly горы", sky_land=True, horizon=0.5, bg_speed=0.35, bg_react=0.3, sun_on=False,
        terrain_color1="#1c2632", terrain_color2="#dfe6ef", terrain_height=0.9, terrain_trees=0.5,
        tree_color="#14261c", fog=0.75,
        sky_tod=0.04, sky_cloud=0.32, sky_wind=0.25, sky_lum_x=0.25, sky_lum_y=0.18, sky_lum_size=0.8,
        aur_on=True, aur_y=0.36, aur_int=1.1,
        wx_on=True, wx_type="Снег", wx_count=180, wx_speed=0.35, wx_size=0.7, wx_wind=0.1, wx_color="#eef3ff",
        pixel_size=3.0, vignette=0.4, scan=0.1),
    "Небо: пасмурный день": dict(
        bg_type="Небо", sky_tod=1.0, sky_cloud=0.82, sky_wind=0.5, sky_lum_x=0.62, sky_lum_y=0.2,
        bird_on=True, bird_count=16, bird_y=0.4, bird_speed=0.8,
        pixel_size=2.0, grain=0.06, vignette=0.3),
    "Небо: ясный день": dict(
        bg_type="Небо", sky_tod=1.0, sky_cloud=0.42, sky_wind=0.6, sky_lum_x=0.78, sky_lum_y=0.18,
        bird_on=True, bird_form="Клин", bird_count=9, bird_y=0.38,
        pixel_size=2.0, vignette=0.25),
    "Low poly: закатное небо": dict(
        bg_type="Небо", sky_style="Low-poly", sky_tod=0.5, sky_cloud=0.38, sky_wind=0.4,
        sky_lum_x=0.5, sky_lum_y=0.6, sky_lum_size=1.5, sky_facet=1.2, sky_glow=1.3,
        bird_on=True, bird_form="Клин", bird_count=11, bird_y=0.45, bird_dir="Влево",
        pixel_size=2.5, vignette=0.35),
    "Analog horror: гроза": dict(
        bg_type="Небо", sky_tod=0.08, sky_cloud=0.85, sky_wind=0.9, sky_glow=0.6, sky_lum_x=0.3, sky_lum_y=0.2,
        sky_tint="#b03030", sky_tint_amt=0.35,
        lt_on=True, lt_mode="На удары и случайно", lt_every=4, lt_rate=1.5, lt_int=1.4,
        wx_on=True, wx_type="Дождь", wx_count=400, wx_speed=2.2, wx_wind=0.4, wx_color="#9aa4b8",
        sil_on=True, sil_mode="Мелькает на ударах", sil_chance=0.15, sil_size=0.7,
        pixel_size=2.5, saturation=0.5, contrast=1.15, chroma=0.3, bleed=0.4, jitter=0.2, tracking=0.25,
        grain=0.35, grain_size=2, scan=0.25, vignette=0.65, flicker=0.2),
    "Небо: от ночи к дню (ключи)": dict(
        bg_type="Небо", sky_cloud=0.5, sky_wind=0.35, sky_glow=1.1, ss_on=True, ss_rate=2.0,
        bird_on=True, bird_count=14, bird_y=0.35,
        wx_on=True, wx_type="Снег", wx_count=110, wx_speed=0.35, wx_size=0.7, wx_wind=0.15, wx_color="#e8eeff",
        pixel_size=2.0, grain=0.08, vignette=0.45, scan=0.08,
        keyframes=preset_keys([
            (0.0, dict(sky_tod=0.0, sky_lum_x=0.68, sky_lum_y=0.24, sky_cloud=0.5)),
            (1.5, dict(sky_tod=0.0, sky_lum_x=0.68, sky_lum_y=0.24, sky_cloud=0.5)),
            (5.5, dict(sky_tod=0.5, sky_lum_x=0.5, sky_lum_y=0.58, sky_cloud=0.36)),
            (9.0, dict(sky_tod=1.0, sky_lum_x=0.72, sky_lum_y=0.2, sky_cloud=0.45))])),
    "Небо: от дня к ночи (ключи)": dict(
        bg_type="Небо", sky_wind=0.35, sky_glow=1.1, aur_on=True, aur_y=0.38, ss_on=True, ss_rate=3.0,
        pixel_size=2.0, grain=0.08, vignette=0.4, scan=0.08,
        keyframes=preset_keys([
            (0.0, dict(sky_tod=1.0, sky_lum_x=0.35, sky_lum_y=0.22, sky_cloud=0.45)),
            (1.0, dict(sky_tod=1.0, sky_lum_x=0.35, sky_lum_y=0.22, sky_cloud=0.45)),
            (5.0, dict(sky_tod=0.5, sky_lum_x=0.45, sky_lum_y=0.62, sky_cloud=0.4)),
            (9.0, dict(sky_tod=0.0, sky_lum_x=0.7, sky_lum_y=0.22, sky_cloud=0.35))])),
    "Небо: лунная ночь": dict(
        bg_type="Небо", sky_tod=0.0, sky_cloud=0.38, sky_wind=0.3, sky_lum_x=0.62, sky_lum_y=0.26,
        sky_lum_size=1.2, sky_glow=1.2, sky_stars=1.2, ss_on=True, ss_rate=1.5,
        pixel_size=2.0, grain=0.06, vignette=0.4),
    "Небо: северное сияние": dict(
        bg_type="Небо", sky_tod=0.0, sky_cloud=0.3, sky_wind=0.25, sky_lum_x=0.8, sky_lum_y=0.15,
        sky_lum_size=0.7, sky_glow=0.8, sky_stars=1.3, aur_on=True, aur_y=0.42, aur_int=1.2,
        pixel_size=2.0, grain=0.06, vignette=0.4),
    "Небо: звездопад": dict(
        bg_type="Небо", sky_tod=0.0, sky_cloud=0.25, sky_wind=0.2, sky_lum_size=0.0, sky_stars=1.6,
        ss_on=True, ss_rate=14.0, ss_kick=True, ss_len=1.4,
        pixel_size=2.0, vignette=0.45),
    "Небо: ночная гроза": dict(
        bg_type="Небо", sky_tod=0.15, sky_cloud=0.7, sky_wind=0.7, sky_lum_x=0.7, sky_lum_y=0.24,
        lt_on=True, lt_mode="На удары и случайно", lt_every=4, lt_rate=1.0, lt_int=1.2,
        pixel_size=2.0, grain=0.1, vignette=0.45),
    "Небо: закат": dict(
        bg_type="Небо", sky_tod=0.5, sky_cloud=0.4, sky_wind=0.35, sky_lum_x=0.55, sky_lum_y=0.66,
        sky_lum_size=1.3, sky_glow=1.2,
        bird_on=True, bird_form="Клин", bird_count=9, bird_y=0.32, bird_dir="Влево",
        pixel_size=2.0, vignette=0.35),
    "Небо: утро": dict(
        bg_type="Небо", sky_tod=0.72, sky_cloud=0.45, sky_wind=0.45, sky_lum_x=0.75, sky_lum_y=0.3,
        bird_on=True, bird_form="Клин", bird_count=9, bird_y=0.3,
        pixel_size=2.0, vignette=0.3),
    "Low poly: ночное небо": dict(
        bg_type="Небо", sky_style="Low-poly", sky_tod=0.0, sky_cloud=0.45, sky_wind=0.3, sky_facet=1.0,
        sky_lum_x=0.68, sky_lum_y=0.24, sky_glow=1.1,
        pixel_size=2.5, vignette=0.4),
    "Low poly: дневное небо": dict(
        bg_type="Небо", sky_style="Low-poly", sky_tod=1.0, sky_cloud=0.5, sky_wind=0.5, sky_facet=1.0,
        sky_lum_x=0.72, sky_lum_y=0.22,
        bird_on=True, bird_count=12, bird_y=0.4,
        pixel_size=2.5, vignette=0.3),
    "Analog horror: красное небо": dict(
        bg_type="Небо", sky_tod=0.0, sky_cloud=0.55, sky_wind=0.5, sky_lum_x=0.68, sky_lum_y=0.24,
        sky_moon_color="#ffd0c0", sky_tint="#ff3030", sky_tint_amt=0.7,
        sil_on=True, sil_mode="Стоит вдали", sil_size=0.55,
        pixel_size=3.0, saturation=0.9, contrast=1.15, chroma=0.3, bleed=0.4, jitter=0.2, tracking=0.25,
        grain=0.35, grain_size=2, scan=0.25, vignette=0.65, flicker=0.15),
    "Небо: сияние, звездопад и молнии": dict(
        bg_type="Градиент", bg_color1="#0a0014", bg_color2="#3a0a4a", bg_react=0.3,
        aur_on=True, aur_y=0.3, ss_on=True, ss_rate=10.0, lt_on=True, lt_mode="На удары", lt_every=4,
        pixel_size=2.0, vignette=0.4),
}


def preset_params(name, base=None):
    """Полный набор параметров: значения по умолчанию + пресет (+ настройки рендера из base)."""
    import copy
    p = dict(DEFAULTS)
    p.update(copy.deepcopy(PRESETS.get(name, {})))     # может содержать "keyframes"
    if base:
        for k in RENDER_KEYS:
            if k in base:
                p[k] = base[k]
    return p


def random_params(base, rng=None):
    """Случайная комбинация для поиска идей. Настройки рендера и тексты не трогает."""
    r = rng or np.random.default_rng()
    p = dict(DEFAULTS)
    for k in RENDER_KEYS | {"text_value", "osd_date", "osd_corner", "logo_path", "font_path",
                            "logo_on", "tick_text", "t2_value", "t3_value", "t2_font", "t3_font",
                            "transp_on", "transp_format", "key_color", "vid_bg", "vid_path", "vid_offset",
                            "vid_fit", "vid_bright", "poly_video"}:
        if k in base:
            p[k] = base[k]

    def col(dark=False, sat=None):
        import colorsys
        h = r.random()
        s = sat if sat is not None else r.uniform(0.5, 1.0)
        v = r.uniform(0.03, 0.25) if dark else r.uniform(0.6, 1.0)
        rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
        return "#%02x%02x%02x" % (int(rr * 255), int(gg * 255), int(bb * 255))

    def maybe(prob, hi):
        return round(float(r.uniform(0.1, hi)), 2) if r.random() < prob else 0.0

    p["bg_type"] = str(r.choice(BG_TYPES))
    p["bg_color1"] = col(dark=True)
    p["bg_color2"] = col(dark=r.random() < 0.5)
    p["bg_speed"] = round(float(r.uniform(0.3, 2.0)), 2)
    p["bg_react"] = round(float(r.uniform(0.2, 1.5)), 2)
    p["horizon"] = round(float(r.uniform(0.4, 0.65)), 2)
    p["grid_color"] = col()
    p["sun_on"] = bool(r.random() < 0.6)
    p["sun_color1"], p["sun_color2"] = col(), col()
    p["terrain_color1"], p["terrain_color2"] = col(dark=True), col()
    p["terrain_wire"] = str(r.choice(WIRE))
    p["terrain_wire_color"] = col()
    p["plasma_hue"] = round(float(r.random()), 2)
    p["plasma_scale"] = round(float(r.uniform(0.5, 2.5)), 2)

    p["bars_on"] = bool(r.random() < 0.5)
    p["bars_style"] = str(r.choice(BAR_STYLES))
    p["bars_y"] = 0.5 if p["bars_style"] in ("Круг", "Зеркальные") else 0.93
    p["bars_count"] = int(r.integers(10, 48))
    p["bars_color1"], p["bars_color2"] = col(), col()
    p["wave_on"] = bool(r.random() < 0.3)
    p["wave_color"] = col()
    p["poly_on"] = bool(r.random() < 0.55)
    p["poly_shape"] = str(r.choice(SHAPES))
    p["poly_count"] = int(r.choice([1, 1, 1, 3, 5]))
    p["poly_size"] = round(float(r.uniform(0.15, 0.4)), 2)
    p["poly_spin"] = round(float(r.uniform(0.1, 1.5)), 2)
    p["poly_spikes"] = maybe(0.4, 0.6)
    p["poly_color"] = col()
    p["poly_wire"] = str(r.choice(WIRE))
    p["poly_wire_color"] = col()
    p["part_on"] = bool(r.random() < 0.4)
    p["part_color"] = col()

    p["text_on"] = bool(r.random() < 0.5)
    p["text_color"] = col(sat=0.2)
    if r.random() < 0.35:
        p["text_motion"] = str(r.choice(TEXT_MOTION[1:]))
        p["text_rows"] = int(r.choice([1, 3, 5]))
        p["text_angle"] = float(r.choice([0.0, 0.0, -8.0, 10.0]))
        p["text_stroke"] = int(r.choice([0, 2, 3]))
    p["text_glitch"] = maybe(0.4, 0.5)
    p["text_flicker"] = maybe(0.3, 0.4)
    p["text_shake"] = maybe(0.4, 1.0)
    p["osd_on"] = bool(r.random() < 0.3)

    # новые объекты
    p["sun2_on"] = bool(r.random() < 0.35)
    p["sun2_style"] = str(r.choice(SUN_STYLES))
    p["sun2_rays"] = int(r.integers(8, 48))
    p["sun2_ray_len"] = round(float(r.uniform(0.3, 1.5)), 2)
    p["sun2_ray_width"] = round(float(r.uniform(0.2, 0.8)), 2)
    p["sun2_spin"] = round(float(r.uniform(-0.4, 0.4)), 2)
    p["sun2_color1"], p["sun2_color2"], p["sun2_ray_color"] = col(sat=0.3), col(), col()
    p["sun2_y"] = round(float(r.uniform(0.3, 0.55)), 2)
    p["sun2_clip"] = p["bg_type"] in ("Сетка (синтвейв)", "Low-poly горы") and bool(r.random() < 0.6)
    p["tun_on"] = bool(r.random() < 0.2)
    p["tun_shape"] = str(r.choice(TUNNEL_SHAPES))
    p["tun_mode"] = str(r.choice(TUNNEL_MODES))
    p["tun_twist"] = round(float(r.uniform(-0.4, 0.4)), 2)
    p["tun_color1"], p["tun_color2"] = col(), col(dark=True)
    p["ring_on"] = bool(r.random() < 0.3)
    p["ring_shape"] = str(r.choice(RING_SHAPES))
    p["ring_color"] = col(sat=0.3)
    p["eye_on"] = bool(r.random() < 0.15)
    p["eye_count"] = int(r.choice([1, 1, 1, 3, 5]))
    p["eye_look"] = str(r.choice(EYE_LOOK))
    p["eye_iris"] = col()
    p["wx_on"] = bool(r.random() < 0.3)
    p["wx_type"] = str(r.choice(WEATHER))
    p["wx_wind"] = round(float(r.uniform(-0.6, 0.6)), 2)
    p["wx_color"] = col(sat=0.25)
    p["bone_on"] = bool(r.random() < 0.2)
    p["bone_type"] = str(r.choice(BONE_TYPES))
    p["bone_motion"] = str(r.choice(BONE_MOTION))
    p["bone_style"] = "Low poly 3D" if r.random() < 0.75 else "Плоские 2D"
    p["bone_wire"] = str(r.choice(WIRE))
    p["bone_count"] = 8 if p["bone_motion"] == "Разлетаются на удар" else int(r.integers(10, 50))
    p["mb_on"] = bool(r.random() < 0.08)
    p["mb_broken"] = round(float(r.choice([0.0, 0.0, 0.5, 0.9])), 2)
    p["sk_on"] = bool(r.random() < 0.12)
    p["bu_on"] = bool(r.random() < 0.08)
    p["sil_on"] = bool(r.random() < 0.12)
    p["sil_mode"] = str(r.choice(SIL_MODES))
    p["terrain_trees"] = round(float(r.choice([0.0, 0.0, 0.3, 0.6])), 2)
    p["sea_color1"], p["sea_color2"] = col(dark=True), col()
    p["tick_on"] = bool(r.random() < 0.15)
    p["tick_bg"] = col(dark=True)

    p["pixel_size"] = float(r.choice([1.5, 2, 3, 4, 5, 6, 8, 10]))
    p["palette"] = str(r.choice(PALETTES)) if r.random() < 0.5 else "Нет"
    p["dither"] = str(r.choice(DITHERS))
    p["dither_amt"] = round(float(r.uniform(0.2, 0.8)), 2)
    p["saturation"] = round(float(r.uniform(0.3, 1.4)), 2)
    p["hue_react"] = maybe(0.25, 0.5)
    p["tint"] = str(r.choice(TINTS)) if r.random() < 0.3 else "Нет"
    p["trails"] = maybe(0.3, 0.7)
    p["kick_flash"] = maybe(0.3, 0.4)
    p["glitch"] = maybe(0.35, 0.6)

    vhs = r.random() < 0.5
    for k, hi in [("chroma", 0.6), ("bleed", 0.7), ("jitter", 0.5), ("tracking", 0.6),
                  ("dropouts", 0.5), ("grain", 0.5)]:
        p[k] = maybe(0.7 if vhs else 0.15, hi)
    p["scan"] = maybe(0.6, 0.6)
    p["curve"] = maybe(0.35, 0.5)
    p["vignette"] = maybe(0.6, 0.7)
    p["flicker"] = maybe(0.3, 0.4)

    # небо (в конце, чтобы не менять прежние случайные выпадения)
    p["sky_tod"] = round(float(r.choice([r.uniform(0.0, 0.15), r.uniform(0.4, 0.6), r.uniform(0.8, 1.0)])), 2)
    p["sky_cloud"] = round(float(r.uniform(0.2, 0.9)), 2)
    p["sky_style"] = str(r.choice(SKY_CLOUDS))
    p["sky_scale"] = round(float(r.uniform(0.6, 1.8)), 2)
    p["sky_facet"] = round(float(r.uniform(0.6, 1.8)), 2)
    p["sky_wind"] = round(float(r.uniform(-1.2, 1.2)), 2)
    p["sky_lum_x"] = round(float(r.uniform(0.15, 0.85)), 2)
    p["sky_lum_y"] = round(float(r.uniform(0.12, 0.55)), 2)
    p["sky_lum_size"] = round(float(r.uniform(0.6, 1.6)), 2)
    p["sky_glow"] = round(float(r.uniform(0.6, 1.6)), 2)
    p["sky_tint"] = col()
    p["sky_tint_amt"] = maybe(0.25, 0.6)
    p["aur_on"] = bool(r.random() < 0.3)
    p["aur_y"] = round(float(r.uniform(0.25, 0.55)), 2)
    p["aur_color1"], p["aur_color2"] = col(), col()
    p["ss_on"] = bool(r.random() < 0.3)
    p["ss_rate"] = round(float(r.uniform(1, 10)), 1)
    p["bird_on"] = bool(r.random() < 0.25)
    p["bird_form"] = str(r.choice(BIRD_FORMS))
    p["bird_count"] = int(r.integers(5, 30))
    p["bird_dir"] = str(r.choice(BIRD_DIRS))
    p["lt_on"] = bool(r.random() < 0.2)
    p["lt_mode"] = str(r.choice(LT_MODES))
    p["lt_every"] = int(r.choice([1, 2, 4, 8]))
    return p


# ============================================================================
#  ЗВУК
# ============================================================================
def decode_audio(path):
    """Достаёт звук из любого аудио- или видеофайла (через ffmpeg), моно float32."""
    if not FFMPEG:
        raise RuntimeError("Не найден ffmpeg. Установите пакет: pip install imageio-ffmpeg")
    cmd = [FFMPEG, "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1",
           "-ar", str(SR), "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_popen_kw())
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", errors="ignore").strip()[-400:]
        raise RuntimeError("ffmpeg не смог прочитать файл:\n" + msg)
    x = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if x.size < SR // 4:
        raise RuntimeError("В файле нет звука или он слишком короткий")
    return x


def _smooth(a, attack=0.6, release=0.12):
    """Огибающая: быстро растёт, плавно спадает (как стрелочный индикатор)."""
    out = np.empty_like(a)
    y = np.zeros(a.shape[1:], dtype=a.dtype)
    for i in range(a.shape[0]):
        v = a[i]
        c = np.where(v > y, attack, release)
        y = y + (v - y) * c
        out[i] = y
    return out


def _norm(a, lo_pct=8, hi_pct=97):
    lo, hi = np.percentile(a, lo_pct), np.percentile(a, hi_pct)
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


class AudioFeatures:
    """Заранее разбирает трек на характеристики: громкость, бас, середина, верха,
    спектр, удары (kick). Если звука нет — генерирует демо-бит 120 BPM."""

    def __init__(self, samples=None, path=None):
        self.path = path
        if samples is None:
            self._demo()
        else:
            self._analyze(samples)

    # --- настоящий звук
    def _analyze(self, x):
        self.playable = True
        self.samples = x
        self.duration = len(x) / SR
        peak = np.percentile(np.abs(x), 99.9) + 1e-6
        self.wave_norm = 1.0 / peak
        hop = SR // FEAT_RATE
        win = 2048
        pad = np.concatenate([np.zeros(win // 2, np.float32), x, np.zeros(win, np.float32)])
        n = len(x) // hop + 1
        view = np.lib.stride_tricks.sliding_window_view(pad, win)[::hop][:n]
        n = len(view)
        window = np.hanning(win).astype(np.float32)
        freqs = np.fft.rfftfreq(win, 1.0 / SR)
        edges = np.geomspace(30, 16000, N_BANDS + 1)
        bi = np.searchsorted(freqs, edges)
        bi = np.maximum(bi, np.arange(len(bi)) + 1)  # хотя бы один бин на полосу
        for k in range(1, len(bi)):
            bi[k] = max(bi[k], bi[k - 1] + 1)
        spec = np.zeros((n, N_BANDS), np.float32)
        rms = np.zeros(n, np.float32)
        step = 1024
        for s in range(0, n, step):
            fr = view[s:s + step] * window
            mag = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
            cs = np.concatenate([np.zeros((len(fr), 1), np.float32), np.cumsum(mag, axis=1)], axis=1)
            lo, hi = bi[:-1], np.minimum(bi[1:], mag.shape[1])
            spec[s:s + len(fr)] = (cs[:, hi] - cs[:, lo]) / np.maximum(hi - lo, 1)
            rms[s:s + len(fr)] = np.sqrt((fr ** 2).mean(axis=1))
        spec = np.log1p(spec * 20.0)
        lo_p = np.percentile(spec, 10, axis=0)
        hi_p = np.percentile(spec, 98, axis=0)
        spec = np.clip((spec - lo_p) / (hi_p - lo_p + 1e-6), 0, 1)
        centers = np.sqrt(edges[:-1] * edges[1:])
        bass = spec[:, centers < 150].mean(axis=1)
        mid = spec[:, (centers >= 150) & (centers < 2000)].mean(axis=1)
        high = spec[:, centers >= 2000].mean(axis=1)
        vol = np.log1p(rms * 50)

        # удары: резкий рост энергии низов
        low_raw = spec[:, centers < 200].mean(axis=1)
        flux = np.maximum(0, np.diff(low_raw, prepend=low_raw[0]))
        k = int(FEAT_RATE * 0.5)
        kern = np.ones(k) / k
        mean = np.convolve(flux, kern, mode="same")
        sq = np.convolve(flux ** 2, kern, mode="same")
        std = np.sqrt(np.maximum(sq - mean ** 2, 0))
        thr = mean + 1.2 * std + 0.02
        onsets = []
        last = -999
        min_gap = int(FEAT_RATE * 0.12)
        for i in range(1, n - 1):
            if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] \
                    and i - last >= min_gap:
                onsets.append(i)
                last = i
        self._finish(spec, _norm(bass), _norm(mid), _norm(high), _norm(vol), np.array(onsets, int))

    # --- демо-сигнал, пока трек не загружен
    def _demo(self):
        self.playable = False
        self.duration = 60.0
        n = int(self.duration * FEAT_RATE) + 1
        t = np.arange(n) / FEAT_RATE
        rng = np.random.default_rng(7)
        onsets = np.arange(0, n, FEAT_RATE // 2)                     # 120 BPM
        onsets = np.concatenate([onsets, onsets[3::8] + FEAT_RATE // 4])
        onsets = np.unique(onsets[onsets < n])
        kick = np.zeros(n, np.float32)
        for o in onsets:
            seg = np.exp(-np.arange(min(60, n - o)) / (0.12 * FEAT_RATE))
            kick[o:o + len(seg)] = np.maximum(kick[o:o + len(seg)], seg)
        noise = np.convolve(rng.random(n), np.ones(8) / 8, mode="same")
        bass = np.clip(0.25 + 0.7 * kick, 0, 1)
        mid = np.clip(0.45 + 0.25 * np.sin(t * 1.3) + 0.2 * noise, 0, 1)
        high = np.clip(0.3 + 0.4 * noise * (0.5 + 0.5 * np.sin(t * 4.0)), 0, 1)
        vol = np.clip(0.4 + 0.4 * kick + 0.1 * np.sin(t * 0.7), 0, 1)
        bands = np.linspace(0, 1, N_BANDS)
        spec = (np.exp(-bands * 2.5)[None, :] * (0.4 + 0.6 * kick[:, None]) * (bands[None, :] < 0.3)
                + (0.35 + 0.35 * np.sin(t[:, None] * 2 + bands[None, :] * 9)) * (1 - bands[None, :] * 0.5)
                * mid[:, None])
        spec = np.clip(spec + 0.15 * rng.random((n, N_BANDS)), 0, 1).astype(np.float32)
        # синтетическая "волна" для осциллографа
        ts = np.arange(int(self.duration * SR)) / SR
        self.samples = (0.5 * np.sin(2 * np.pi * 55 * ts) + 0.25 * np.sin(2 * np.pi * 440 * ts)
                        ).astype(np.float32)
        self.wave_norm = 1.0
        self._finish(spec, bass, mid, high, vol, onsets)

    def _finish(self, spec, bass, mid, high, vol, onsets):
        self.n = len(bass)
        self.spec = _smooth(spec.astype(np.float32), 0.7, 0.15)
        self.bass = _smooth(bass[:, None].astype(np.float32), 0.7, 0.12)[:, 0]
        self.mid = _smooth(mid[:, None].astype(np.float32), 0.6, 0.12)[:, 0]
        self.high = _smooth(high[:, None].astype(np.float32), 0.7, 0.2)[:, 0]
        self.vol = _smooth(vol[:, None].astype(np.float32), 0.5, 0.1)[:, 0]
        kick = np.zeros(self.n, np.float32)
        for o in onsets:
            seg = np.exp(-np.arange(min(90, self.n - o)) / (0.12 * FEAT_RATE)).astype(np.float32)
            kick[o:o + len(seg)] = np.maximum(kick[o:o + len(seg)], seg)
        self.kick = kick
        cnt = np.zeros(self.n, np.int64)
        if len(onsets):
            np.add.at(cnt, onsets, 1)
        self.beat = np.cumsum(cnt)
        self.onset_times = np.asarray(onsets, np.float64) / FEAT_RATE
        self.cum_bass = np.cumsum(self.bass) / FEAT_RATE
        self.cum_vol = np.cumsum(self.vol) / FEAT_RATE

    def get(self, t, gain=1.0):
        f = min(max(t * FEAT_RATE, 0.0), self.n - 1.001)
        i = int(f)
        a = f - i

        def L(arr):
            return arr[i] * (1 - a) + arr[i + 1] * a

        def G(v):
            return float(min(1.0, max(0.0, v * gain)))

        d = dict(bass=G(L(self.bass)), mid=G(L(self.mid)), high=G(L(self.high)),
                 vol=G(L(self.vol)), kick=float(L(self.kick)) * min(1.0, gain),
                 spec=np.clip(L(self.spec) * gain, 0, 1),
                 beat=int(self.beat[i]), cum_bass=float(L(self.cum_bass)) * gain,
                 cum_vol=float(L(self.cum_vol)) * gain)
        b = d["beat"]
        d["since"] = t - self.onset_times[b - 1] if b > 0 else 99.0
        s = int(t * SR)
        w = self.samples[max(0, s - 512):s + 512]
        if len(w) < 1024:
            w = np.pad(w, (0, 1024 - len(w)))
        d["wave"] = np.clip(w * self.wave_norm * min(gain, 2.0), -1, 1)
        return d


# ============================================================================
#  ВСПОМОГАТЕЛЬНОЕ
# ============================================================================
def hex2rgb(h):
    h = str(h).lstrip("#")
    if len(h) != 6:
        return (1.0, 1.0, 1.0)
    try:
        return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return (1.0, 1.0, 1.0)


def rgb_i(c, k=1.0):
    return tuple(int(max(0, min(255, v * k * 255))) for v in c)


def lerp_c(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def vgrad(c1, c2, h, w, y0=0.0, y1=1.0):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    y = np.clip((y - y0) / max(1e-6, y1 - y0), 0, 1)
    c1 = np.array(c1, np.float32)
    c2 = np.array(c2, np.float32)
    col = c1[None, :] * (1 - y) + c2[None, :] * y
    return np.broadcast_to(col[:, None, :], (h, w, 3)).copy()


def _hash2(ix, iz, seed):
    h = np.sin(ix * 127.1 + iz * 311.7 + seed * 74.7) * 43758.5453
    return h - np.floor(h)


def vnoise2(x, z, seed=0):
    x0, z0 = np.floor(x), np.floor(z)
    fx, fz = x - x0, z - z0
    ux, uz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = _hash2(x0, z0, seed), _hash2(x0 + 1, z0, seed)
    c, d = _hash2(x0, z0 + 1, seed), _hash2(x0 + 1, z0 + 1, seed)
    return (a + (b - a) * ux) * (1 - uz) + (c + (d - c) * ux) * uz


def to_u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


# --- палитры
PALETTE_HEX = {
    "NES": "000000 fcfcfc bcbcbc 7c7c7c a80020 f83800 fca044 f8b800 00b800 58d854 0078f8 3cbcfc 6844fc d800cc f878f8 503000",
    "Game Boy": "0f380f 306230 8bac0f 9bbc0f",
    "PICO-8": "000000 1d2b53 7e2553 008751 ab5236 5f574f c2c3c7 fff1e8 ff004d ffa300 ffec27 00e436 29adff 83769c ff77a8 ffccaa",
    "CGA": "000000 55ffff ff55ff ffffff",
    "C64": "000000 ffffff 880000 aaffee cc44cc 00cc55 0000aa eeee77 dd8855 664400 ff7777 333333 777777 aaff66 0088ff bbbbbb",
    "1-бит": "000000 ffffff",
    "Кровь": "000000 2a0000 6b0000 b00000 e8e0d0",
    "Ночное видение": "001000 003a00 0a7a0a 4fd14f c8ffc8",
    "Синтвейв": "0d0221 261447 6b1b9a d1307a ff6c5c ffc15e 2de2e6 f6f6f6",
}


def bayer(n):
    m = np.array([[0, 2], [3, 1]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return ((m + 0.5) / m.size).astype(np.float32)


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\lucon.ttf", r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
]


# ============================================================================
#  3D-ФИГУРЫ
# ============================================================================
def _ico():
    t = (1 + 5 ** 0.5) / 2
    v = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                  (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
         (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def _subdivide(v, f):
    v = list(map(tuple, v))
    cache = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = (np.array(v[a]) + np.array(v[b])) / 2
            m /= np.linalg.norm(m)
            v.append(tuple(m))
            cache[key] = len(v) - 1
        return cache[key]

    nf = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(v), nf


def make_mesh(shape):
    """Возвращает (вершины, грани, точки-'центры' для ориентации нормалей)."""
    anchors = None
    if shape == "Икосаэдр":
        v, f = _ico()
    elif shape in ("Сфера", "Камень"):
        v, f = _subdivide(*_ico())
        if shape == "Камень":
            r = np.random.default_rng(3).uniform(0.78, 1.15, len(v))
            v = v * r[:, None]
    elif shape == "Куб":
        s = 0.68
        v = np.array([(x, y, z) for x in (-s, s) for y in (-s, s) for z in (-s, s)], float)
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    elif shape == "Пирамида":
        v = np.array([(-0.8, -0.55, -0.8), (0.8, -0.55, -0.8), (0.8, -0.55, 0.8), (-0.8, -0.55, 0.8),
                      (0, 0.95, 0)], float)
        f = [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    elif shape == "Алмаз":
        k = 8
        a = np.arange(k) * 2 * np.pi / k
        a2 = a + np.pi / k
        top = [(0.5 * np.cos(x), 0.4, 0.5 * np.sin(x)) for x in a]
        gir = [(np.cos(x), 0.05, np.sin(x)) for x in a2]
        v = np.array(top + gir + [(0, -1.1, 0)], float)
        f = [tuple(range(k))]
        for i in range(k):
            j = (i + 1) % k
            f.append((i, j, k + i))
            f.append((j, k + j, k + i))
            f.append((k + i, k + j, 2 * k))
        v = v - np.array([0, -0.15, 0])
    elif shape == "Тор":
        R, rr, nu, nv = 0.8, 0.34, 14, 7
        v = []
        for i in range(nu):
            u = 2 * np.pi * i / nu
            for j in range(nv):
                w = 2 * np.pi * j / nv
                v.append(((R + rr * np.cos(w)) * np.cos(u), rr * np.sin(w), (R + rr * np.cos(w)) * np.sin(u)))
        v = np.array(v)
        f, anchors = [], []
        for i in range(nu):
            for j in range(nv):
                i2, j2 = (i + 1) % nu, (j + 1) % nv
                f.append((i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2))
                uc = 2 * np.pi * (i + 0.5) / nu
                anchors.append((R * np.cos(uc), 0, R * np.sin(uc)))
        anchors = np.array(anchors)
    else:
        v, f = _ico()
    return np.asarray(v, float), f, anchors


def rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


LIGHT = np.array([-0.45, 0.65, -0.6])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def parse_res(s):
    """Размер самой картинки. Для «4:3 с полосами» — 1440×1080 (полосы добавляются при записи)."""
    if str(s) == RES_PILLAR:
        return 1440, 1080
    import re
    m = re.match(r"\s*(\d+)\s*[xх×]\s*(\d+)", str(s))
    if not m:
        return 1920, 1080
    return int(m.group(1)), int(m.group(2))


def canvas_res(s):
    """Размер итогового кадра в файле (с полосами, если они есть)."""
    if str(s) == RES_PILLAR:
        return 1920, 1080
    return parse_res(s)


KEY_EASE = ["Плавно", "Линейно", "Скачком"]


def _ease(u, mode):
    u = min(1.0, max(0.0, u))
    if mode == "Линейно":
        return u
    if mode == "Скачком":
        return 0.0
    return u * u * (3 - 2 * u)


def _scope_defs():
    """Что может храниться в ключе: (название, набор параметров, цвет ромбика)."""
    tabs = dict(TABS)
    out = [("Всё", {s["key"] for s in SPEC if s["tab"] != "render"}, "#ffc94a")]
    colors = {"bg": "#5aa9ff", "obj": "#6fdc8c", "obj2": "#3fc0a8", "obj3": "#c58cff", "sky": "#9fd8ff",
              "color": "#ff8f5a", "screen": "#b0b0b0"}
    for tab in ("bg", "obj", "obj2", "obj3", "sky"):
        out.append((tabs[tab], {s["key"] for s in SPEC if s["tab"] == tab}, colors[tab]))
    text_all = {s["key"] for s in SPEC if s["tab"] == "text"}
    layer_cols = ["#ff6fae", "#ff9fd0", "#e05a9a"]
    for i in range(1, TEXT_LAYERS + 1):
        pre = "text_" if i == 1 else f"t{i}_"
        ks = {k for k in text_all if k.startswith(pre)}
        if i == 1:
            ks.add("font_path")
        out.append((f"Текст: надпись {i}", ks, layer_cols[(i - 1) % 3]))
    out.append(("Текст: вся вкладка", text_all, "#ff4f8b"))
    for tab in ("color", "screen"):
        out.append((tabs[tab], {s["key"] for s in SPEC if s["tab"] == tab}, colors[tab]))
    return out


KEY_SCOPES = _scope_defs()
KEY_SCOPE_NAMES = [n for n, _ks, _c in KEY_SCOPES]
KEY_SCOPE_PARAMS = {n: ks for n, ks, _c in KEY_SCOPES}
KEY_SCOPE_COLOR = {n: c for n, _ks, c in KEY_SCOPES}


def scopes_for(names):
    """Подпись ключа по набору хранимых настроек: «Всё» или список частей."""
    names = set(names)
    if KEY_SCOPE_PARAMS["Всё"] <= names:
        return ["Всё"]
    full = [n for n in KEY_SCOPE_NAMES[1:] if KEY_SCOPE_PARAMS[n] <= names]
    if "Текст: вся вкладка" in full:
        full = [n for n in full if not n.startswith("Текст: надпись")]
    covered = set().union(*[KEY_SCOPE_PARAMS[n] for n in full]) if full else set()
    rest = names - covered
    if rest:                      # неполные части (например, осталась только бегущая строка)
        full += [n for n in KEY_SCOPE_NAMES[1:] if n not in full and KEY_SCOPE_PARAMS[n] & rest
                 and not (n == "Текст: вся вкладка" and any(KEY_SCOPE_PARAMS[m] & rest for m in full))][:1]
    return full or ["Всё"]


def key_scopes(key):
    """Названия областей, которые хранит ключ (у старых ключей поля нет — значит «Всё»)."""
    sc = key.get("s")
    return list(sc) if sc else ["Всё"]


def eval_keys(p, t):
    """Значения настроек в момент t по ключевым кадрам (ключи — время от начала фрагмента).
    Каждая настройка анимируется только по тем ключам, в которых она есть; если её нет
    ни в одном ключе — берётся значение из панели. Числа и цвета плавно перетекают,
    переключатели и тексты меняются в момент следующего ключа."""
    kf = p.get("keyframes")
    if not kf or not kf.get("keys") or not kf.get("on", True):
        return p
    rel = t - float(p.get("clip_start", 0.0))
    mode = kf.get("ease", "Плавно")
    tracks = {}
    for key in sorted(kf["keys"], key=lambda k: k["t"]):
        kt = float(key["t"])
        for k, v in key["p"].items():
            tracks.setdefault(k, []).append((kt, v))
    out = dict(p)
    for k, tr in tracks.items():
        s = SPEC_BY_KEY.get(k)
        if s is None or k in RENDER_KEYS:
            continue
        if rel <= tr[0][0] or len(tr) == 1:
            out[k] = tr[0][1]
            continue
        if rel >= tr[-1][0]:
            out[k] = tr[-1][1]
            continue
        j = 1
        while tr[j][0] <= rel:
            j += 1
        (ta, va), (tb, vb) = tr[j - 1], tr[j]
        e = _ease((rel - ta) / max(1e-6, tb - ta), mode)
        kind = s["kind"]
        try:
            if kind in ("float", "num"):
                out[k] = float(va) + (float(vb) - float(va)) * e
            elif kind == "int":
                out[k] = int(round(float(va) + (float(vb) - float(va)) * e))
            elif kind == "color":
                ca, cb = hex2rgb(va), hex2rgb(vb)
                out[k] = "#%02x%02x%02x" % tuple(int(round((x + (y - x) * e) * 255)) for x, y in zip(ca, cb))
            else:
                out[k] = va
        except (TypeError, ValueError):
            out[k] = va
    return out


def frag_fade(p, t, frame):
    """Видимость всего фрагмента (0..1) и сила помех при мерцающем появлении/уходе."""
    try:
        clip0 = float(p["clip_start"])
        clip1 = clip0 + max(0.1, float(p["clip_len"]))
    except (KeyError, TypeError, ValueError):
        return 1.0, 0.0
    if t < clip0 - 1e-6 or t > clip1 + 1e-6:
        return 1.0, 0.0                      # вне фрагмента (листаете трек) — всё видно
    fin, fout = str(p.get("frag_in", "")), str(p.get("frag_out", ""))
    f, flick = 1.0, False
    if not fin.startswith("Нет"):
        q = (t - clip0) / max(0.05, float(p.get("frag_in_len", 1.0)))
        if q < f:
            f, flick = q, fin.startswith("Мерцает")
    if not fout.startswith("Нет"):
        q = (clip1 - t) / max(0.05, float(p.get("frag_out_len", 1.0)))
        if q < f:
            f, flick = q, fout.startswith("Мерцает")
    f = min(1.0, max(0.0, f))
    if f >= 1.0:
        return 1.0, 0.0
    if not flick:
        return f, 0.0
    h = np.random.default_rng([int(p.get("seed", 1)), 4242, int(frame)]).random()
    if h > f ** 0.6:                         # кадр «не поймался»
        return 0.0, 1.0 - f
    return 0.45 + 0.55 * f, 1.0 - f
