# -*- coding: utf-8 -*-
"""
Отрисовка кадров на видеокарте (OpenGL 3.3 через moderngl).

Как устроен кадр:
  1. ФОН       — шейдер рисует градиент / плазму / сетку / таблицу / шум прямо на GPU.
  2. ГЕОМЕТРИЯ — спектр, волна, частицы, 3D-фигуры, звёзды и горы: процессор только
                 считает координаты треугольников (numpy, это доли миллисекунды),
                 растеризует видеокарта одним вызовом.
  3. ТЕКСТ     — надпись и VHS-интерфейс рисуются PIL в прозрачный слой, только когда
                 текст поменялся, и накладываются текстурой.
  4. ЦВЕТ      — яркость/оттенок/тонировка/вспышки/шлейф (шейдер).
  5. ПИКСЕЛИ   — глитч-блоки, дизеринг, палитра (шейдер).
  6. ЭКРАН     — увеличение до итогового размера + VHS/ЭЛТ-эффекты (шейдер).
Шаги 1–5 идут в маленьком "внутреннем" разрешении (размер пикселя), шаг 6 — в итоговом.
"""
import math
import os
import queue
import subprocess
import tempfile
import threading

import numpy as np
import moderngl
from PIL import Image, ImageDraw, ImageFont

import core as C

# ============================================================================
#  ШЕЙДЕРЫ
# ============================================================================
GLSL_HASH = """
uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
int imod(int a, int b) { return a - b * int(floor(float(a) / float(b))); }
float h1(uint a) { return float(pcg(a)) * (1.0 / 4294967295.0); }
float h2(int x, int y, uint s) { return h1(pcg(uint(x) ^ pcg(uint(y) ^ s))); }
float h3(int x, int y, int z, uint s) { return h1(pcg(uint(x) ^ pcg(uint(y) ^ pcg(uint(z) ^ s)))); }
float vnoise(float x, float z, uint s) {
    float x0 = floor(x), z0 = floor(z);
    float fx = x - x0, fz = z - z0;
    float ux = fx * fx * (3.0 - 2.0 * fx), uz = fz * fz * (3.0 - 2.0 * fz);
    int ix = int(x0), iz = int(z0);
    float a = h2(ix, iz, s), b = h2(ix + 1, iz, s);
    float c = h2(ix, iz + 1, s), d = h2(ix + 1, iz + 1, s);
    return mix(mix(a, b, ux), mix(c, d, ux), uz);
}
"""

VS_FULL = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

FS_BG = """
#version 330
uniform vec2 res;
uniform int mode;
uniform vec3 c1, c2, grid_c, sun1, sun2, ground;
uniform float horizon, react, bass, kick, vol, travel, t;
uniform int sun_on, thick;
uniform float sun_r, glow, fr, pl_scale, pl_hue;
uniform uint seed;
out vec4 frag;
""" + GLSL_HASH + """
vec3 hexc(int v) { return vec3(float((v >> 16) & 255), float((v >> 8) & 255), float(v & 255)) / 255.0; }

vec3 smpte(vec2 p) {
    int top[7] = int[7](0xc0c0c0, 0xc0c000, 0x00c0c0, 0x00c000, 0xc000c0, 0xc00000, 0x0000c0);
    int mid[7] = int[7](0x0000c0, 0x131313, 0xc000c0, 0x131313, 0x00c0c0, 0x131313, 0xc0c0c0);
    float y1 = floor(res.y * 0.67), y2 = floor(res.y * 0.75);
    int i = clamp(int(floor(p.x * 7.0 / res.x)), 0, 6);
    if (p.y < y1) return hexc(top[i]);
    if (p.y < y2) return hexc(mid[i]);
    float xf = p.x / res.x;
    float e[7] = float[7](5.0/28.0, 10.0/28.0, 15.0/28.0, 20.0/28.0, 20.0/28.0 + 1.0/21.0,
                          20.0/28.0 + 2.0/21.0, 20.0/28.0 + 3.0/21.0);
    int bot[8] = int[8](0x00214c, 0xffffff, 0x32006a, 0x131313, 0x090909, 0x131313, 0x1d1d1d, 0x131313);
    int k = 7;
    for (int j = 6; j >= 0; j--) if (xf < e[j]) k = j;
    return hexc(bot[k]);
}

vec3 sky_sun(vec2 p, float yn, vec3 col) {
    float hy = res.y * horizon;
    col = mix(c1, c2, clamp(yn / horizon, 0.0, 1.0));
    if (sun_on == 1) {
        float cx = res.x * 0.5, cy = hy - sun_r * 0.35;
        float dy = (p.y - cy) / sun_r;
        if (abs(dy) < 1.0) {
            bool cut = false;
            if (dy > 0.05) cut = fract(dy * 7.0 - t * 0.6) < dy * 0.55;
            float hw = sun_r * sqrt(1.0 - dy * dy);
            if (!cut && abs(p.x - cx) <= hw) col = mix(sun1, sun2, (dy + 1.0) * 0.5);
        }
    }
    if (p.y >= floor(hy)) col = ground;
    return col;
}

void main() {
    vec2 p = vec2(gl_FragCoord.x - 0.5, res.y - gl_FragCoord.y + 0.5 - 1.0);  // пиксель, y вниз
    float yn = p.y / max(1.0, res.y - 1.0);
    vec3 col;
    if (mode == 0) {
        col = mix(c1, c2, yn) * (1.0 + 0.35 * react * bass);
    } else if (mode == 1) {
        col = c1 * (1.0 + 0.5 * react * kick);
    } else if (mode == 2) {
        float n = h2(int(p.x), int(p.y), seed) * (0.55 + 0.45 * react * vol);
        col = n * (0.6 + 0.4 * c2) + c1 * 0.5;
    } else if (mode == 3) {
        col = smpte(p) * (0.92 + 0.15 * react * bass);
    } else if (mode == 4) {
        float sc = pl_scale * 3.0;
        float x = (-1.0 + 2.0 * p.x / max(1.0, res.x - 1.0)) * sc * res.x / res.y;
        float y = (-1.0 + 2.0 * yn) * sc;
        float tt = travel * 1.2;
        float v = (sin(x + tt) + sin(y * 1.3 - tt * 1.1) + sin((x + y) * 0.8 + tt * 0.7)
                   + sin(sqrt(x * x + y * y + 1e-3) * 2.2 - tt * 1.5)) / 4.0;
        float ph = pl_hue + 0.15 * react * bass;
        col = 0.5 + 0.5 * cos(6.2831853 * (v + ph + vec3(0.0, 0.33, 0.67)));
        col *= 0.85 + 0.3 * vol;
    } else if (mode == 5) {
        col = sky_sun(p, yn, col);
        float hy = res.y * horizon, cx = res.x * 0.5, f = res.y * 0.9;
        float d = p.y - hy;
        if (d >= f / 30.0) {                          // линии, уходящие к горизонту
            float k = floor((p.x - cx) / d + 0.5);
            if (abs(p.x - cx - k * d) <= max(0.5, abs(k) * 0.5)) col = grid_c * glow * 0.8;
        }
        if (d > 0.0) {                                // поперечные линии, бегут на зрителя
            float ext = (thick == 1) ? 1.0 : 0.5;
            float za = f / (d + ext);
            float zb = (d - 0.5 > 0.0) ? f / (d - 0.5) : 1e9;
            float n = floor(zb + fr);
            if (n >= 1.0 && n <= 60.0 && n > za + fr) {
                float z = n - fr;
                if (z > 0.05) col = mix(c1, grid_c, min(1.0, 4.0 / z)) * glow;
            }
        }
    } else if (mode == 6) {
        col = sky_sun(p, yn, col);
    } else {
        col = mix(c1, c2, yn);
    }
    frag = vec4(col, 1.0);
}
"""

FS_SKY = """
#version 330
uniform vec2 res;
uniform int overlay;            // 1 — только явления (сияние, звёзды, молнии) поверх другого фона
uniform int lowpoly;
uniform float t, tod, cloud, scale, facet, glow, stars, drift, react, bass, high, vol;
uniform vec2 lum;               // луна / солнце, пиксели (y вниз)
uniform float lum_r;
uniform vec3 moon_c, sun_c, tint;
uniform float tint_k;
uniform int aur_on;
uniform float aur_int, aur_y, aur_t;
uniform vec3 aur_c1, aur_c2;
uniform int ss_n;
uniform vec4 ss[8];             // голова xy, хвост zw
uniform vec2 ssw[8];            // яркость, толщина
uniform vec3 ss_c;
uniform float lt_f;             // вспышка 0..1 (уже с яркостью)
uniform vec2 lt_p;
uniform vec3 lt_c;
uniform int bolt_n, bolt_m;
uniform vec2 bolt[24];
uniform float bolt_a, bolt_w;
uniform uint seed;
out vec4 frag;
""" + GLSL_HASH + """
float fbm(vec2 q, int oct, uint s) {
    float a = 0.5, v = 0.0, n = 0.0;
    for (int i = 0; i < 6; i++) {
        if (i >= oct) break;
        v += a * vnoise(q.x, q.y, s + uint(i) * 131u);
        n += a;
        q = mat2(1.6, 1.2, -1.2, 1.6) * q + vec2(3.1, 1.7);
        a *= 0.5;
    }
    return v / n;
}

// «сырая» плотность облаков в точке uv (x 0..aspect, y 0..1 вниз); layer 0 — дальний слой, 1 — ближний
float craw(vec2 uv, int layer, int oct) {
    float sc = scale * (layer == 1 ? 1.0 : 0.55);
    vec2 q = vec2(uv.x * 1.7, uv.y * 3.4) / sc;
    q.x -= drift * (layer == 1 ? 1.0 : 0.5) / sc;
    q += (layer == 1 ? vec2(0.0) : vec2(17.3, 5.1));
    uint s = seed + (layer == 1 ? 7u : 29u);
    vec2 w = vec2(vnoise(q.x * 0.5, q.y * 0.5 + t * 0.01, s + 1000u),
                  vnoise(q.x * 0.5 + 5.2, q.y * 0.5 - t * 0.008, s + 2000u));
    float d = fbm(q + (w - 0.5) * 0.7, oct, s);
    return d + (uv.y - 0.45) * 0.10;                   // к горизонту облаков больше
}
float clo(int layer) { return mix(0.70, 0.26, cloud * (layer == 1 ? 1.0 : 0.75)); }
float dens(vec2 uv, int layer, int oct) { float lo = clo(layer); return smoothstep(lo, lo + 0.07, craw(uv, layer, oct)); }

// палитра по времени суток: 0 ночь · 0.25 сумерки · 0.5 закат · 0.75 утро · 1 день
vec3 pal5(float x, vec3 a, vec3 b, vec3 c, vec3 d, vec3 e) {
    x = clamp(x, 0.0, 1.0) * 4.0;
    if (x < 1.0) return mix(a, b, smoothstep(0.0, 1.0, x));
    if (x < 2.0) return mix(b, c, smoothstep(0.0, 1.0, x - 1.0));
    if (x < 3.0) return mix(c, d, smoothstep(0.0, 1.0, x - 2.0));
    return mix(d, e, smoothstep(0.0, 1.0, x - 3.0));
}

float seg_d(vec2 p, vec2 a, vec2 b, out float h) {
    vec2 pa = p - a, ba = b - a;
    h = clamp(dot(pa, ba) / max(1e-6, dot(ba, ba)), 0.0, 1.0);
    return length(pa - ba * h);
}

void main() {
    vec2 p = vec2(gl_FragCoord.x - 0.5, res.y - gl_FragCoord.y + 0.5 - 1.0);
    vec2 uv = p / res.y;
    float yn = p.y / max(1.0, res.y - 1.0);
    float px = res.y / 270.0;                          // «пиксель» эталонного размера
    float night = 1.0 - smoothstep(0.22, 0.5, tod);
    float moonw = 1.0 - smoothstep(0.3, 0.5, tod);
    float sunw = smoothstep(0.38, 0.55, tod);
    float dayw = smoothstep(0.55, 0.9, tod);
    if (overlay == 1) { night = 1.0; moonw = 0.0; sunw = 0.0; dayw = 0.0; }

    vec3 emit = vec3(0.0);                             // свет явлений (для режима поверх)
    vec3 col = vec3(0.0);

    // ---------- небо
    if (overlay == 0) {
        vec3 zen = pal5(tod, vec3(0.012, 0.022, 0.065), vec3(0.04, 0.06, 0.18), vec3(0.16, 0.17, 0.40),
                        vec3(0.28, 0.46, 0.78), vec3(0.20, 0.45, 0.88));
        vec3 hor = pal5(tod, vec3(0.07, 0.10, 0.19), vec3(0.30, 0.27, 0.42), vec3(1.0, 0.52, 0.28),
                        vec3(0.88, 0.80, 0.72), vec3(0.66, 0.82, 0.97));
        float gy = pow(clamp(yn, 0.0, 1.0), 1.6);
        col = mix(zen, hor, gy);
        float overcast = smoothstep(0.65, 1.0, cloud);
        col = mix(col, vec3(dot(col, vec3(0.3, 0.55, 0.15))) * 0.85, overcast * 0.6);

        // звёзды
        float sv = night * stars * smoothstep(1.05, 0.55, yn);
        if (sv > 0.0) {
            float cs = max(2.0, px * 3.2);
            vec2 ci = floor(p / cs);
            int ix = int(ci.x), iy = int(ci.y);
            float h = h2(ix, iy, seed + 5u);
            float dens_s = 0.10 * min(stars, 1.5);
            if (h < dens_s) {
                vec2 sp = (ci + 0.2 + 0.6 * vec2(h2(ix, iy, seed + 6u), h2(ix, iy, seed + 7u))) * cs;
                float big = h < dens_s * 0.08 ? 2.0 : 1.0;
                float rad = max(0.55, 0.55 * px) * big;
                float d = length(p - sp);
                float hh = h2(ix, iy, seed + 8u);
                float tw = 0.55 + 0.45 * sin(t * (1.5 + 4.0 * hh) + hh * 40.0) + react * high * 0.6 * hh;
                float b = exp(-d * d / (rad * rad)) * (0.35 + 0.65 * hh) * tw;
                col += vec3(0.85, 0.9, 1.0) * b * sv * 1.4;
            }
        }
    }

    // ---------- северное сияние (за облаками)
    if (aur_on == 1) {
        float av = aur_int * (overlay == 1 ? 1.0 : (1.0 - smoothstep(0.4, 0.62, tod)));
        float asp = res.x / res.y;
        for (int k = 0; k < 2; k++) {
            float kk = float(k);
            float x = uv.x + kk * 3.7;
            float yc = aur_y - kk * 0.09 + 0.07 * sin(x * 1.9 + aur_t * 0.35 + kk)
                       + 0.035 * sin(x * 5.1 - aur_t * 0.6) + 0.02 * sin(x * 11.0 + aur_t * 0.9);
            float hgt = yc - uv.y;                       // насколько выше нижнего края
            if (hgt > -0.03) {
                float edge = smoothstep(-0.03, 0.012, hgt);
                float fall = exp(-max(hgt, 0.0) / (0.16 + 0.08 * kk));
                float rays = vnoise(x * 34.0 + aur_t * 0.7, kk * 7.0 + aur_t * 0.05, seed + 300u);
                rays = 0.35 + 0.65 * rays * rays;
                float mask = smoothstep(0.25, 0.75, vnoise(x * 1.2 + aur_t * 0.08, kk * 3.0, seed + 301u));
                float a = edge * fall * rays * mask * av * (1.0 - 0.45 * kk);
                vec3 ac = mix(aur_c1, aur_c2, smoothstep(0.0, 0.3, hgt));
                emit += ac * a * 0.9;
            }
        }
    }

    // ---------- падающие звёзды
    for (int i = 0; i < 8; i++) {
        if (i >= ss_n) break;
        float h;
        float d = seg_d(p, ss[i].xy, ss[i].zw, h);       // h: 0 у головы, 1 у хвоста
        float w = ssw[i].y;
        float along = pow(1.0 - h, 1.6);
        float b = exp(-d * d / (w * w)) * along + exp(-d / (w * 3.0)) * 0.25 * along;
        float head = exp(-dot(p - ss[i].xy, p - ss[i].xy) / (w * w * 2.5));
        emit += ss_c * (b + head * 1.2) * ssw[i].x * (overlay == 1 ? 1.0 : mix(1.0, 0.35, dayw));
    }

    if (overlay == 0) col += emit;

    // ---------- луна / солнце
    vec2 L = lum / res.y;
    float R = lum_r / res.y;
    float r = length(uv - L);
    vec3 lc = moon_c * moonw + sun_c * sunw;
    float halo = 0.0, disc = 0.0;
    if (overlay == 0 && R > 0.0) {
        float rr = r;
        if (lowpoly == 1) {                              // многоугольная луна
            float ang = atan(uv.y - L.y, uv.x - L.x);
            float n = 11.0, seg = 6.2831853 / n;
            rr = r * cos(mod(ang + 0.2, seg) - seg * 0.5) / cos(seg * 0.5);
        }
        disc = smoothstep(R, R * 0.93, rr);
        float tex = 1.0;
        if (moonw > 0.0) {                               // «моря» на луне
            vec2 m = (uv - L) / max(R, 1e-4);
            tex = 1.0 - 0.3 * moonw * smoothstep(0.42, 0.66, fbm(m * 1.6 + 3.0, 3, seed + 400u));
        }
        float hb = 1.0 + 0.35 * react * bass;
        halo = glow * hb * (moonw * (0.5 * exp(-max(r - R, 0.0) / (R * 1.3)) + 0.2 * exp(-r / (R * 6.0)))
                          + sunw * (0.55 * exp(-max(r - R, 0.0) / (R * 1.6)) + 0.16 * exp(-r / (R * 6.0))));
        col = mix(col, lc * tex * (moonw * 0.92 + sunw * 1.6), disc * (moonw + sunw));
        col += lc * halo * (1.0 - disc * moonw * 0.85);
    }

    // ---------- облака
    vec3 lit = pal5(tod, vec3(0.26, 0.30, 0.42), vec3(0.42, 0.38, 0.52), vec3(1.0, 0.66, 0.52),
                    vec3(1.0, 0.96, 0.92), vec3(1.0, 1.0, 1.0));
    vec3 shd = pal5(tod, vec3(0.035, 0.045, 0.085), vec3(0.11, 0.10, 0.19), vec3(0.32, 0.22, 0.36),
                    vec3(0.56, 0.56, 0.64), vec3(0.62, 0.67, 0.76));
    float overcast = smoothstep(0.65, 1.0, cloud);
    lit *= 1.0 - 0.32 * overcast * dayw;
    shd *= 1.0 - 0.25 * overcast;
    float dn = 0.0;
    if (overlay == 0 && cloud > 0.0) {
        vec2 cuv = uv;
        float fvar = 1.0;
        if (lowpoly == 1) {                              // треугольная сетка: всё считаем в центре грани
            float cs = facet * res.y * 0.07;
            vec2 g = p / cs;
            float v = g.y / 0.8660254, u = g.x - v * 0.5;
            vec2 iu = floor(vec2(u, v));
            vec2 f = vec2(u, v) - iu;
            bool up = f.x + f.y > 1.0;
            vec2 cl = iu + (up ? vec2(2.0 / 3.0) : vec2(1.0 / 3.0));
            cuv = vec2((cl.x + cl.y * 0.5) * cs, cl.y * 0.8660254 * cs) / res.y;
            fvar = 0.94 + 0.12 * h3(int(iu.x), int(iu.y), up ? 1 : 0, seed + 77u);
        }
        vec2 toL = normalize(L - cuv + vec2(1e-5));
        float rc = length(cuv - L);
        float near_l = exp(-rc / (max(R, 0.02) * 5.0));
        float lw = moonw + 0.45 * sunw;                  // насколько сильно светило подсвечивает облака
        for (int layer = 0; layer < 2; layer++) {
            float lo = clo(layer);
            float dr = craw(cuv, layer, 5);
            float d = smoothstep(lo, lo + 0.07, dr);
            if (d <= 0.001) continue;
            float dr2 = craw(cuv + toL * min(0.03, rc * 0.5), layer, 5);
            float th = clamp((dr - lo) / 0.28, 0.0, 1.0); // толщина: середина облака темнее
            float gk = smoothstep(0.0, max(R, 0.02) * 3.0, rc);   // у самого светила направленную тень не считаем
            float shade = clamp(0.62 + (dr - dr2) * 5.0 * gk - th * 0.45 * mix(0.4, 1.0, gk), 0.0, 1.0);
            vec3 cc = mix(shd, lit, shade) * fvar;
            if (layer == 0) cc = mix(cc, col, 0.3);      // дальний слой бледнее
            // подсветка от луны / солнца: тонкие края светятся, серебристая кайма
            float edge = 1.0 - smoothstep(0.0, 0.5, th);
            cc += lc * glow * near_l * lw * (0.3 * (1.0 - th) + 0.45 * edge);
            cc += lc * halo * (1.0 - th) * 0.35;
            cc += sun_c * sunw * glow * exp(-rc / (max(R, 0.02) * 1.3)) * (1.0 - th * 0.6) * 0.9;  // облако на фоне солнца светится
            // вспышка молнии внутри облаков
            if (lt_f > 0.0) {
                float fl = lt_f * exp(-length(cuv * res.y - lt_p) / (res.y * 0.28));
                cc += lt_c * fl * (0.35 + 1.1 * th);
            }
            float a = d * (layer == 1 ? (0.8 + 0.18 * th) : 0.65);
            col = mix(col, cc, a);
            dn = max(dn, d * (layer == 1 ? 1.0 : 0.6));
        }
        // лучи солнца в просветах
        if (sunw > 0.0 && glow > 0.0) {
            float occ = 0.0;
            for (int k = 1; k <= 6; k++) {
                vec2 q = mix(cuv, L, float(k) / 7.0);
                occ += 1.0 - dens(q, 1, 3);
            }
            occ /= 6.0;
            float rays = occ * exp(-r / max(R * 8.0, 0.05)) * 0.3 * glow * sunw;
            col += sun_c * rays * (1.0 - dn * 0.5);
        }
    }

    // ---------- молния: разряд и общая вспышка
    float bolt_i = 0.0;
    if (bolt_a > 0.0 && bolt_n > 1) {
        float dmin = 1e9, fr = 0.0;
        for (int i = 0; i < 23; i++) {
            if (i >= bolt_n + bolt_m - 1) break;
            if (i == bolt_n - 1) continue;               // разрыв между стволом и веткой
            float h;
            float d = seg_d(p, bolt[i], bolt[i + 1], h);
            float wscale = i < bolt_n - 1 ? 1.0 : 0.6;
            d /= wscale;
            if (d < dmin) {
                dmin = d;
                fr = i < bolt_n - 1 ? (float(i) + h) / float(bolt_n - 1) : 1.0;
            }
        }
        float emerge = smoothstep(0.0, 0.18, fr);       // выходит из облака
        bolt_i = bolt_a * emerge * (exp(-dmin * dmin / (bolt_w * bolt_w)) * 1.6 + exp(-dmin / (bolt_w * 5.0)) * 0.45);
    }
    if (overlay == 0) {
        col += lt_c * (bolt_i + lt_f * 0.10);
        if (tint_k > 0.0)
            col = mix(col, vec3(dot(col, vec3(0.299, 0.587, 0.114))) * tint * 1.8, tint_k);
        frag = vec4(col, 1.0);
    } else {
        float fl = lt_f * 0.55 * exp(-length(p - lt_p) / (res.y * 0.3));
        vec3 e = emit + lt_c * (bolt_i + fl);
        float a = clamp(max(e.r, max(e.g, e.b)), 0.0, 1.0);
        frag = vec4(e / max(a, 1e-4), a);
    }
}
"""

VS_GEO = """
#version 330
uniform vec2 res;
in vec2 in_pos;
in vec4 in_col;
out vec4 v_col;
void main() {
    vec2 q = in_pos + 0.5;
    gl_Position = vec4(q.x / res.x * 2.0 - 1.0, 1.0 - q.y / res.y * 2.0, 0.0, 1.0);
    v_col = in_col;
}
"""

FS_GEO = """
#version 330
in vec4 v_col;
out vec4 frag;
void main() { frag = v_col; }
"""

VS_TEX = """
#version 330
uniform vec2 res;
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos.x / res.x * 2.0 - 1.0, 1.0 - in_pos.y / res.y * 2.0, 0.0, 1.0);
    v_uv = in_uv;
}
"""

FS_TEX = """
#version 330
uniform sampler2D tex;
in vec2 v_uv;
out vec4 frag;
uniform float amul;
uniform float cmul;
void main() { vec4 c = texture(tex, v_uv); frag = vec4(c.rgb * cmul, c.a * amul); }
"""

VS_TGEO = """
#version 330
uniform vec2 res;
in vec2 in_pos;
in vec2 in_uv;
in float in_shade;
out vec2 v_uv;
out float v_shade;
void main() {
    vec2 q = in_pos + 0.5;
    gl_Position = vec4(q.x / res.x * 2.0 - 1.0, 1.0 - q.y / res.y * 2.0, 0.0, 1.0);
    v_uv = in_uv;
    v_shade = in_shade;
}
"""

FS_TGEO = """
#version 330
uniform sampler2D tex;
in vec2 v_uv;
in float v_shade;
out vec4 frag;
void main() { frag = vec4(texture(tex, v_uv).rgb * v_shade, 1.0); }
"""

FS_COLOR = """
#version 330
// Цвет. На входе — цвет, умноженный на прозрачность (premultiplied), на выходе — «чистый» цвет + прозрачность.
uniform sampler2D scene;
uniform sampler2D prev;
uniform float bright, contrast, tint_amt, flash, trails;
uniform mat3 M;
uniform int use_m, tint_on, invert, has_prev, opaque;
uniform vec3 tint_col;
out vec4 frag;
void main() {
    ivec2 ip = ivec2(gl_FragCoord.xy);
    vec4 s = texelFetch(scene, ip, 0);
    float a = (opaque == 1) ? 1.0 : clamp(s.a, 0.0, 1.0);
    vec3 c = (opaque == 1) ? s.rgb : (a > 0.0 ? s.rgb / a : vec3(0.0));
    c = (c - 0.5) * contrast + 0.5 + bright;
    if (use_m == 1) c = M * c;
    if (tint_on == 1) {
        float y = dot(c, vec3(0.299, 0.587, 0.114));
        c = c * (1.0 - tint_amt) + y * tint_col * 1.1 * tint_amt;
    }
    c += flash;
    if (invert == 1) c = 1.0 - clamp(c, 0.0, 1.0);
    if (has_prev == 1) {
        vec4 pv = texelFetch(prev, ip, 0);
        if (opaque == 1) {
            c = max(c, pv.rgb * trails);
        } else {
            float pa = pv.a * trails;
            if (pa > a) c = (a > 0.0) ? max(c, pv.rgb) : pv.rgb;
            a = max(a, pa);
        }
    }
    if (a <= 0.0) c = vec3(0.0);
    frag = vec4(c, a);
}
"""

FS_PIX = """
#version 330
uniform sampler2D src;
uniform ivec2 isz;
uniform int nblk, npal, dn, quant, amode;   // amode: 0 — непрозрачно, 1 — жёсткая прозрачность, 2 — мягкая
uniform vec4 blk[12];
uniform vec2 blkx[12];
uniform vec3 pal[16];
uniform float damt;
out vec4 frag;
int imod(int a, int b) { return a - b * int(floor(float(a) / float(b))); }
int B2(int x, int y) { return (y == 0) ? (x == 0 ? 0 : 2) : (x == 0 ? 3 : 1); }
float bayer(ivec2 p, int n) {
    int L = (n == 2) ? 1 : ((n == 4) ? 2 : 3);
    int v = 0;
    for (int l = 0; l < L; l++) v = v * 4 + B2((p.x >> l) & 1, (p.y >> l) & 1);
    return (float(v) + 0.5) / float(n * n);
}
void main() {
    ivec2 p = ivec2(int(gl_FragCoord.x), isz.y - 1 - int(gl_FragCoord.y));   // y вниз
    int sw = 0;
    for (int i = nblk - 1; i >= 0; i--) {
        vec4 b = blk[i];
        if (float(p.x) >= b.x && float(p.x) < b.x + b.z && float(p.y) >= b.y && float(p.y) < b.y + b.w) {
            int w = int(b.z), x0 = int(b.x);
            p.x = x0 + imod(p.x - x0 - int(blkx[i].x), w);
            if (blkx[i].y > 0.5) sw++;
        }
    }
    vec4 s = texelFetch(src, ivec2(p.x, isz.y - 1 - p.y), 0);
    vec3 c = s.rgb;
    float a = (amode == 0) ? 1.0 : ((amode == 1) ? step(0.5, s.a) : clamp(s.a, 0.0, 1.0));
    for (int k = 0; k < sw % 3; k++) c = c.gbr;
    if (quant == 1) {
        c = clamp(c, 0.0, 1.0);
        if (dn > 0) c = clamp(c + (bayer(p, dn) - 0.5) * damt, 0.0, 1.0);
        if (npal == 0) {
            c = floor(c * 3.0 + 0.5) / 3.0;
        } else {
            vec3 best = pal[0];
            float bd = 1e9;
            for (int i = 0; i < npal; i++) {
                vec3 d = c - pal[i];
                float dd = 2.0 * d.r * d.r + 4.0 * d.g * d.g + 3.0 * d.b * d.b;
                if (dd < bd) { bd = dd; best = pal[i]; }
            }
            c = best;
        }
    }
    frag = vec4(c, a);
}
"""

FS_SCREEN_A = """
#version 330
uniform sampler2D pix;
uniform ivec2 isz, osz;
uniform float t, jit, trk;
uniform int sh;
uniform uint seed;
out vec4 frag;
""" + GLSL_HASH + """
// Проход A: увеличение до итогового размера + дрожание строк + полоса трекинга + сдвиг RGB.
// Дальше работаем с цветом, умноженным на прозрачность: эффекты ложатся только на объекты.
float band(int y) {
    if (trk <= 0.0) return 0.0;
    float H = float(osz.y);
    float pos = (mod(t * 0.12, 1.4) - 0.2) * H;
    float d = (float(y) - pos) / (H * 0.07);
    return exp(-d * d);
}
vec4 base(int x, int y) {
    int sx = clamp(int(floor((float(x) + 0.5) * float(isz.x) / float(osz.x))), 0, isz.x - 1);
    int sy = clamp(int(floor((float(y) + 0.5) * float(isz.y) / float(osz.y))), 0, isz.y - 1);
    vec4 s = texelFetch(pix, ivec2(sx, isz.y - 1 - sy), 0);
    return vec4(s.rgb * s.a, s.a);
}
vec4 s0(int x, int y, int off, float bnd) {
    vec4 c = base(imod(x - off, osz.x), y);
    if (bnd > 0.001 && h3(x / 4, y, 41, seed) > 0.75) c.rgb += bnd * trk * 0.6 * c.a;
    return c;
}
void main() {
    int W = osz.x, H = osz.y;
    int x = int(gl_FragCoord.x), y = H - 1 - int(gl_FragCoord.y);
    float bnd = band(y);
    float off = 0.0;
    if (jit > 0.0) {
        float nz = vnoise(float(y) / float(H) * 40.0 + t * 3.0, t * 7.0, 3u) - 0.5;
        off += nz * jit * float(W) * 0.012 + (h2(y, 17, seed) - 0.5) * jit * float(W) * 0.003;
    }
    if (trk > 0.0) off += bnd * trk * float(W) * 0.04 * (h2(y, 29, seed) - 0.3);
    int io = int(round(off));
    vec4 c;
    if (sh == 0) c = s0(x, y, io, bnd);
    else {
        vec4 r = s0(imod(x - sh, W), y, io, bnd), g = s0(x, y, io, bnd), b = s0(imod(x + sh, W), y, io, bnd);
        c = vec4(r.r, g.g, b.b, max(g.a, max(r.a, b.a)));
    }
    frag = c;
}
"""

FS_SCREEN_B = """
#version 330
uniform sampler2D stage;
uniform ivec2 osz;
uniform float bl, sc, nl, gr, vg, flick, curvek;
uniform int bk, gs, ndrop, omode;   // omode: 0 обычный кадр, 1 хромакей, 2 прозрачность (ProRes/PNG), 3 шахматка
uniform int hard;                   // 1 — прозрачность «да/нет» (для хромакея)
uniform float fade;                 // видимость всего фрагмента (появление / уход)
uniform sampler2D under;            // видео концерта под визуализацией (чистое)
uniform int under_on;
uniform vec2 under_s;
uniform float under_k;
uniform vec3 keyc;
uniform vec4 drop[24];
uniform float dropv[24];
uniform uint seed;
out vec4 frag;
""" + GLSL_HASH + """
// Проход B: изгиб ЭЛТ + размытие цвета + выпадения + развёртка + зерно + виньетка + мерцание + вывод.
const vec3 TY = vec3(0.299, 0.587, 0.114);
const vec3 TI = vec3(0.596, -0.274, -0.322);
const vec3 TQ = vec3(0.211, -0.523, 0.312);
vec4 S(int x, int y) { return texelFetch(stage, ivec2(clamp(x, 0, osz.x - 1), osz.y - 1 - y), 0); }
vec3 underc(int x, int y) {
    if (under_on == 0) return vec3(0.0);
    vec2 uv = vec2(0.5 + ((float(x) + 0.5) / float(osz.x) - 0.5) * under_s.x,
                   0.5 + ((float(y) + 0.5) / float(osz.y) - 0.5) * under_s.y);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec3(0.0);
    return texture(under, uv).rgb * under_k;
}
void main() {
    int W = osz.x, H = osz.y;
    int x = int(gl_FragCoord.x), y = H - 1 - int(gl_FragCoord.y);
    int x_out = x, y_out = y;
    float mask = 1.0;
    if (curvek > 0.0) {
        float u = -1.0 + 2.0 * float(x) / float(W - 1);
        float v = -1.0 + 2.0 * float(y) / float(H - 1);
        float r2 = u * u + v * v;
        float su = u * (1.0 + curvek * r2), sv = v * (1.0 + curvek * r2);
        int xi = int(round((su + 1.0) * 0.5 * float(W - 1)));
        int yi = int(round((sv + 1.0) * 0.5 * float(H - 1)));
        bool valid = xi >= 0 && xi < W && yi >= 0 && yi < H;
        float edge = min(min(su + 1.0, 1.0 - su), min(sv + 1.0, 1.0 - sv));
        mask = clamp(edge * 40.0, 0.0, 1.0) * (valid ? 1.0 : 0.0);
        x = clamp(xi, 0, W - 1);
        y = clamp(yi, 0, H - 1);
    }
    vec4 s4 = S(x, y);
    vec3 c = s4.rgb;
    float a = s4.a;
    if (bl > 0.0) {
        float I = 0.0, Q = 0.0, Yb = 0.0;
        int x0 = x - bk / 2;
        for (int i = 0; i < bk; i++) {
            vec3 s = S(x0 + i, y).rgb;
            I += dot(s, TI);
            Q += dot(s, TQ);
        }
        I /= float(bk); Q /= float(bk);
        int k2 = max(1, bk / 4);
        int y0 = x - k2 / 2;
        for (int i = 0; i < k2; i++) Yb += dot(S(y0 + i, y).rgb, TY);
        Yb /= float(k2);
        float Y = dot(c, TY) * (1.0 - 0.4 * bl) + Yb * 0.4 * bl;
        c = vec3(Y + 0.956 * I + 0.621 * Q, Y - 0.272 * I - 0.647 * Q, Y - 1.106 * I + 1.703 * Q);
    }
    for (int i = 0; i < ndrop; i++) {
        vec4 d = drop[i];
        if (float(y) >= d.y && float(y) < d.y + d.w && float(x) >= d.x && float(x) < d.x + d.z) c = vec3(dropv[i]) * a;
    }
    if (sc > 0.0) {
        c *= 1.0 - sc * 0.6 * (0.5 + 0.5 * cos(6.2831853 * float(y) * nl / float(H)));
        c *= 1.0 + sc * 0.25;
    }
    if (gr > 0.0) {
        float u1 = max(h3(x / gs, y / gs, 7, seed), 1e-7);
        float u2 = h3(x / gs, y / gs, 8, seed);
        c += sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2) * gr * 0.16 * a;
    }
    if (vg > 0.0) {
        float xx = -1.0 + 2.0 * float(x) / float(W - 1);
        float yy = -1.0 + 2.0 * float(y) / float(H - 1);
        c *= clamp(1.0 - vg * 0.55 * (xx * xx * 0.8 + yy * yy), 0.0, 1.0);
    }
    c *= flick;
    if (omode == 0) {                                  // обычный кадр (при появлении/уходе — поверх концерта или чёрного)
        frag = vec4(mix(clamp(underc(x_out, y_out), 0.0, 1.0), clamp(c * mask, 0.0, 1.0), fade), 1.0);
        return;
    }
    a = clamp(a * mask, 0.0, 1.0) * fade;
    c = c * mask;
    if (hard == 1) a = step(0.5, a);
    vec3 st = (s4.a * mask > 0.002) ? clamp(c / max(s4.a * mask, 0.002), 0.0, 1.0) : vec3(0.0);
    if (omode == 1) {                                  // хромакей
        frag = vec4(mix(keyc, st, a), 1.0);
    } else if (omode == 2) {                           // настоящая прозрачность
        frag = vec4(st, a);
    } else if (omode == 4) {                           // визуализация поверх чистого видео концерта
        frag = vec4(mix(clamp(underc(x_out, y_out), 0.0, 1.0), st, a), 1.0);
    } else {                                           // превью: серая шахматка
        float ck = (((x_out / 16) + (y_out / 16)) % 2 == 0) ? 0.40 : 0.56;
        frag = vec4(mix(vec3(ck), st, a), 1.0);
    }
}
"""

# ============================================================================
#  ВИДЕО КОНЦЕРТА: кадры из файла через ffmpeg, синхронно со звуком
# ============================================================================
def probe_video(path):
    """(ширина, высота, длительность) видеопотока или None, если видео в файле нет."""
    import re
    if not C.FFMPEG or not path or not os.path.exists(path):
        return None
    try:
        r = subprocess.run([C.FFMPEG, "-hide_banner", "-i", path], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=20, **popen_kw())
    except Exception:
        return None
    txt = r.stderr.decode("utf-8", "ignore")
    m = re.search(r"Stream #[^\n]*Video:[^\n]*?(\d{2,5})x(\d{2,5})", txt)
    if not m:
        return None
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else 1e9
    return int(m.group(1)), int(m.group(2)), dur


class VideoSource:
    """Отдаёт кадр видео на момент t. Читает последовательно (для проигрывания и рендера),
    при перемотке перезапускает ffmpeg с нужного места."""

    def __init__(self, path, max_w, fps):
        info = probe_video(path)
        if info is None:
            raise RuntimeError("в файле нет видео: " + os.path.basename(str(path)))
        vw, vh, self.dur = info
        self.path, self.fps = path, float(fps)
        ow = min(int(max_w), vw)
        ow -= ow % 2
        oh = int(round(ow * vh / vw))
        oh -= oh % 2
        self.w, self.h = max(2, ow), max(2, oh)
        self.aspect = vw / vh
        self.nbytes = self.w * self.h * 3
        self.proc = None
        self.next_t = None
        self.cur = None
        self.cur_t = None
        self.serial = 0

    def _start(self, t):
        self.close()
        cmd = [C.FFMPEG, "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", self.path, "-an", "-sn",
               "-vf", f"fps={self.fps:g},scale={self.w}:{self.h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.nbytes * 2, **popen_kw())
        self.next_t = max(0.0, t)

    def get(self, t):
        if t < 0 or t > self.dur:
            return None
        half = 0.5 / self.fps
        if self.cur is not None and abs(t - self.cur_t) <= half:
            return self.cur
        if self.proc is None or self.next_t is None or t < self.next_t - 2 * half or t > self.next_t + 2.0:
            self._start(t)
        while self.next_t <= t + half:
            data = self.proc.stdout.read(self.nbytes)
            if len(data) < self.nbytes:          # конец файла
                self.close()
                return self.cur
            self.cur = np.frombuffer(data, np.uint8).reshape(self.h, self.w, 3)
            self.cur_t = self.next_t
            self.next_t += 1.0 / self.fps
            self.serial += 1
        return self.cur

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None
            self.next_t = None


KEY_COLORS = {"Зелёный": (0.0, 1.0, 0.0), "Синий": (0.0, 0.0, 1.0), "Пурпурный": (1.0, 0.0, 1.0)}


def key_rgb(p):
    return KEY_COLORS.get(p.get("key_color", "Зелёный"), (0.0, 1.0, 0.0))


def is_prores(p):
    return bool(p.get("transp_on")) and str(p.get("transp_format", "")).startswith("MOV")


BG_MODES = {"Low-poly море": 6, "Градиент": 0, "Однотонный": 1, "ТВ-шум": 2, "Тестовая таблица": 3, "Плазма": 4,
            "Сетка (синтвейв)": 5, "Low-poly горы": 6, "Звёзды": 7}


# ============================================================================
#  ГЕОМЕТРИЯ: всё рисуется цветными треугольниками в "пиксельных" координатах
# ============================================================================
def _pal5(x, cols):
    x = min(max(float(x), 0.0), 1.0) * 4.0
    i = min(3, int(x))
    f = x - i
    f = f * f * (3 - 2 * f)
    a, b = cols[i], cols[i + 1]
    return tuple(a[k] + (b[k] - a[k]) * f for k in range(3))


def sky_horizon_hex(p):
    """Цвет неба у горизонта (как в шейдере неба) — для тумана гор и моря."""
    hor = _pal5(p["sky_tod"], [(0.07, 0.10, 0.19), (0.30, 0.27, 0.42), (1.0, 0.52, 0.28),
                               (0.88, 0.80, 0.72), (0.66, 0.82, 0.97)])
    g = 0.3 * hor[0] + 0.55 * hor[1] + 0.15 * hor[2]
    oc = min(1.0, max(0.0, (float(p["sky_cloud"]) - 0.65) / 0.35))
    oc = oc * oc * (3 - 2 * oc) * 0.6
    hor = tuple(h + (g * 0.85 - h) * oc for h in hor)
    k = float(p["sky_tint_amt"])
    if k > 0:
        tc = C.hex2rgb(p["sky_tint"])
        lum = 0.299 * hor[0] + 0.587 * hor[1] + 0.114 * hor[2]
        hor = tuple(h + (lum * tc[i] * 1.8 - h) * k for i, h in enumerate(hor))
    return "#%02x%02x%02x" % tuple(int(max(0, min(1, v)) * 255) for v in hor)


class Batch:
    def __init__(self):
        self.parts = []

    def tris_vc(self, xy, col):
        """xy (N,3,2), col (N,3,4) — свой цвет у каждой вершины (плавные переходы, прозрачность)."""
        xy = np.asarray(xy, np.float32)
        if len(xy) == 0:
            return
        v = np.empty((len(xy), 3, 6), np.float32)
        v[:, :, :2] = xy
        v[:, :, 2:] = np.broadcast_to(np.asarray(col, np.float32), (len(xy), 3, 4))
        self.parts.append(v.reshape(-1, 6))

    def quads_vc(self, q, col):
        """q (N,4,2), col (N,4,4) — четырёхугольники с цветом на вершину."""
        q = np.asarray(q, np.float32)
        if len(q) == 0:
            return
        col = np.broadcast_to(np.asarray(col, np.float32), (len(q), 4, 4))
        self.tris_vc(np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1).reshape(-1, 3, 2),
                     np.stack([col[:, [0, 1, 2]], col[:, [0, 2, 3]]], 1).reshape(-1, 3, 4))

    def fan(self, cx, cy, pts, c_center, c_edge):
        """Выпуклый многоугольник pts (n,2) веером из центра: цвет центра → цвет края."""
        pts = np.asarray(pts, np.float32)
        n = len(pts)
        if n < 3:
            return
        ctr = np.broadcast_to(np.array([cx, cy], np.float32), (n, 2))
        xy = np.stack([ctr, pts, np.roll(pts, -1, 0)], 1)
        ce = np.broadcast_to(np.asarray(c_edge, np.float32), (n, 4))
        cc = np.broadcast_to(np.asarray(c_center, np.float32), (n, 4))
        self.tris_vc(xy, np.stack([cc, ce, ce], 1))

    def ring(self, outer, inner, c_out, c_in):
        """Кольцо между двумя контурами (n,2) с цветами снаружи/внутри."""
        o = np.asarray(outer, np.float32)
        i = np.asarray(inner, np.float32)
        q = np.stack([o, np.roll(o, -1, 0), np.roll(i, -1, 0), i], 1)
        co = np.asarray(c_out, np.float32)
        ci = np.asarray(c_in, np.float32)
        self.quads_vc(q, np.stack([co, co, ci, ci])[None].repeat(len(q), 0))

    def tris(self, xy, col):
        """xy (N,3,2), col (N,4)"""
        xy = np.asarray(xy, np.float32)
        if len(xy) == 0:
            return
        v = np.empty((len(xy), 3, 6), np.float32)
        v[:, :, :2] = xy
        v[:, :, 2:] = np.asarray(col, np.float32)[:, None, :]
        self.parts.append(v.reshape(-1, 6))

    def rects(self, x0, y0, x1, y1, col):
        """Прямоугольники как у PIL: границы включительно."""
        x0, y0, x1, y1 = (np.atleast_1d(np.asarray(a, np.float32)) for a in (x0, y0, x1, y1))
        if len(x0) == 0:
            return
        a, b = np.minimum(x0, x1) - 0.5, np.maximum(x0, x1) + 0.5
        c, d = np.minimum(y0, y1) - 0.5, np.maximum(y0, y1) + 0.5
        q = np.stack([np.stack([a, c], -1), np.stack([b, c], -1), np.stack([b, d], -1), np.stack([a, d], -1)], 1)
        self.quads(q, col)

    def quads(self, q, col):
        q = np.asarray(q, np.float32)
        if len(q) == 0:
            return
        col = np.broadcast_to(np.asarray(col, np.float32), (len(q), 4))
        t = np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1).reshape(-1, 3, 2)
        self.tris(t, np.repeat(col, 2, axis=0))

    def segs(self, x0, y0, x1, y1, w, col):
        x0, y0, x1, y1 = (np.atleast_1d(np.asarray(a, np.float32)) for a in (x0, y0, x1, y1))
        if len(x0) == 0:
            return
        self.quads(seg_quads(x0, y0, x1, y1, w), np.broadcast_to(np.asarray(col, np.float32), (len(x0), 4)))

    def array(self):
        if not self.parts:
            return None
        return np.ascontiguousarray(np.concatenate(self.parts, 0))


def seg_quads(x0, y0, x1, y1, w):
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    z = L < 1e-6
    dx = np.where(z, 1.0, dx)
    L = np.where(z, 1.0, L)
    ux, uy = dx / L, np.where(z, 0.0, dy) / L
    w = np.broadcast_to(np.maximum(np.asarray(w, np.float32), 1.0), x0.shape)
    hw = w / 2.0
    e = 0.5                                 # чуть продлеваем концы, чтобы не было дыр
    nx, ny = -uy * hw, ux * hw
    ax, ay = x0 - ux * e, y0 - uy * e
    bx, by = x1 + ux * e, y1 + uy * e
    return np.stack([np.stack([ax + nx, ay + ny], -1), np.stack([bx + nx, by + ny], -1),
                     np.stack([bx - nx, by - ny], -1), np.stack([ax - nx, ay - ny], -1)], 1)


def poly_pts(cx, cy, r, n, rot=0.0):
    a = rot + 2 * np.pi * np.arange(n) / n
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], -1)


def rgba_a(c, alpha, k=1.0):
    return np.array([min(1.0, max(0.0, c[0] * k)), min(1.0, max(0.0, c[1] * k)),
                     min(1.0, max(0.0, c[2] * k)), min(1.0, max(0.0, alpha))], np.float32)


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def hash01(*ints):
    """Детерминированное 'случайное' число 0..1 от набора целых."""
    return float(np.random.default_rng([abs(int(v)) for v in ints]).random())


# --- фигуры для «Летающих костей»: списки треугольников и роль каждого (0 контур, 1 заливка, 2 тёмное)
def _t_circle(cx, cy, r, n=14):
    a = 2 * np.pi * np.arange(n) / n
    p = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], -1)
    return np.stack([np.repeat([[cx, cy]], n, 0), p, np.roll(p, -1, 0)], 1)


def _t_rect(x0, y0, x1, y1):
    return np.array([[[x0, y0], [x1, y0], [x1, y1]], [[x0, y0], [x1, y1], [x0, y1]]], float)


def _t_tri(*pts):
    return np.array([pts], float)


def _template(parts):
    tris = np.concatenate([t for t, _ in parts], 0).astype(np.float32)
    roles = np.concatenate([np.full(len(t), r) for t, r in parts]).astype(np.int32)
    return tris, roles


def _bone_template():
    o = 0.045
    out = [(_t_rect(-0.36, -0.065 - o, 0.36, 0.065 + o), 0)]
    fil = [(_t_rect(-0.36, -0.065, 0.36, 0.065), 1)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append((_t_circle(sx * 0.40, sy * 0.075, 0.095 + o), 0))
            fil.append((_t_circle(sx * 0.40, sy * 0.075, 0.095), 1))
    return _template(out + fil)


def _skull_template():
    o = 0.045
    parts = [(_t_circle(0, -0.08, 0.42 + o, 20), 0), (_t_rect(-0.25 - o, 0.12, 0.25 + o, 0.46 + o), 0),
             (_t_circle(0, -0.08, 0.42, 20), 1), (_t_rect(-0.25, 0.12, 0.25, 0.46), 1),
             (_t_circle(-0.16, -0.02, 0.12), 2), (_t_circle(0.16, -0.02, 0.12), 2),
             (_t_tri((0, 0.1), (-0.055, 0.21), (0.055, 0.21)), 2),
             (_t_rect(-0.22, 0.3, 0.22, 0.325), 2)]
    for x in (-0.15, -0.05, 0.05, 0.15):
        parts.append((_t_rect(x - 0.0125, 0.3, x + 0.0125, 0.46), 2))
    return _template(parts)


def _dice_template(v):
    d = 0.24
    pos = {1: [(0, 0)], 2: [(-d, -d), (d, d)], 3: [(-d, -d), (0, 0), (d, d)],
           4: [(-d, -d), (d, -d), (-d, d), (d, d)], 5: [(-d, -d), (d, -d), (0, 0), (-d, d), (d, d)],
           6: [(-d, -d), (d, -d), (-d, 0), (d, 0), (-d, d), (d, d)]}[v]
    parts = [(_t_rect(-0.5, -0.5, 0.5, 0.5), 0), (_t_rect(-0.44, -0.44, 0.44, 0.44), 1)]
    parts += [(_t_circle(x, y, 0.085, 10), 2) for x, y in pos]
    return _template(parts)


def rot_batch(ax, ay, az):
    """Матрицы поворота для массива углов (N,) → (N,3,3), как C.rot, но сразу для многих."""
    n = len(ax)
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    o, z = np.ones(n), np.zeros(n)
    Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, cx, -sx], -1), np.stack([z, sx, cx], -1)], 1)
    Ry = np.stack([np.stack([cy, z, sy], -1), np.stack([z, o, z], -1), np.stack([-sy, z, cy], -1)], 1)
    Rz = np.stack([np.stack([cz, -sz, z], -1), np.stack([sz, cz, z], -1), np.stack([z, z, o], -1)], 1)
    return Rz @ Ry @ Rx


BONE_MESH = None


def bone_mesh():
    """Low-poly кость длиной 1 вдоль X: граненый стержень (6 граней, чуть сужен к середине)
    и по две головки-икосаэдра на каждом конце. Возвращает вершины, треугольники,
    'центры' для ориентации нормалей и небольшой разброс оттенка у каждой грани."""
    global BONE_MESH
    if BONE_MESH is not None:
        return BONE_MESH
    V, F, A = [], [], []
    sides = 6
    xs = [-0.33, -0.12, 0.12, 0.33]
    rs = [0.088, 0.07, 0.07, 0.088]
    for xi, ri in zip(xs, rs):
        for k in range(sides):
            a = 2 * np.pi * k / sides + np.pi / sides
            V.append((xi, ri * np.cos(a), ri * np.sin(a)))
    for s in range(len(xs) - 1):
        xm = (xs[s] + xs[s + 1]) / 2
        for k in range(sides):
            i0, i1 = s * sides + k, s * sides + (k + 1) % sides
            j0, j1 = i0 + sides, i1 + sides
            F += [(i0, i1, j1), (i0, j1, j0)]
            A += [(xm, 0, 0), (xm, 0, 0)]
    iv, if_ = C._ico()
    jit = np.random.default_rng(5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ctr = np.array([sx * 0.40, sy * 0.07, 0.0])
            vv = iv * np.array([0.1, 0.115, 0.115]) * jit.uniform(0.9, 1.1, (len(iv), 1)) + ctr
            base = len(V)
            V += [tuple(v) for v in vv]
            F += [(base + f[0], base + f[1], base + f[2]) for f in if_]
            A += [tuple(ctr)] * len(if_)
    V, F, A = np.array(V, np.float32), np.array(F, np.int32), np.array(A, np.float32)
    tint = np.random.default_rng(9).uniform(-1, 1, len(F)).astype(np.float32)
    BONE_MESH = (V, F, A, tint)
    return BONE_MESH


# ============================================================================
#  МИНИ-3D: low-poly модели из простых тел (шкатулка, череп, статуя, деревья)
# ============================================================================
class Mesh3D:
    """Набор треугольников в мире: вершины (N,3,3), цвета (N,3) и «центры» для ориентации нормалей наружу."""

    def __init__(self):
        self.tris, self.cols, self.anch, self.flat, self.bias = [], [], [], [], []

    def tri(self, a, b, c, col, anchor, unlit=False, bias=0.0):
        """bias — «наклейка» на поверхности: рисуется поверх грани, на которой лежит."""
        self.tris.append((a, b, c))
        self.cols.append(col)
        self.anch.append(anchor)
        self.flat.append(unlit)
        self.bias.append(bias)

    def quad(self, a, b, c, d, col, anchor, unlit=False, bias=0.0):
        self.tri(a, b, c, col, anchor, unlit, bias)
        self.tri(a, c, d, col, anchor, unlit, bias)

    def box(self, ctr, size, col, R=None, at=(0.0, 0.0, 0.0), top_col=None):
        """Коробка с центром ctr и размерами size; R/at — поворот и сдвиг всей детали."""
        cx, cy, cz = ctr
        sx, sy, sz = size[0] / 2, size[1] / 2, size[2] / 2
        P = np.array([[cx + x, cy + y, cz + z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        A = np.array(ctr, float)
        if R is not None:
            P, A = P @ R.T, A @ R.T
        P, A = P + np.array(at), A + np.array(at)
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for fi, f in enumerate(faces):
            colf = top_col if (top_col is not None and fi == 3) else col
            self.quad(P[f[0]], P[f[1]], P[f[2]], P[f[3]], colf, A)

    def frustum(self, p0, p1, r0, r1, sides, col, caps=True, R=None, at=(0.0, 0.0, 0.0), zig=0.0):
        """Усечённый конус от p0 до p1 (радиусы r0, r1). zig — «зубчатый» край (для пачки балерины)."""
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d) + 1e-9
        d /= L
        h = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d, h)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        ang = 2 * np.pi * np.arange(sides) / sides
        rr1 = r1 * (1 + zig * np.where(np.arange(sides) % 2 == 0, 1.0, -0.6))
        ring0 = p0 + r0 * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
        ring1 = p1 + rr1[:, None] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
        A = (p0 + p1) / 2
        if R is not None:
            ring0, ring1, A, p0, p1 = ring0 @ R.T, ring1 @ R.T, A @ R.T, p0 @ R.T, p1 @ R.T
        o = np.array(at)
        ring0, ring1, A, p0, p1 = ring0 + o, ring1 + o, A + o, p0 + o, p1 + o
        for i in range(sides):
            j = (i + 1) % sides
            self.quad(ring0[i], ring0[j], ring1[j], ring1[i], col, A)
            if caps:
                self.tri(p0, ring0[j], ring0[i], col, A)
                self.tri(p1, ring1[i], ring1[j], col, A)

    def blob(self, ctr, radii, col, sub=0, R=None, at=(0.0, 0.0, 0.0), deform=None, seed=0, jitter=0.0):
        """Многогранный «шарик» (икосаэдр, при sub=1 — 80 граней), сплюснутый по radii."""
        V, F = C._ico()
        for _ in range(int(sub)):
            V, F = C._subdivide(V, F)
        V = np.array(V, float)
        if jitter:
            V = V * np.random.default_rng(seed).uniform(1 - jitter, 1 + jitter, (len(V), 1))
        if deform is not None:
            V = deform(V)
        V = V * np.array(radii) + np.array(ctr)
        A = np.array(ctr, float)
        if R is not None:
            V, A = V @ R.T, A @ R.T
        V, A = V + np.array(at), A + np.array(at)
        for f in F:
            self.tri(V[f[0]], V[f[1]], V[f[2]], col, A)

    def arrays(self):
        if not self.tris:
            return None
        bias = np.array(self.bias + [0.0] * (len(self.tris) - len(self.bias)), float)
        flat = np.array(self.flat + [False] * (len(self.tris) - len(self.flat)), bool)
        return (np.array(self.tris, float), np.array(self.cols, float), np.array(self.anch, float), flat, bias)


class Camera3D:
    def __init__(self, pos, target, F, iw, ih, cx=None, cy=None):
        self.pos = np.array(pos, float)
        f = np.array(target, float) - self.pos
        self.fwd = f / np.linalg.norm(f)
        r = np.cross(np.array([0.0, 1.0, 0.0]), self.fwd)
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.fwd, self.right)
        self.F, self.iw, self.ih = F, iw, ih
        self.cx = iw / 2 if cx is None else cx
        self.cy = ih / 2 if cy is None else cy

    def project(self, P):
        d = np.asarray(P, float) - self.pos
        x, y, z = d @ self.right, d @ self.up, d @ self.fwd
        zc = np.maximum(z, 0.02)
        return np.stack([self.cx + x / zc * self.F, self.cy - y / zc * self.F], -1), z


def draw_mesh(b, mesh, cam, light=(-0.45, 0.65, -0.6), ambient=0.24, wire="Нет", wire_col=(1, 1, 1), lw=1.0,
              alpha=1.0):
    """Плоская заливка граней с освещением, отбрасывание невидимых, сортировка «от дальних к ближним»."""
    arr = mesh.arrays()
    if arr is None:
        return
    T, cols, A, flat, bias = arr
    cen = T.mean(1)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[np.sum(n * (cen - A), 1) < 0] *= -1
    front = np.sum(n * (cen - cam.pos), 1) < 0
    L = np.array(light, float)
    L /= np.linalg.norm(L)
    diff = np.clip(n @ L, 0, 1)
    shade = np.where(flat, 1.0, ambient + (1 - ambient) * 1.05 * diff)
    colz = np.clip(cols * shade[:, None], 0, 1)
    sp, z = cam.project(T.reshape(-1, 3))
    sp, z = sp.reshape(-1, 3, 2), z.reshape(-1, 3)
    ok = (z > 0.03).all(1) & (front | (wire == "Только каркас"))
    order = np.argsort(-(z.mean(1) - bias))
    order = order[ok[order]]
    if not len(order):
        return
    xy = sp[order].astype(np.float32)
    M = len(order)
    fc = np.concatenate([colz[order], np.full((M, 1), alpha)], 1).astype(np.float32)
    if wire == "Нет":
        b.tris(xy, fc)
        return
    e0, e1 = xy, xy[:, [1, 2, 0]]
    q = seg_quads(e0[..., 0].ravel(), e0[..., 1].ravel(), e1[..., 0].ravel(), e1[..., 1].ravel(),
                  lw).reshape(M, 3, 4, 2)
    et = np.stack([q[:, :, [0, 1, 2]], q[:, :, [0, 2, 3]]], 2).reshape(M, 6, 3, 2)
    ev = np.empty((M, 6, 3, 6), np.float32)
    ev[..., :2] = et
    wc = np.array(wire_col, np.float32)
    ec = np.repeat(wc[None], M, 0)
    if wire == "Только каркас":
        ec = ec * np.where(front[order], 1.0, 0.4)[:, None]
    ev[..., 2:5] = ec[:, None, None, :]
    ev[..., 5] = alpha
    if wire == "Только каркас":
        b.parts.append(ev.reshape(-1, 6))
        return
    fv = np.empty((M, 1, 3, 6), np.float32)
    fv[:, 0, :, :2] = xy
    fv[:, 0, :, 2:] = fc[:, None, :]
    b.parts.append(np.concatenate([fv, ev], 1).reshape(-1, 6))


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


SHAPE_TEMPLATES = None


def shape_templates():
    global SHAPE_TEMPLATES
    if SHAPE_TEMPLATES is None:
        SHAPE_TEMPLATES = [_bone_template(), _skull_template()] + [_dice_template(v) for v in range(1, 7)]
    return SHAPE_TEMPLATES


SIDES = {"Квадрат": (4, np.pi / 4), "Круг": (48, 0.0), "Шестиугольник": (6, 0.0),
         "Треугольник": (3, -np.pi / 2), "Ромб": (4, 0.0)}


def rgba(c, k=1.0):
    return np.array([min(1.0, max(0.0, c[0] * k)), min(1.0, max(0.0, c[1] * k)),
                     min(1.0, max(0.0, c[2] * k)), 1.0], np.float32)


# ============================================================================
#  РЕНДЕРЕР
# ============================================================================
class GPURenderer:
    def __init__(self, ctx, preview=False):
        self.ctx = ctx
        self.preview = preview          # превью в окне: прозрачность показывается шахматкой
        self.cache = {}
        P = ctx.program
        self.p_bg = P(vertex_shader=VS_FULL, fragment_shader=FS_BG)
        self.p_sky = P(vertex_shader=VS_FULL, fragment_shader=FS_SKY)
        self.p_geo = P(vertex_shader=VS_GEO, fragment_shader=FS_GEO)
        self.p_tex = P(vertex_shader=VS_TEX, fragment_shader=FS_TEX)
        self.p_color = P(vertex_shader=VS_FULL, fragment_shader=FS_COLOR)
        self.p_pix = P(vertex_shader=VS_FULL, fragment_shader=FS_PIX)
        self.p_scr_a = P(vertex_shader=VS_FULL, fragment_shader=FS_SCREEN_A)
        self.p_scr_b = P(vertex_shader=VS_FULL, fragment_shader=FS_SCREEN_B)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.vbo_full = ctx.buffer(quad.tobytes())
        self.vao = {}
        for name in ("p_bg", "p_sky", "p_color", "p_pix", "p_scr_a", "p_scr_b"):
            self.vao[name] = ctx.vertex_array(getattr(self, name), [(self.vbo_full, "2f", "in_pos")])
        self.geo_vbo = ctx.buffer(reserve=6 * 4 * 3 * 4096, dynamic=True)
        self.geo_cap = self.geo_vbo.size
        self.geo_vao = ctx.vertex_array(self.p_geo, [(self.geo_vbo, "2f 4f", "in_pos", "in_col")])
        self.p_tgeo = P(vertex_shader=VS_TGEO, fragment_shader=FS_TGEO)
        self.tgeo_vbo = ctx.buffer(reserve=5 * 4 * 3 * 512, dynamic=True)
        self.tgeo_vao = ctx.vertex_array(self.p_tgeo, [(self.tgeo_vbo, "2f 2f 1f", "in_pos", "in_uv", "in_shade")])
        self.vsrc = None
        self.vsrc_key = None
        self.vid_tex = None
        self.vid_serial = -1
        self.vid_avg = (0.4, 0.4, 0.45)
        self.vid_err = None
        self.tex_vbo = ctx.buffer(reserve=4 * 4 * 6, dynamic=True)
        self.tex_vao = ctx.vertex_array(self.p_tex, [(self.tex_vbo, "2f 2f", "in_pos", "in_uv")])
        self.isize = None
        self.osize = None
        self.cur = 0
        self.prev_valid = False
        self.layers = {}
        self.out_tex = None

    def release(self):
        if self.vsrc is not None:
            self.vsrc.close()
            self.vsrc = None
        for obj in list(self.layers.values()):
            try:
                obj[0].release()
            except Exception:
                pass
        for k, v in list(self.cache.items()):
            if isinstance(v, moderngl.Texture):
                v.release()
            elif (k == "ticker" or (isinstance(k, tuple) and k[0] == "tlayer")) and v is not None:
                v[1].release()
        self._free_targets()

    def reset(self):
        self.prev_valid = False

    # ------------------------------------------------------------ цели
    def _free_targets(self):
        for k in ("scene", "col0", "col1", "pix", "out", "stage"):
            for suffix in ("_tex", "_fbo"):
                obj = getattr(self, k + suffix, None)
                if obj is not None:
                    obj.release()
                    setattr(self, k + suffix, None)

    def _targets(self, iw, ih, W, H):
        ctx = self.ctx
        if self.isize != (iw, ih):
            for k in ("scene", "col0", "col1", "pix"):
                for suffix in ("_tex", "_fbo"):
                    obj = getattr(self, k + suffix, None)
                    if obj is not None:
                        obj.release()
            self.scene_tex = ctx.texture((iw, ih), 4)
            self.col0_tex = ctx.texture((iw, ih), 4, dtype="f2")
            self.col1_tex = ctx.texture((iw, ih), 4, dtype="f2")
            self.pix_tex = ctx.texture((iw, ih), 4)
            for k in ("scene", "col0", "col1", "pix"):
                tex = getattr(self, k + "_tex")
                tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                tex.repeat_x = tex.repeat_y = False
                setattr(self, k + "_fbo", ctx.framebuffer([tex]))
            self.isize = (iw, ih)
            self.prev_valid = False
        if self.osize != (W, H):
            for k in ("out", "stage"):
                for suffix in ("_fbo", "_tex"):
                    obj = getattr(self, k + suffix, None)
                    if obj is not None:
                        obj.release()
            self.stage_tex = ctx.texture((W, H), 4, dtype="f2")
            self.stage_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.stage_fbo = ctx.framebuffer([self.stage_tex])
            self.out_tex = ctx.texture((W, H), 4)
            self.out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.out_fbo = ctx.framebuffer([self.out_tex])
            self.osize = (W, H)

    # ------------------------------------------------------------ утилиты
    @staticmethod
    def _set(prog, **kw):
        for k, v in kw.items():
            try:
                prog[k].value = v
            except KeyError:
                pass

    @staticmethod
    def _write(prog, name, arr):
        try:
            prog[name].write(np.ascontiguousarray(arr, np.float32).tobytes())
        except KeyError:
            pass

    def _font(self, path, size):
        size = max(6, int(size))
        key = ("font", path, size)
        if key in self.cache:
            return self.cache[key]
        font = None
        for cand in ([path] if path else []) + C.FONT_CANDIDATES:
            if cand and os.path.exists(cand):
                try:
                    font = ImageFont.truetype(cand, size)
                    break
                except Exception:
                    pass
        if font is None:
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:
                font = ImageFont.load_default()
        self.cache[key] = font
        return font

    def _mesh(self, shape):
        key = ("mesh", shape)
        if key not in self.cache:
            self.cache[key] = C.make_mesh(shape)
        return self.cache[key]

    def _layer(self, name, key, iw, ih, painter):
        """Прозрачный слой (текст, VHS-интерфейс). Перерисовывается только при смене key."""
        ent = self.layers.get(name)
        if ent is None or ent[0].size != (iw, ih):
            if ent is not None:
                ent[0].release()
            tex = self.ctx.texture((iw, ih), 4)
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            ent = [tex, None]
            self.layers[name] = ent
        if ent[1] != key:
            img = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.fontmode = "1"
            painter(d)
            ent[0].write(img.tobytes())
            ent[1] = key
        return ent[0]

    def _logo_tex(self, path):
        key = ("logo", path)
        if key not in self.cache:
            try:
                im = Image.open(path).convert("RGBA")
                im.thumbnail((2048, 2048))
                tex = self.ctx.texture(im.size, 4, im.tobytes())
                tex.build_mipmaps()
                tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                self.cache[key] = tex
            except Exception:
                self.cache[key] = None
        return self.cache[key]

    def _draw_tex(self, tex, x0, y0, x1, y1, res):
        v = np.array([x0, y0, 0, 0, x1, y0, 1, 0, x0, y1, 0, 1,
                      x1, y0, 1, 0, x1, y1, 1, 1, x0, y1, 0, 1], np.float32)
        self.tex_vbo.write(v.tobytes())
        tex.use(0)
        self._set(self.p_tex, res=res, tex=0, amul=1.0, cmul=1.0)
        self.tex_vao.render(moderngl.TRIANGLES, vertices=6)

    # ================================================================ КАДР
    def render(self, t, p, feat, out_w, out_h, ref_w=None, frame_idx=0):
        """Рисует кадр в момент t. Возвращает текстуру out_w×out_h (лежит на GPU)."""
        ctx = self.ctx
        p = C.eval_keys(p, t)                 # ключевые кадры: настройки в этот момент
        if p.get("cctv_on"):                  # камера наблюдения: дёрганая частота кадров и ч/б
            cf = int(p.get("cctv_fps", 0))
            if cf > 0:
                t = math.floor(t * cf) / cf
                frame_idx = int(t * 30)
            if p.get("cctv_mono"):
                p = dict(p, saturation=0.0)
        ref_w = ref_w or out_w
        px = max(1.0, float(p["pixel_size"]))
        iw = max(48, int(round(min(ref_w / px, out_w))))
        ih = max(27, int(round(iw * out_h / out_w)))
        self._targets(iw, ih, out_w, out_h)
        a = feat.get(t, float(p["audio_gain"]))
        seed = int(p["seed"])
        fi = int(frame_idx)
        rng = np.random.default_rng([seed, fi & 0x7FFFFFFF])
        useed = (seed * 1000003 + fi * 7919 + 12345) & 0xFFFFFFFF
        c = dict(t=t, a=a, p=p, iw=iw, ih=ih, rng=rng, seed=seed, feat=feat, fi=fi)
        res = (float(iw), float(ih))
        transp_out = bool(p.get("transp_on", False))
        vmode = str(p.get("vid_bg", "Нет"))
        vt = self._video(p, feat, t, out_w)           # кадр видео концерта (если нужен)
        c["vt"] = vt
        clean_under = vmode.startswith("Подложка чистая") and vt is not None and not transp_out
        transp = transp_out or clean_under            # визуализация считается с прозрачностью
        keyed = transp_out and not str(p.get("transp_format", "")).startswith("MOV")
        if clean_under:
            omode = 4
        elif not transp:
            omode = 0
        elif self.preview:
            omode = 3
        else:
            omode = 1 if keyed else 2
        self.last_omode = omode
        under_on = vt is not None and not transp_out and vmode.startswith("Подложка")

        # 1. фон (в прозрачном режиме — пусто)
        self.scene_fbo.use()
        ctx.disable(moderngl.BLEND)
        btype = p["bg_type"]
        sky_full = (not transp) and (btype == "Небо" or (p.get("sky_land") and btype in ("Low-poly горы",
                                                                                          "Low-poly море")))
        if sky_full and btype != "Небо":             # туман у гор / моря — цвета горизонта неба
            p = dict(p, bg_color2=sky_horizon_hex(p))
            c["p"] = p
        if transp:
            ctx.clear(0.0, 0.0, 0.0, 0.0)
        elif sky_full:
            self._sky(c, useed, overlay=False)            # небо: облака, луна/солнце, звёзды, явления
            self.vao["p_sky"].render(moderngl.TRIANGLE_STRIP)
        else:
            self._background(c, useed)
            self.vao["p_bg"].render(moderngl.TRIANGLE_STRIP)

        # 2. геометрия (с полупрозрачностью — нужна для сияния, затуханий и т.п.)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA,
                          moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        bt = "" if transp else p["bg_type"]           # звёзды и горы — часть фона
        if not transp and vt is not None and vmode.startswith("Подложка под"):
            self._video_backdrop(c, vt, res)          # концерт вместо фона — пройдёт через все эффекты
            bt = ""
        elif not transp and vmode.startswith("Телевизор"):
            self._tv_room(c, vt, res)                 # low-poly комната с телевизором
            bt = ""
        if (p.get("aur_on") or p.get("ss_on") or p.get("lt_on")) and not (sky_full and bt):
            self._sky(c, useed, overlay=True)             # сияние / звёзды / молнии поверх другого фона
            self.vao["p_sky"].render(moderngl.TRIANGLE_STRIP)
        b = Batch()                                   # дальний план
        if bt == "Звёзды":
            self._stars(b, c)
        if p["tun_on"]:
            self._tunnel(b, c)
        self._flush(b, res)
        if p["sun2_on"]:                              # солнце — за горами, но перед звёздами
            b = Batch()
            self._sun2(b, c)
            sc = None
            if p["sun2_clip"]:
                hy = int(round(ih * float(p["horizon"])))
                sc = (0, max(0, ih - hy), iw, max(1, hy))
            self._flush(b, res, sc)
        b = Batch()                                   # основной план
        if bt == "Low-poly горы":
            self._terrain(b, c)
        elif bt == "Low-poly море":
            self._sea(b, c)
        if p.get("bird_on"):
            self._birds(b, c)
        if p.get("sil_on"):
            self._silhouette(b, c)
        if p["ring_on"]:
            self._shockwaves(b, c)
        if p["wave_on"]:
            self._wave(b, c)
        if p["bars_on"]:
            self._bars(b, c)
        if p["eye_on"]:
            self._eyes(b, c)
        if p["part_on"]:
            self._particles(b, c)
        if p["poly_on"]:
            if p.get("poly_video") and vt is not None and p["poly_wire"] != "Только каркас":
                self._flush(b, res)                   # грани с видео — отдельным проходом
                b = Batch()
                self._poly(b, c, video=vt, res=res)
            else:
                self._poly(b, c)
        if p["bone_on"]:
            self._bones(b, c)
        if p.get("sk_on"):
            self._skull(b, c)
        if p.get("bu_on"):
            self._bust(b, c)
        if p.get("mb_on"):
            self._music_box(b, c)
        if p["wx_on"]:
            self._weather(b, c)
        self._flush(b, res)

        # 3. логотип и текст
        if p["logo_on"] and p["logo_path"]:
            self._logo(c, res)
        for li in range(1, C.TEXT_LAYERS + 1):
            if p.get(C.TK(li, "on")) and str(p.get(C.TK(li, "value"), "")).strip():
                self._text_layer(c, res, li)
        if p["tick_on"] and str(p["tick_text"]).strip():
            self._ticker(c, res)
        if p.get("slate_on"):
            self._slate(c, res)
        if p.get("cctv_on"):
            self._cctv(c, res)
        if p["osd_on"]:
            self._osd(c, res)
        ctx.disable(moderngl.BLEND)

        # 4. цвет + шлейф
        dst_fbo = self.col0_fbo if self.cur == 0 else self.col1_fbo
        prev_tex = self.col1_tex if self.cur == 0 else self.col0_tex
        dst_tex = self.col0_tex if self.cur == 0 else self.col1_tex
        dst_fbo.use()
        self.scene_tex.use(0)
        prev_tex.use(1)
        self._color_uniforms(c)
        tr = float(p["trails"])
        self._set(self.p_color, scene=0, prev=1, trails=tr, has_prev=int(tr > 0 and self.prev_valid),
                  opaque=int(not transp))
        self.vao["p_color"].render(moderngl.TRIANGLE_STRIP)
        self.prev_valid = True
        self.cur = 1 - self.cur

        # 5. глитч + палитра
        self.pix_fbo.use()
        dst_tex.use(0)
        self._pix_uniforms(c)
        self._set(self.p_pix, amode=0 if not transp else (1 if keyed else 2))
        self.vao["p_pix"].render(moderngl.TRIANGLE_STRIP)

        # 6. экран (два прохода: сдвиги строк/каналов, затем всё остальное)
        fade, distort = C.frag_fade(p, t, fi)
        if distort > 0:                       # «ловящийся сигнал»: помехи сильнее, пока фрагмент мерцает
            pe = dict(p)
            pe["jitter"] = max(float(p["jitter"]), 0.7 * distort)
            pe["tracking"] = max(float(p["tracking"]), 0.8 * distort)
            pe["chroma"] = max(float(p["chroma"]), 0.6 * distort)
            pe["grain"] = max(float(p["grain"]), 0.4 * distort)
            c["p"] = pe
        self._screen_uniforms(c, out_w, out_h, useed)
        c["p"] = p
        self._set(self.p_scr_b, omode=omode, hard=int(keyed), keyc=key_rgb(p), fade=float(fade))
        self.stage_fbo.use()
        self.pix_tex.use(0)
        self.vao["p_scr_a"].render(moderngl.TRIANGLE_STRIP)
        self.out_fbo.use()
        self.stage_tex.use(0)
        if under_on or clean_under:
            vt.use(1)
            sx, sy = self._video_scale(p, vt, out_w, out_h)
            self._set(self.p_scr_b, under=1, under_on=1, under_s=(sx, sy), under_k=float(p.get("vid_bright", 1.0)))
        else:
            self._set(self.p_scr_b, under_on=0)
        self.vao["p_scr_b"].render(moderngl.TRIANGLE_STRIP)
        return self.out_tex

    def read_rgba(self, flip=True):
        """Готовый кадр с прозрачностью (для режима ProRes / PNG), (H, W, 4) uint8."""
        W, H = self.osize
        data = self.out_fbo.read(components=4, alignment=1)
        img = np.frombuffer(data, np.uint8).reshape(H, W, 4)
        return img[::-1] if flip else img

    def read_rgb(self, flip=True):
        """Готовый кадр с GPU в numpy (H, W, 3) uint8."""
        W, H = self.osize
        data = self.out_fbo.read(components=3, alignment=1)
        img = np.frombuffer(data, np.uint8).reshape(H, W, 3)
        return img[::-1] if flip else img

    # ================================================================ ФОН
    def _background(self, c, useed):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        react, speed = float(p["bg_react"]), float(p["bg_speed"])
        travel = speed * t + react * a["cum_bass"]
        mode = BG_MODES.get(p["bg_type"], 0)
        c1, c2 = C.hex2rgb(p["bg_color1"]), C.hex2rgb(p["bg_color2"])
        ground = tuple(v * 0.35 for v in c1)
        sun_r = ih * 0.24 * (1 + 0.12 * react * a["bass"])
        if mode == 6:
            t1 = C.hex2rgb(p["sea_color1"] if p["bg_type"] == "Low-poly море" else p["terrain_color1"])
            ground = C.lerp_c(t1, c2, 0.5)
            sun_r = ih * 0.22 * (1 + 0.1 * react * a["bass"])
        self._set(self.p_bg, res=(float(iw), float(ih)), mode=mode, c1=c1, c2=c2,
                  grid_c=C.hex2rgb(p["grid_color"]), sun1=C.hex2rgb(p["sun_color1"]),
                  sun2=C.hex2rgb(p["sun_color2"]), ground=tuple(ground),
                  horizon=float(p["horizon"]), react=react, bass=a["bass"], kick=a["kick"], vol=a["vol"],
                  travel=travel, t=t, sun_on=int(bool(p["sun_on"])), thick=int(a["kick"] > 0.6),
                  sun_r=sun_r, glow=0.55 + 0.45 * min(1.0, react * a["bass"] + 0.3),
                  fr=(travel * 2.0) % 1.0, pl_scale=float(p["plasma_scale"]),
                  pl_hue=float(p["plasma_hue"]), seed=useed)

    # ================================================================ НЕБО
    def _sky(self, c, useed, overlay=False):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        react = float(p["sky_react"])
        wind = float(p["sky_wind"])
        drift = wind * t * 0.05 + (1.0 if wind >= 0 else -1.0) * react * a["cum_bass"] * 0.03 * min(1.0, abs(wind) + 0.3)
        px = ih / 270.0
        aur_t = float(p["aur_speed"]) * t + float(p["aur_react"]) * a["cum_vol"] * 0.8
        aur_k = float(p["aur_int"]) * (1.0 + float(p["aur_react"]) * (0.6 * a["vol"] + 0.4 * a["bass"] - 0.4))
        ss, ssw = self._meteors(c) if p.get("ss_on") else ([], [])
        flash, center, pts, nb, nm = self._lightning(c) if p.get("lt_on") else (0.0, (0, 0), [], 0, 0)
        tod = float(p["sky_tod"])
        self._set(self.p_sky, res=(float(iw), float(ih)), overlay=int(overlay),
                  lowpoly=int(p["sky_style"] == "Low-poly"), t=t, tod=tod, cloud=float(p["sky_cloud"]),
                  scale=float(p["sky_scale"]), facet=float(p["sky_facet"]), glow=float(p["sky_glow"]),
                  stars=float(p["sky_stars"]), drift=drift, react=react, bass=a["bass"], high=a["high"],
                  vol=a["vol"], lum=(float(p["sky_lum_x"]) * iw, float(p["sky_lum_y"]) * ih),
                  lum_r=float(p["sky_lum_size"]) * ih * 0.055, moon_c=C.hex2rgb(p["sky_moon_color"]),
                  sun_c=C.hex2rgb(p["sky_sun_color"]), tint=C.hex2rgb(p["sky_tint"]),
                  tint_k=float(p["sky_tint_amt"]), aur_on=int(bool(p["aur_on"])), aur_int=max(0.0, aur_k),
                  aur_y=float(p["aur_y"]), aur_t=aur_t, aur_c1=C.hex2rgb(p["aur_color1"]),
                  aur_c2=C.hex2rgb(p["aur_color2"]), ss_n=len(ss), ss_c=C.hex2rgb(p["ss_color"]),
                  lt_f=flash, lt_p=tuple(map(float, center)), lt_c=C.hex2rgb(p["lt_color"]),
                  bolt_n=nb, bolt_m=nm, bolt_a=min(1.0, flash * 1.4) if p.get("lt_bolt") else 0.0,
                  bolt_w=max(0.7, 1.1 * px), seed=(int(p["seed"]) * 2654435761 + 977) & 0xFFFFFFFF)
        sv = np.zeros((8, 4), np.float32)
        sw = np.zeros((8, 2), np.float32)
        if ss:
            sv[:len(ss)] = ss
            sw[:len(ss)] = ssw
        self._write(self.p_sky, "ss", sv)
        self._write(self.p_sky, "ssw", sw)
        bp = np.zeros((24, 2), np.float32)
        if len(pts):
            bp[:len(pts)] = pts
        self._write(self.p_sky, "bolt", bp)

    @staticmethod
    def _events(p, feat, t, window, rate, kick, every, salt):
        """Моменты событий (падающих звёзд, молний) за последние window секунд: случайные + на удары.
        Возвращает [(время, ключ)] — всё детерминировано от seed, поэтому превью и рендер совпадают."""
        seed = int(p["seed"])
        ev = []
        if rate > 0:
            period = 10.0 / rate
            for k in range(int(math.floor((t - window) / period)) - 1, int(math.floor(t / period)) + 1):
                r = np.random.default_rng([seed, salt, k & 0x7FFFFFFF])
                te = (k + r.random()) * period
                if t - window <= te <= t:
                    ev.append((te, (0, k)))
        if kick:
            ot = getattr(feat, "onset_times", None)
            if ot is not None and len(ot):
                lo = int(np.searchsorted(ot, t - window))
                hi = int(np.searchsorted(ot, t, side="right"))
                for j in range(lo, hi):
                    if j % max(1, every) == 0:
                        ev.append((float(ot[j]), (1, j)))
        ev.sort()
        return ev

    def _meteors(self, c):
        p, iw, ih, t = c["p"], c["iw"], c["ih"], c["t"]
        spd = max(0.2, float(p["ss_speed"]))
        ev = self._events(p, c["feat"], t, 1.6 / spd, float(p["ss_rate"]), bool(p["ss_kick"]), 1, 501)
        heads, widths = [], []
        px = ih / 270.0
        for te, key in ev[-8:]:
            r = np.random.default_rng([int(p["seed"]), 502, key[0], key[1] & 0x7FFFFFFF])
            dur = (0.55 + 0.5 * r.random()) / spd
            u = (t - te) / dur
            if not 0.0 <= u < 1.0:
                continue
            x0, y0 = r.uniform(0.05, 0.95) * iw, r.uniform(0.03, 0.42) * ih
            side = 1.0 if (r.random() < 0.5) else -1.0
            if x0 > iw * 0.75:
                side = -1.0
            elif x0 < iw * 0.25:
                side = 1.0
            ang = math.radians(r.uniform(15, 42))
            dx, dy = side * math.cos(ang), math.sin(ang)
            L = ih * r.uniform(0.35, 0.65)
            ue = 1 - (1 - u) ** 1.4
            hx, hy = x0 + dx * L * ue, y0 + dy * L * ue
            tail = min(L * ue, ih * 0.16 * float(p["ss_len"]) * (0.7 + 0.6 * r.random()))
            tx, ty = hx - dx * tail, hy - dy * tail
            alpha = min(1.0, u / 0.12) * (1.0 - max(0.0, (u - 0.65) / 0.35)) * (0.7 + 0.3 * r.random())
            heads.append((hx, hy, tx, ty))
            widths.append((alpha, max(0.6, 0.9 * px)))
        return heads, widths

    def _lightning(self, c):
        p, iw, ih, t = c["p"], c["iw"], c["ih"], c["t"]
        mode = str(p["lt_mode"])
        ev = self._events(p, c["feat"], t, 0.7, float(p["lt_rate"]) if mode != "На удары" else 0.0,
                          mode != "Случайно", int(p["lt_every"]), 601)
        if not ev:
            return 0.0, (0, 0), [], 0, 0
        te, key = ev[-1]
        dt = t - te
        f = math.exp(-dt / 0.055)
        if dt > 0.12:
            f += 0.75 * math.exp(-(dt - 0.12) / 0.07)
        if dt > 0.26:
            f += 0.4 * math.exp(-(dt - 0.26) / 0.09)
        f = min(1.0, f) * float(p["lt_int"])
        if f < 0.01:
            return 0.0, (0, 0), [], 0, 0
        r = np.random.default_rng([int(p["seed"]), 602, key[0], key[1] & 0x7FFFFFFF])
        cx, cy = r.uniform(0.12, 0.88) * iw, r.uniform(0.1, 0.3) * ih
        n = 13
        y_end = ih * r.uniform(0.85, 1.08)
        ys = np.linspace(cy, y_end, n)
        xs = cx + np.cumsum(np.r_[0, r.normal(0, 1, n - 1)]) * ih * 0.035
        main = np.stack([xs, ys], 1)
        bi = int(r.integers(3, 7))
        m = 7
        side = 1.0 if r.random() < 0.5 else -1.0
        bx = xs[bi] + side * np.cumsum(np.r_[0, np.abs(r.normal(1, 0.6, m - 1))]) * ih * 0.03
        by = ys[bi] + np.cumsum(np.r_[0, np.abs(r.normal(1, 0.5, m - 1))]) * ih * 0.035
        pts = np.concatenate([main, np.stack([bx, by], 1)], 0)
        return f, (cx, cy), pts, n, m

    def _birds(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        n = int(p["bird_count"])
        key = ("birds", c["seed"], n)
        if key not in self.cache:
            r = np.random.default_rng(c["seed"] + 4242)
            self.cache[key] = (r.normal(0, 1, n), r.normal(0, 1, n), r.uniform(0, 6.28, n),
                               r.uniform(0.6, 1.15, n), r.uniform(0.6, 1.4, n), r.random())
        gx, gy, ph, sz, fq, off = self.cache[key]
        dirn = -1.0 if p["bird_dir"] == "Влево" else 1.0
        S = float(p["bird_size"]) * ih * 0.028
        spread = math.sqrt(max(n, 1) / 14.0)
        span = iw * 1.6
        cx = (t * float(p["bird_speed"]) * iw * 0.045 + off * span) % span - iw * 0.3
        if dirn < 0:
            cx = iw - cx
        cy = float(p["bird_y"]) * ih + 0.025 * ih * math.sin(t * 0.3 + off * 6)
        idx = np.arange(n)
        if p["bird_form"] == "Клин":
            k = (idx + 1) // 2
            side = np.where(idx % 2 == 1, 1.0, -1.0)
            ox = -dirn * k * S * 2.4 + 0.15 * S * np.sin(t * 0.9 * fq + ph)
            oy = side * k * S * 1.3 + 0.2 * S * np.sin(t * 0.7 * fq + ph * 2)
        else:
            ox = gx * iw * 0.07 * spread + 0.03 * iw * np.sin(t * 0.35 * fq + ph)
            oy = gy * ih * 0.05 * spread + 0.02 * ih * np.cos(t * 0.3 * fq + ph * 1.7)
        X, Y = cx + ox, cy + oy
        sc = S * sz
        rk = float(p["bird_react"])
        w = t * 2 * math.pi * (1.4 + 0.5 * fq) * (1.0 + 0.5 * rk * a["vol"]) + ph
        glide = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(t * 0.45 * fq + ph * 3))
        up = np.sin(w) * glide * (1.0 + 0.4 * rk * a["kick"])
        tipy = -0.55 * sc * up
        elby = -0.22 * sc * np.sin(w + 0.7) * glide - 0.06 * sc
        vis = (X > -3 * sc) & (X < iw + 3 * sc) & (Y > -3 * sc) & (Y < ih + 3 * sc)
        if not vis.any():
            return
        X, Y, sc, tipy, elby = X[vis], Y[vis], sc[vis], tipy[vis], elby[vis]
        col = (*C.hex2rgb(p["bird_color"]), 1.0)
        wd = np.maximum(1.0, sc * 0.16)
        for s_ in (-1.0, 1.0):
            ex, ey = X + s_ * 0.45 * sc, Y + elby
            tx, ty = X + s_ * 1.0 * sc, Y + tipy
            b.segs(X, Y, ex, ey, wd, col)
            b.segs(ex, ey, tx, ty, np.maximum(1.0, wd * 0.7), col)
        b.segs(X - dirn * 0.25 * sc, Y, X + dirn * 0.3 * sc, Y + 0.02 * sc, np.maximum(1.0, wd * 1.2), col)

    def _stars(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        react = float(p["bg_react"])
        travel = float(p["bg_speed"]) * t + react * a["cum_bass"]
        n = int(p["star_count"])
        key = ("stars", c["seed"], n)
        if key not in self.cache:
            r = np.random.default_rng(c["seed"] + 11)
            self.cache[key] = (r.uniform(-1, 1, n), r.uniform(-1, 1, n), r.random(n))
        x0, y0, z0 = self.cache[key]
        z = (z0 - travel * 0.12) % 1.0 * 0.97 + 0.03
        z2 = np.minimum(z + 0.012 * (1 + 4 * react * a["bass"]), 1.0)
        cx, cy, f = iw / 2, ih / 2, ih * 0.5
        sx, sy = cx + x0 / z * f, cy + y0 / z * f
        sx2, sy2 = cx + x0 / z2 * f, cy + y0 / z2 * f
        bright = np.clip(1.15 - z, 0.15, 1)
        sz = np.clip((1 - z) * 2.2 * ih / 270, 0.5, 6)
        vis = (sx > -10) & (sx < iw + 10) & (sy > -10) & (sy < ih + 10)
        idx = np.argsort(-z)
        idx = idx[vis[idx]]
        col = np.array(C.hex2rgb(p["star_color"]), np.float32)
        cols = np.concatenate([np.clip(col[None, :] * bright[idx, None], 0, 1),
                               np.ones((len(idx), 1), np.float32)], 1)
        b.segs(sx2[idx], sy2[idx], sx[idx], sy[idx], np.maximum(1, sz[idx].astype(int)), cols)

    def _terrain(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        react = float(p["bg_react"])
        travel = float(p["bg_speed"]) * t + react * a["cum_bass"]
        c2 = C.hex2rgb(p["bg_color2"])
        hy = ih * float(p["horizon"])
        t1, t2 = C.hex2rgb(p["terrain_color1"]), C.hex2rgb(p["terrain_color2"])
        NX, NZ = 34, 24
        xs = np.linspace(-26, 26, NX + 1)
        tr = travel * 3.0
        base = math.floor(tr)
        zw = base + np.arange(NZ + 1, dtype=float)
        zv = zw - tr + 1.2
        X, ZW = np.meshgrid(xs, zw)
        amp = float(p["terrain_height"]) * (2.0 + 1.2 * react * a["bass"])
        sd = c["seed"]
        Hh = (C.vnoise2(X * 0.22, ZW * 0.22, sd) + 0.4 * C.vnoise2(X * 0.55, ZW * 0.55, sd + 5)) / 1.4
        Hh = Hh * np.clip(np.abs(X) / 5.0, 0.12, 1.8) * amp
        Z = np.broadcast_to(zv[:, None], X.shape)
        f = ih * 1.0
        SX = iw / 2 + f * X / Z
        SY = hy - f * (Hh - 2.0) / Z
        P3 = np.stack([X, Hh, Z], -1)
        key = ("terr_idx", NX, NZ)
        if key not in self.cache:
            tris = []
            for iz in range(NZ - 1, -1, -1):
                for ix in range(NX):
                    tris.append(((iz, ix), (iz, ix + 1), (iz + 1, ix)))
                    tris.append(((iz, ix + 1), (iz + 1, ix + 1), (iz + 1, ix)))
            self.cache[key] = (np.array([[q[0] for q in tt] for tt in tris]),
                               np.array([[q[1] for q in tt] for tt in tris]))
        tz, tx = self.cache[key]
        V = P3[tz, tx]
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        n *= np.where(n[:, 1:2] < 0, -1, 1)
        sun_dir = np.array([-0.4, 0.8, 0.45]) / np.linalg.norm([-0.4, 0.8, 0.45])
        diff = np.clip(n @ sun_dir, 0, 1)
        hmax = max(1e-6, amp * 1.6)
        hgt = np.clip(V[:, :, 1].mean(1) / hmax, 0, 1)[:, None]
        col = (np.array(t1) * (1 - hgt) + np.array(t2) * hgt) * (0.35 + 0.75 * diff)[:, None]
        fz = (np.clip((V[:, :, 2].mean(1) - 3) / (NZ - 3), 0, 1) ** 1.3 * float(p["fog"]))[:, None]
        col = np.clip(col * (1 - fz) + np.array(c2) * fz, 0, 1)
        PX, PY = SX[tz, tx], SY[tz, tx]
        vis = ~((PX.max(1) < 0) | (PX.min(1) > iw) | (PY.min(1) > ih) | (PY.max(1) < 0))
        rows = tz[:, 0][vis]
        PX, PY, col = PX[vis], PY[vis], col[vis]
        N = len(PX)
        if N == 0:
            return
        xy = np.stack([PX, PY], -1).astype(np.float32)                 # (N,3,2)
        cols = np.concatenate([col, np.ones((N, 1))], 1).astype(np.float32)
        wire = p["terrain_wire"]
        dens = float(p.get("terrain_trees", 0.0))
        if dens > 0 and wire == "Нет":                                 # лес: деревья между рядами склонов
            fv = np.empty((N, 3, 6), np.float32)
            fv[..., :2] = xy
            fv[..., 2:] = cols[:, None, :]
            trees = self._trees(p, X, ZW, Hh, zv, iw, ih, hy, f, NZ, c2, base, c["seed"])
            for iz in range(NZ - 1, -1, -1):
                sel = rows == iz
                if sel.any():
                    b.parts.append(fv[sel].reshape(-1, 6))
                if iz in trees:
                    b.parts.append(trees[iz])
            return
        if wire == "Нет":
            b.tris(xy, cols)
            return
        lw = max(1, int(ih / 360)) if wire == "Заливка + каркас" else 1
        wc = rgba(C.hex2rgb(p["terrain_wire_color"]))
        e0, e1 = xy, xy[:, [1, 2, 0]]
        q = seg_quads(e0[..., 0].ravel(), e0[..., 1].ravel(), e1[..., 0].ravel(), e1[..., 1].ravel(),
                      float(lw)).reshape(N, 3, 4, 2)
        et = np.stack([q[:, :, [0, 1, 2]], q[:, :, [0, 2, 3]]], 2).reshape(N, 6, 3, 2)
        ev = np.empty((N, 6, 3, 6), np.float32)
        ev[..., :2] = et
        ev[..., 2:] = wc
        if wire == "Только каркас":
            b.parts.append(ev.reshape(-1, 6))
            return
        fv = np.empty((N, 1, 3, 6), np.float32)
        fv[:, 0, :, :2] = xy
        fv[:, 0, :, 2:] = cols[:, None, :]
        b.parts.append(np.concatenate([fv, ev], 1).reshape(-1, 6))

    def _trees(self, p, X, ZW, Hh, zv, iw, ih, hy, f, NZ, fogc, base_row, seed):
        """Low-poly ёлки на склонах: по рядам, чтобы их правильно закрывали ближние холмы."""
        key = ("tree_tpl",)
        if key not in self.cache:
            m = Mesh3D()
            m.frustum((0, 0, 0), (0, 0.38, 0), 0.08, 0.065, 5, np.array([0.0, 0.0, 0.0]))   # ствол (метка 0)
            for i in range(3):
                m.frustum((0, 0.3 + i * 0.42, 0), (0, 1.05 + i * 0.4, 0), 0.58 - 0.14 * i, 0.02, 6,
                          np.array([1.0, 1.0, 1.0]))                                         # хвоя (метка 1)
            self.cache[key] = (np.array(m.tris, float), np.array(m.cols, float)[:, 0], np.array(m.anch, float))
        T0, role, A0 = self.cache[key]
        dens = float(p["terrain_trees"])
        nz, nx = X.shape
        izs, ixs = np.meshgrid(np.arange(nz - 1), np.arange(nx), indexing="ij")
        izs, ixs = izs.ravel(), ixs.ravel()
        zi = (base_row + izs).astype(np.int64)
        def vh(a_, b_, k):                                   # быстрый детерминированный «шум» 0..1
            v = np.sin(a_ * 12.9898 + b_ * 78.233 + (seed + k) * 37.719) * 43758.5453
            return v - np.floor(v)
        hv = vh(ixs.astype(float), zi.astype(float), 1201)
        pick = hv < dens * 0.55
        izs, ixs, hv = izs[pick], ixs[pick], hv[pick]
        out = {}
        if not len(izs):
            return out
        jit = (vh(ixs.astype(float), zi[pick].astype(float), 1203) - 0.5) * 1.2
        wx = X[izs, ixs] + jit
        wy = Hh[izs, ixs] - 0.05
        wz = np.broadcast_to(zv[:, None], X.shape)[izs, ixs]
        sc = 0.75 + 0.7 * hv / max(1e-6, dens * 0.55)
        keep = wz > 1.5                              # ёлки вплотную к камере закрывали весь кадр
        izs, wx, wy, wz, sc = izs[keep], wx[keep], wy[keep], wz[keep], sc[keep]
        if not len(izs):
            return out
        W = T0[None] * sc[:, None, None, None] + np.stack([wx, wy, wz], -1)[:, None, None, :]   # (M,T,3,3)
        AW = A0[None] * sc[:, None, None] + np.stack([wx, wy, wz], -1)[:, None, :]
        cen = W.mean(2)
        n = np.cross(W[:, :, 1] - W[:, :, 0], W[:, :, 2] - W[:, :, 0])
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        n[np.sum(n * (cen - AW), -1) < 0] *= -1
        cam = np.array([0.0, 2.0, 0.0])
        front = np.sum(n * (cen - cam), -1) < 0
        sun = np.array([-0.4, 0.8, 0.45]) / np.linalg.norm([-0.4, 0.8, 0.45])
        diff = np.clip(n @ sun, 0, 1)
        leaf = np.array(C.hex2rgb(p["tree_color"]))
        trunk = np.array([0.24, 0.16, 0.1])
        basec = np.where(role[None, :, None] > 0.5, leaf, trunk)
        col = basec * (0.3 + 0.8 * diff)[..., None]
        fz = (np.clip((cen[..., 2] - 3) / (NZ - 3), 0, 1) ** 1.3 * float(p["fog"]))[..., None]
        col = np.clip(col * (1 - fz) + np.array(fogc) * fz, 0, 1)
        SX = iw / 2 + f * W[..., 0] / W[..., 2]
        SY = hy - f * (W[..., 1] - 2.0) / W[..., 2]
        fo = np.argsort(-cen[..., 2], axis=1)
        ni = np.arange(len(izs))[:, None]
        SX, SY, col, front = SX[ni, fo], SY[ni, fo], col[ni, fo], front[ni, fo]
        for iz in np.unique(izs):
            sel = izs == iz
            fr = front[sel]
            xy = np.stack([SX[sel][fr], SY[sel][fr]], -1).astype(np.float32)
            if not len(xy):
                continue
            v = np.empty((len(xy), 3, 6), np.float32)
            v[..., :2] = xy
            v[..., 2:5] = col[sel][fr][:, None, :]
            v[..., 5] = 1.0
            out[int(iz)] = v.reshape(-1, 6)
        return out

    # ============================================================ ОБЪЕКТЫ
    def _bars(self, b, c):
        p, a, iw, ih = c["p"], c["a"], c["iw"], c["ih"]
        n = int(p["bars_count"])
        spec = a["spec"]
        vals = np.interp(np.linspace(0, len(spec) - 1, n), np.arange(len(spec)), spec)
        c1, c2 = np.array(C.hex2rgb(p["bars_color1"])), np.array(C.hex2rgb(p["bars_color2"]))
        style = p["bars_style"]
        maxh = ih * float(p["bars_height"])
        by = ih * float(p["bars_y"])

        def cols(tv):
            tv = np.asarray(tv)[:, None]
            return np.concatenate([c1 * (1 - tv) + c2 * tv, np.ones((len(tv), 1))], 1)

        if style == "Круг":
            half = (n + 1) // 2
            v2 = np.interp(np.linspace(0, len(spec) - 1, half), np.arange(len(spec)), spec)
            vals = np.concatenate([v2, v2[::-1]])[:n]
            cx = iw / 2
            r0 = ih * 0.2 * (1 + 0.15 * a["kick"])
            da = 2 * np.pi / n * 0.32
            ang = 2 * np.pi * np.arange(n) / n - np.pi / 2
            r1 = r0 + 2 + vals * maxh * 0.5
            q = np.stack([np.stack([cx + r0 * np.cos(ang - da), by + r0 * np.sin(ang - da)], -1),
                          np.stack([cx + r1 * np.cos(ang - da), by + r1 * np.sin(ang - da)], -1),
                          np.stack([cx + r1 * np.cos(ang + da), by + r1 * np.sin(ang + da)], -1),
                          np.stack([cx + r0 * np.cos(ang + da), by + r0 * np.sin(ang + da)], -1)], 1)
            b.quads(q, cols(vals))
            return
        W = iw * float(p["bars_width"])
        x0 = (iw - W) / 2
        bw = W / n
        gap = max(1.0, bw * 0.22)
        i = np.arange(n)
        xa, xb = x0 + i * bw, x0 + (i + 1) * bw - gap
        if style == "Блоки (8-bit)":
            segs = 12
            sh = maxh / segs
            k = np.round(vals * segs).astype(int)
            ii, ss = np.nonzero(np.arange(segs)[None, :] < k[:, None])
            ya = by - (ss + 1) * sh
            b.rects(xa[ii], ya + max(1.0, sh * 0.2), xb[ii], ya + sh, cols(ss / (segs - 1)))
        elif style == "Зеркальные":
            hh = vals * maxh / 2
            b.rects(xa, by - hh, xb, by + hh, cols(vals))
        else:
            b.rects(xa, by - vals * maxh, xb, np.full(n, by), cols(vals))

    def _wave(self, b, c):
        p, a, iw, ih = c["p"], c["a"], c["iw"], c["ih"]
        w = a["wave"]
        xs = np.linspace(0, iw, min(iw, 512))
        ys = np.interp(np.linspace(0, len(w) - 1, len(xs)), np.arange(len(w)), w)
        ys = ih * float(p["wave_y"]) - ys * ih * float(p["wave_amp"])
        width = max(1, int(round(int(p["wave_thick"]) * ih / 270)))
        b.segs(xs[:-1], ys[:-1], xs[1:], ys[1:], float(width), rgba(C.hex2rgb(p["wave_color"])))

    def _center(self, c):
        p = c["p"]
        return float(p["poly_x"]) * c["iw"], float(p["poly_y"]) * c["ih"]

    def _particles(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        ot = c["feat"].onset_times
        life = 1.6
        bt = a["beat"]
        cx, cy = self._center(c)
        col = np.array(C.hex2rgb(p["part_color"]))
        size = max(1.0, float(p["part_size"]) * ih / 270)
        for k in range(max(0, bt - 8), bt):
            age = t - ot[k]
            if age < 0 or age > life:
                continue
            r = np.random.default_rng([c["seed"], 777, k])
            n = int(p["part_count"])
            ang = r.uniform(0, 2 * np.pi, n)
            spd = r.uniform(0.2, 1.0, n) * ih * 0.55 * float(p["part_speed"])
            drag = (1 - np.exp(-age * 2.5)) / 2.5
            x = cx + np.cos(ang) * spd * drag
            y = cy + np.sin(ang) * spd * drag + 0.5 * float(p["part_gravity"]) * ih * 0.6 * age ** 2
            fade = 1 - age / life
            s = size * (0.6 + 0.6 * fade)
            b.rects(x, y, x + s, y + s, rgba(col, 0.25 + 0.75 * fade))

    def _face_uvs(self, shape, V0, faces):
        """Координаты текстуры для каждой грани: видео растягивается на всю грань."""
        key = ("faceuv", shape)
        if key not in self.cache:
            out = []
            for face in faces:
                pts = V0[list(face)]
                e1 = pts[1] - pts[0]
                e1 = e1 / (np.linalg.norm(e1) + 1e-9)
                nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                e2 = np.cross(nrm, e1)
                e2 = e2 / (np.linalg.norm(e2) + 1e-9)
                q = np.stack([(pts - pts[0]) @ e1, (pts - pts[0]) @ e2], -1)
                q = (q - q.min(0)) / np.maximum(q.max(0) - q.min(0), 1e-6)
                out.append(np.stack([q[:, 0], 1 - q[:, 1]], -1).astype(np.float32))
            self.cache[key] = out
        return self.cache[key]

    def _draw_tgeo(self, verts, tex, res):
        data = np.ascontiguousarray(verts, np.float32).tobytes()
        if len(data) > self.tgeo_vbo.size:
            self.tgeo_vbo.orphan(len(data) * 2)
        self.tgeo_vbo.write(data)
        tex.use(0)
        self._set(self.p_tgeo, res=res, tex=0)
        self.tgeo_vao.render(moderngl.TRIANGLES, vertices=len(verts))

    def _poly(self, b, c, video=None, res=None):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        V0, faces, anchors = self._mesh(p["poly_shape"])
        fuv = self._face_uvs(p["poly_shape"], V0, faces) if video is not None else None
        count = int(p["poly_count"])
        cx0, cy0 = self._center(c)
        pulse = float(p["poly_pulse"])
        scale = float(p["poly_size"]) * ih * 0.5 * (1 + pulse * (0.3 * a["kick"] + 0.08 * a["bass"]))
        if count > 1:
            scale *= 0.55
        spk = float(p["poly_spikes"])
        if spk > 0:
            r = np.random.default_rng([c["seed"], 99, a["beat"]]).random(len(V0))
            V = V0 * (1 + spk * (0.1 + 0.9 * a["high"]) * r)[:, None]
        else:
            V = V0
        spin = float(p["poly_spin"])
        col = C.hex2rgb(p["poly_color"])
        wire = p["poly_wire"]
        wc = rgba(C.hex2rgb(p["poly_wire_color"]))
        lw = float(max(1, int(round(ih / 300)))) if wire == "Заливка + каркас" else 1.0
        polys = []
        cam = np.array([0, 0, 4.0])
        for ci in range(count):
            R = C.rot(spin * t * 0.7 + 0.4 + ci, spin * t * 1.1 + 0.25 * pulse * a["cum_bass"] + ci * 2,
                      0.25 * math.sin(t * 0.5 + ci))
            Vv = V @ R.T + cam
            Ar = (anchors @ R.T + cam) if anchors is not None else None
            if count > 1:
                ang = 2 * np.pi * ci / count + spin * t * 0.35
                ox, oy = math.cos(ang) * ih * 0.3, math.sin(ang) * ih * 0.3
            else:
                ox = oy = 0.0
            fpx = scale * 4
            sx = cx0 + ox + Vv[:, 0] * fpx / Vv[:, 2]
            sy = cy0 + oy - Vv[:, 1] * fpx / Vv[:, 2]
            for fi, face in enumerate(faces):
                pts3 = Vv[list(face)]
                cen = pts3.mean(axis=0)
                n = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
                nn = np.linalg.norm(n)
                if nn < 1e-12:
                    continue
                n = n / nn
                anc = Ar[fi] if Ar is not None else cam
                if n @ (cen - anc) < 0:
                    n = -n
                back = (n @ cen) > 0
                if back and wire != "Только каркас":
                    continue
                polys.append((cen[2], np.stack([sx[list(face)], sy[list(face)]], -1),
                              max(0.0, float(n @ C.LIGHT)), back, fi))
        polys.sort(key=lambda q: -q[0])
        if video is not None:                         # грани с видео концерта
            tv = []
            for _, pts, diff, back, fi in polys:
                m = len(pts)
                uv = fuv[fi]
                sh = 0.35 + 0.85 * diff
                for k in range(1, m - 1):
                    for j in (0, k, k + 1):
                        tv.append((pts[j, 0], pts[j, 1], uv[j, 0], uv[j, 1], sh))
            if tv:
                self._draw_tgeo(np.array(tv, np.float32), video, res)
            if wire == "Нет":
                return
            polys = [q for q in polys]
        parts = []
        for _, pts, diff, back, _fi in polys:
            m = len(pts)
            if wire != "Только каркас" and video is None:
                fc = rgba(col, 0.22 + 0.9 * diff)
                tri = np.stack([np.repeat(pts[:1], m - 2, 0), pts[1:-1], pts[2:]], 1)
                v = np.empty((m - 2, 3, 6), np.float32)
                v[..., :2] = tri
                v[..., 2:] = fc
                parts.append(v.reshape(-1, 6))
            if wire != "Нет":
                ec = wc.copy()
                if back:
                    ec[:3] *= 0.45
                e1 = pts[np.r_[1:m, 0]]
                q = seg_quads(pts[:, 0], pts[:, 1], e1[:, 0], e1[:, 1], lw)
                et = np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1).reshape(-1, 3, 2)
                v = np.empty((len(et), 3, 6), np.float32)
                v[..., :2] = et
                v[..., 2:] = ec
                parts.append(v.reshape(-1, 6))
        if parts:
            b.parts.append(np.concatenate(parts, 0))

    # ------------------------------------------------------------ видео концерта
    def _video(self, p, feat, t, out_w):
        mode = str(p.get("vid_bg", "Нет"))
        need = (mode != "Нет") or (p.get("poly_on") and p.get("poly_video"))
        if not need:
            return None
        path = str(p.get("vid_path") or "") or (getattr(feat, "path", None) or "")
        if not path:
            self.vid_err = "не выбран файл видео"
            return None
        fps = 30 if self.preview else int(p["fps"])
        mw = 640 if self.preview else min(1920, max(320, int(out_w)))
        key = (path, mw, fps)
        if self.vsrc_key != key:
            if self.vsrc is not None:
                self.vsrc.close()
            self.vsrc, self.vsrc_key, self.vid_err = None, key, None
            try:
                self.vsrc = VideoSource(path, mw, fps)
            except Exception as ex:
                self.vid_err = str(ex)
        if self.vsrc is None:
            return None
        frame = self.vsrc.get(t + float(p.get("vid_offset", 0.0)))
        if frame is None:
            frame = np.zeros((self.vsrc.h, self.vsrc.w, 3), np.uint8)
        if self.vid_tex is None or self.vid_tex.size != (self.vsrc.w, self.vsrc.h):
            if self.vid_tex is not None:
                self.vid_tex.release()
            self.vid_tex = self.ctx.texture((self.vsrc.w, self.vsrc.h), 3)
            self.vid_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.vid_tex.repeat_x = self.vid_tex.repeat_y = False
            self.vid_serial = -1
        if self.vsrc.serial != self.vid_serial or self.vsrc.cur is None:
            self.vid_tex.write(np.ascontiguousarray(frame).tobytes())
            self.vid_serial = self.vsrc.serial
            self.vid_avg = tuple(frame[::16, ::16].reshape(-1, 3).mean(0) / 255.0)
        return self.vid_tex

    def _video_scale(self, p, vt, W, H):
        """Во сколько раз видео больше/меньше кадра по осям (для «заполнить» / «вписать»)."""
        va = vt.size[0] / vt.size[1]
        fa = W / H
        cover = not str(p.get("vid_fit", "")).startswith("Вписать")
        if cover:
            return (fa / va, 1.0) if va > fa else (1.0, va / fa)
        return (1.0, va / fa) if va > fa else (fa / va, 1.0)

    def _video_backdrop(self, c, vt, res):
        p, iw, ih = c["p"], c["iw"], c["ih"]
        sx, sy = self._video_scale(p, vt, iw, ih)
        if sx <= 1 and sy <= 1:                   # заполнить: обрезаем края видео
            quad = np.array([[[0, 0], [iw, 0], [iw, ih], [0, ih]]], np.float32)
            u0, u1, v0, v1 = 0.5 - sx / 2, 0.5 + sx / 2, 0.5 - sy / 2, 0.5 + sy / 2
            uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.float32)
        else:                                     # вписать: видео меньше кадра, по краям — фон
            w, h = iw / sx, ih / sy
            x0, y0 = (iw - w) / 2, (ih - h) / 2
            quad = np.array([[[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]], np.float32)
            uv = None
        self.ctx.enable(moderngl.BLEND)
        self._draw_tex_quads(vt, quad, res, 1.0, uv, float(p.get("vid_bright", 1.0)))

    def _tv_room(self, c, vt, res):
        """Тёмная low-poly комната, на тумбе — кинескопный телевизор, на экране — концерт."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        cam_amt = float(p.get("vid_cam", 1.0))
        yaw = math.sin(t * 0.13) * 0.32 * cam_amt
        dist = 2.45 - 0.22 * cam_amt * math.sin(t * 0.09) - 0.05 * a["bass"] * cam_amt
        target = np.array([0.0, 1.0, 0.0])
        pos = np.array([math.sin(yaw) * dist, 1.25 + 0.08 * cam_amt * math.sin(t * 0.21), -math.cos(yaw) * dist])
        fwd = target - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
        F = ih * 1.15

        def proj(P):
            d = np.asarray(P, float) - pos
            x, y, z = d @ right, d @ up, d @ fwd
            z = np.maximum(z, 0.05)
            return np.stack([iw / 2 + x / z * F, ih / 2 - y / z * F], -1), z

        room = C.hex2rgb(p.get("vid_room", "#2a2622"))
        glow = float(p.get("vid_glow", 1.0))
        lc = (np.array(self.vid_avg if vt is not None else (0.55, 0.6, 0.7)) * 0.7 + 0.3) * 4.0 * glow \
            * (0.85 + 0.3 * a["vol"])
        light = np.array([-0.09, 1.05, -1.5])
        faces = []                                 # (углы 4×3, нормаль, базовый цвет)

        def quad(p0, p1, p2, p3, n, col):
            faces.append((np.array([p0, p1, p2, p3], float), np.array(n, float), np.array(col, float)))

        def box(cx, cy, cz, sx, sy, sz, col):
            x0, x1, y0, y1, z0, z1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2
            quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (0, 0, -1), col)    # перед
            quad((x1, y1, z1), (x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (0, 0, 1), col)     # зад
            quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), (0, 1, 0), col)     # верх
            quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0, -1, 0), col)    # низ
            quad((x0, y1, z1), (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (-1, 0, 0), col)    # лево
            quad((x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (1, 0, 0), col)     # право

        # пол и стена плитками — свет экрана ложится ступеньками, по-low-poly
        for i in range(-8, 8):
            for k in range(-3, 6):
                quad((i, 0, k + 1), (i + 1, 0, k + 1), (i + 1, 0, k), (i, 0, k), (0, 1, 0),
                     np.array(room) * (0.9 + 0.1 * ((i + k) % 2)))
        for i in range(-8, 8):
            for j in range(0, 4):
                quad((i, j + 1, 3.0), (i + 1, j + 1, 3.0), (i + 1, j, 3.0), (i, j, 3.0), (0, 0, -1),
                     np.array(room) * 1.15)
        box(0, 0.3, 0.05, 1.7, 0.6, 1.1, np.array(room) * 1.6 + np.array([0.06, 0.03, 0.0]))   # тумба
        tvc = np.array([0.075, 0.075, 0.08])
        box(0, 1.05, 0.0, 1.25, 0.9, 0.9, tvc)                                                 # корпус
        box(0, 1.05, 0.55, 0.85, 0.6, 0.3, tvc * 0.8)                                          # «кинескоп» сзади
        box(0.47, 1.22, -0.46, 0.12, 0.12, 0.04, tvc * 1.8)                                    # ручки
        box(0.47, 1.0, -0.46, 0.12, 0.12, 0.04, tvc * 1.8)
        # отбрасываем невидимые, считаем свет, сортируем от дальних к ближним
        drawn = []
        for pts, n, col in faces:
            ctr = pts.mean(0)
            if n @ (ctr - pos) >= 0:
                continue
            dv = light - ctr
            dd = np.linalg.norm(dv)
            lam = max(0.0, float(n @ dv) / (dd + 1e-6))
            shade = 0.45 + lam / (1 + 0.18 * dd * dd) * lc
            sp, z = proj(pts)
            if (z < 0.08).any():
                continue
            drawn.append((float(z.mean()), sp, np.clip(col * shade, 0, 1)))
        drawn.sort(key=lambda q: -q[0])
        b = Batch()
        if drawn:
            q = np.array([d[1] for d in drawn], np.float32)
            cols = np.concatenate([np.array([d[2] for d in drawn], np.float32), np.ones((len(drawn), 1), np.float32)], 1)
            b.quads(q, cols)
        # антенна-«рога»
        for ex in (-0.45, 0.42):
            sp, _z = proj(np.array([[0.0, 1.5, 0.15], [ex, 2.25, 0.3]]))
            b.segs(sp[:1, 0], sp[:1, 1], sp[1:, 0], sp[1:, 1], max(1.0, ih / 300), rgba((0.35, 0.35, 0.36)))
        self.ctx.enable(moderngl.BLEND)
        self._flush(b, res)
        # экран
        z0 = -0.452
        scr = np.array([[-0.5, 1.4, z0], [0.33, 1.4, z0], [0.33, 0.72, z0], [-0.5, 0.72, z0]])
        sp, _z = proj(scr)
        if vt is not None:
            sa = 0.83 / 0.68
            va = vt.size[0] / vt.size[1]
            if va > sa:
                du = sa / va
                uv = np.array([[0.5 - du / 2, 0], [0.5 + du / 2, 0], [0.5 + du / 2, 1], [0.5 - du / 2, 1]])
            else:
                dv = va / sa
                uv = np.array([[0, 0.5 - dv / 2], [1, 0.5 - dv / 2], [1, 0.5 + dv / 2], [0, 0.5 + dv / 2]])
            self._draw_tex_quads(vt, sp[None], res, 1.0, uv, float(p.get("vid_bright", 1.0)) * 1.1)
        else:
            nb = Batch()
            g_ = 0.25 + 0.5 * c["rng"].random()
            nb.quads(sp[None].astype(np.float32), np.array([[g_, g_, g_, 1.0]], np.float32))
            self._flush(nb, res)
        gb = Batch()                               # блик на стекле
        gl = np.array([sp[0], sp[0] + (sp[1] - sp[0]) * 0.45, sp[0] + (sp[3] - sp[0]) * 0.55], np.float32)
        gb.tris_vc(gl[None], np.array([[[1, 1, 1, 0.10], [1, 1, 1, 0.0], [1, 1, 1, 0.0]]], np.float32))
        self._flush(gb, res)

    def _flush(self, b, res, scissor=None):
        arr = b.array()
        if arr is None:
            return
        data = arr.tobytes()
        if len(data) > self.geo_cap:
            self.geo_vbo.orphan(len(data) * 2)
            self.geo_cap = len(data) * 2
        self.geo_vbo.write(data)
        self._set(self.p_geo, res=res)
        self.ctx.scissor = scissor
        self.geo_vao.render(moderngl.TRIANGLES, vertices=len(arr))
        self.ctx.scissor = None

    # ------------------------------------------------------------ солнце
    def _sun2(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        style = p["sun2_style"]
        cx, cy = float(p["sun2_x"]) * iw, float(p["sun2_y"]) * ih
        pulse = float(p["sun2_pulse"])
        R = max(2.0, float(p["sun2_size"]) * ih * (1 + pulse * (0.16 * a["kick"] + 0.04 * a["bass"])))
        c1, c2 = C.hex2rgb(p["sun2_color1"]), C.hex2rgb(p["sun2_color2"])
        rc = C.hex2rgb(p["sun2_ray_color"])
        n = int(p["sun2_rays"])
        sp = float(p["sun2_spectrum"])
        spec = a["spec"]
        half = (n + 1) // 2
        v2 = np.interp(np.linspace(0, len(spec) - 1, half), np.arange(len(spec)), spec)
        vals = np.concatenate([v2, v2[::-1]])[:n]            # симметрично, бас сверху
        L = float(p["sun2_ray_len"]) * R * ((1 - sp) + sp * (0.2 + 1.3 * vals))
        L = L * (1 + pulse * 0.35 * a["kick"])
        rot = float(p["sun2_spin"]) * t - np.pi / 2
        ang = rot + 2 * np.pi * np.arange(n) / n
        hw = np.pi / n * float(p["sun2_ray_width"])          # половина углового размера луча
        glow = float(p["sun2_glow"])

        # сияние
        if glow > 0 and style != "8-bit":
            gr = R * (1 + 2.4 * glow * (1 + 0.35 * a["bass"]))
            gc = c2 if style != "Затмение" else C.hex2rgb(p["sun2_ray_color"])
            al = 0.55 * glow * (0.75 + 0.4 * a["vol"])
            b.ring(poly_pts(cx, cy, gr, 64), poly_pts(cx, cy, R * 0.98, 64), rgba_a(gc, 0.0), rgba_a(gc, al))

        if style == "8-bit":
            blk = max(2.0, R * 0.2)
            q, cols = [], []
            for i in range(n):
                k = int(max(1, round(L[i] / blk)))
                for j in range(k):
                    d = R + blk * (j + 0.9)
                    x = round(cx + np.cos(ang[i]) * d)
                    y = round(cy + np.sin(ang[i]) * d)
                    s_ = blk * (0.35 + 0.55 * float(p["sun2_ray_width"])) * (1 - 0.35 * j / max(1, k))
                    q.append((x - s_ / 2, y - s_ / 2, x + s_ / 2, y + s_ / 2))
                    cols.append(rgba(rc if j % 2 == 0 else c2))
            if q:
                q = np.array(q, np.float32)
                b.rects(q[:, 0], q[:, 1], q[:, 2], q[:, 3], np.array(cols))
            # ступенчатый диск полосами сверху вниз
            step = max(1.0, R / 7)
            ys = np.arange(cy - R, cy + R, step)
            yc = ys + step / 2
            hwid = np.sqrt(np.maximum(0, R * R - (yc - cy) ** 2))
            hwid = np.round(hwid / step) * step
            tt = ((yc - (cy - R)) / (2 * R))[:, None]
            colz = np.concatenate([np.array(c1) * (1 - tt) + np.array(c2) * tt, np.ones((len(ys), 1))], 1)
            ok = hwid > 0
            b.rects((cx - hwid)[ok], ys[ok], (cx + hwid)[ok] - 1, (ys + step)[ok] - 1, colz[ok])
            return

        # лучи
        if style == "Клинья":
            lens = L * np.where(np.arange(n) % 2 == 1, 0.62, 1.0)
            r0 = R * 0.9
            w0 = np.full(n, 2 * r0 * np.sin(hw))
            w1 = np.zeros(n) + 0.6
            tip_a = 0.35
        elif style == "Тонкие лучи":
            lens = L * (0.75 + 0.5 * ((np.arange(n) * 7919) % 5) / 4)
            r0 = R * 1.02
            w0 = np.full(n, max(1.0, float(p["sun2_ray_width"]) * ih / 120))
            w1 = w0 * 0.6
            tip_a = 0.05
        else:                                   # Затмение: дрожащая корона
            jit = np.array([C.vnoise2(i * 1.37, t * 1.8, c["seed"]) for i in range(n)])
            lens = L * (0.35 + 1.1 * jit)
            r0 = R * 0.98
            w0 = np.full(n, max(1.0, float(p["sun2_ray_width"]) * ih / 140))
            w1 = w0 * 0.4
            tip_a = 0.0
        ca, sa = np.cos(ang), np.sin(ang)
        nx, ny = -sa, ca
        bx, by = cx + ca * r0, cy + sa * r0
        tx, ty = cx + ca * (R + lens), cy + sa * (R + lens)
        q = np.stack([np.stack([bx + nx * w0 / 2, by + ny * w0 / 2], -1),
                      np.stack([tx + nx * w1 / 2, ty + ny * w1 / 2], -1),
                      np.stack([tx - nx * w1 / 2, ty - ny * w1 / 2], -1),
                      np.stack([bx - nx * w0 / 2, by - ny * w0 / 2], -1)], 1)
        base_c = rgba_a(rc, 1.0)
        tip_c = rgba_a(C.lerp_c(rc, c2, 0.4), tip_a)
        b.quads_vc(q, np.stack([base_c, tip_c, tip_c, base_c])[None].repeat(n, 0))

        # диск
        disc = poly_pts(cx, cy, R, 64)
        if style == "Затмение":
            b.fan(cx, cy, disc, rgba(c1), rgba(c1))
            th = max(1.0, R * (0.035 + 0.05 * a["kick"]))
            b.ring(poly_pts(cx, cy, R + th, 64), disc, rgba_a(c2, 0.9), rgba_a(c2, 1.0))
            if a["kick"] > 0.2:                 # "бриллиантовое кольцо" на ударе
                fa = rot * 0.5 + 0.8
                fx, fy = cx + np.cos(fa) * R, cy + np.sin(fa) * R
                fr = R * 0.35 * a["kick"]
                b.fan(fx, fy, poly_pts(fx, fy, fr, 24), rgba_a((1, 1, 1), a["kick"]), rgba_a(c2, 0.0))
        else:
            b.fan(cx, cy - R * 0.25, disc, rgba(c1), rgba(c2))

    # ------------------------------------------------------------ туннель
    def _tunnel(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        n_sides, rot0 = SIDES.get(p["tun_shape"], (4, np.pi / 4))
        n = int(p["tun_count"])
        travel = float(p["tun_speed"]) * t * 1.5 + float(p["tun_react"]) * a["cum_bass"] * 1.5
        base = math.floor(travel)
        cx, cy = float(p["tun_x"]) * iw, float(p["tun_y"]) * ih
        maxr = math.hypot(iw, ih) * 0.42
        c1, c2 = C.hex2rgb(p["tun_color1"]), C.hex2rgb(p["tun_color2"])
        tw = float(p["tun_twist"])
        filled = p["tun_mode"].startswith("Заливка")
        rings = []
        for k in range(n):
            gi = base + k
            z = gi - travel + 0.35
            if z <= 0.05:
                continue
            r = maxr / z * (1 + 0.05 * a["bass"])
            sway = min(1.0, z / 4.0)
            ox = math.sin(t * 0.6 + gi * 0.35) * iw * 0.03 * sway
            oy = math.cos(t * 0.5 + gi * 0.3) * ih * 0.03 * sway
            rot = rot0 + tw * (gi * 0.5 + t * 0.4)
            rings.append((z, gi, r, cx + ox, cy + oy, rot))
        if filled:
            rings.sort(key=lambda q: q[0])           # ближние (большие) первыми, дальние сверху
            for z, gi, r, x, y, rot in rings:
                fog = min(1.0, z / n) ** 0.8
                col = c1 if gi % 2 == 0 else c2
                col = C.lerp_c(col, (0, 0, 0), fog * 0.85)
                pts = poly_pts(x, y, r, n_sides, rot)
                b.fan(x, y, pts, rgba(col), rgba(col))
        else:
            rings.sort(key=lambda q: -q[0])          # дальние первыми
            th0 = float(p["tun_thick"]) * ih * 0.08
            for z, gi, r, x, y, rot in rings:
                th = max(1.0, th0 / z)
                al = max(0.0, min(1.0, 1.25 - z / n))
                col = c1 if gi % 2 == 0 else c2
                if a["kick"] > 0.5 and z < 2:
                    col = C.lerp_c(col, (1, 1, 1), 0.5 * a["kick"])
                b.ring(poly_pts(x, y, r, n_sides, rot), poly_pts(x, y, max(0.0, r - th), n_sides, rot),
                       rgba_a(col, al), rgba_a(col, al))

    # ------------------------------------------------------------ ударные волны
    def _shockwaves(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        ot = c["feat"].onset_times
        n_sides, rot0 = SIDES.get(p["ring_shape"], (48, 0.0))
        cx, cy = float(p["ring_x"]) * iw, float(p["ring_y"]) * ih
        col = C.hex2rgb(p["ring_color"])
        spd = float(p["ring_speed"])
        life = 1.4 / spd
        rmax = math.hypot(iw, ih) * 0.6
        bt = a["beat"]
        for k in range(max(0, bt - 10), bt):
            age = t - ot[k]
            if age < 0 or age > life:
                continue
            u = age / life
            r = rmax * (1 - (1 - u) ** 2.2)
            th = max(1.0, float(p["ring_thick"]) * ih * 0.05 * (1 - u) ** 1.2)
            al = (1 - u) ** 1.5
            b.ring(poly_pts(cx, cy, r + th, n_sides, rot0), poly_pts(cx, cy, r, n_sides, rot0),
                   rgba_a(col, al), rgba_a(col, al))

    # ------------------------------------------------------------ глаз
    def _eye_gaze(self, c, e):
        p, a, t = c["p"], c["a"], c["t"]
        mode = p["eye_look"]
        sd = c["seed"]
        if mode == "Смотрит в камеру":
            return (C.vnoise2(t * 3, e * 5.0, sd) - 0.5) * 0.08, (C.vnoise2(t * 3, e * 5.0 + 9, sd) - 0.5) * 0.06
        if mode == "Плавно блуждает":
            return ((C.vnoise2(t * 0.45, e * 3.1, sd + 1) - 0.5) * 2.2,
                    (C.vnoise2(t * 0.45, e * 3.1 + 7, sd + 2) - 0.5) * 1.6)
        bt = a["beat"]

        def target(k):
            return (hash01(sd, 31, e, k) * 2 - 1) * 0.95, (hash01(sd, 37, e, k) * 2 - 1) * 0.7

        x0, y0 = target(bt - 1)
        x1, y1 = target(bt)
        m = smoothstep(a["since"] / 0.09)
        return x0 + (x1 - x0) * m, y0 + (y1 - y0) * m

    def _eyes(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        cnt = int(p["eye_count"])
        sd = c["seed"]
        size = float(p["eye_size"])
        eyes = []
        if cnt == 1:
            eyes.append((float(p["eye_x"]) * iw, float(p["eye_y"]) * ih, size * ih * 0.5))
        else:
            r = np.random.default_rng([sd, 55, cnt])
            for _ in range(cnt):
                eyes.append((r.uniform(0.12, 0.88) * iw, r.uniform(0.18, 0.82) * ih,
                             size * ih * 0.28 * r.uniform(0.55, 1.0)))
        white, iris = C.hex2rgb(p["eye_white"]), C.hex2rgb(p["eye_iris"])
        veins = float(p["eye_veins"])
        blink = float(p["eye_blink"])
        dil = float(p["eye_dilate"])
        M = 33
        xs = np.linspace(-1, 1, M)
        prof = 1 - xs ** 2
        for e, (cx, cy, w) in enumerate(eyes):
            h = w * 0.46
            # моргание
            slot_len = 0.7
            off = hash01(sd, 71, e) * slot_len
            slot = math.floor((t + off) / slot_len)
            o = 1.0
            if hash01(sd, 73, e, slot) < blink * 0.3:
                ph = ((t + off) - slot * slot_len) / 0.22
                if ph < 1:
                    o = abs(2 * ph - 1)
            o = max(0.0, o * (1 - 0.25 * a["kick"] * blink))
            up = cy - h * o * prof
            lo = cy + h * o * prof * 0.9
            X = cx + xs * w
            lid_w = max(1.0, w * 0.045)
            dark = rgba((0.08, 0.05, 0.05))
            if o > 0.04:
                outline = np.concatenate([np.stack([X, up], -1), np.stack([X[::-1][1:-1], lo[::-1][1:-1]], -1)])
                edge = C.lerp_c(white, (0.75, 0.15, 0.12), min(1.0, veins * 0.9))
                b.fan(cx, cy, outline, rgba(white), rgba(edge, 0.85))
                # прожилки
                rv = np.random.default_rng([sd, 91, e])
                for _ in range(int(veins * 12)):
                    side = rv.random() < 0.5
                    xi = rv.uniform(-0.95, -0.45) if side else rv.uniform(0.45, 0.95)
                    yi = rv.uniform(-0.4, 0.4)
                    px, py = cx + xi * w, cy + yi * h * o
                    tx_ = cx + xi * w * rv.uniform(0.35, 0.6)
                    ty_ = cy + (yi + rv.uniform(-0.3, 0.3)) * h * o * 0.6
                    mx, my = (px + tx_) / 2 + rv.uniform(-1, 1) * w * 0.05, (py + ty_) / 2
                    vc = rgba_a((0.7, 0.08, 0.08), 0.35 + 0.5 * veins)
                    vw = max(1.0, w * 0.012)
                    b.segs(np.array([px, mx]), np.array([py, my]), np.array([mx, tx_]), np.array([my, ty_]),
                           vw, vc)
                # радужка и зрачок (обрезаются веками)
                gx, gy = self._eye_gaze(c, e)
                ri = h * 0.92
                ix, iy = cx + gx * w * 0.42, cy + gy * h * 0.3

                def clamp(pts):
                    dx = np.clip(pts[:, 0] - cx, -w, w)
                    xn = dx / w
                    pr = 1 - xn ** 2
                    dy = np.clip(pts[:, 1] - cy, -h * o * pr, h * o * pr * 0.9)
                    return np.stack([cx + dx, cy + dy], -1)

                def cfan(x, y, r, col_c, col_e, n=40):
                    pts = clamp(poly_pts(x, y, r, n))
                    ctr = clamp(np.array([[x, y]]))[0]
                    b.fan(ctr[0], ctr[1], pts, col_c, col_e)

                cfan(ix, iy, ri, rgba(iris, 1.25), rgba(iris, 0.45))
                pr_ = ri * (0.3 + 0.38 * dil * a["bass"] + 0.12 * dil * a["kick"])
                cfan(ix, iy, pr_, rgba((0.01, 0.01, 0.01)), rgba((0.02, 0.02, 0.02)))
                gs = ri * 0.2
                gx_, gy_ = ix - ri * 0.38, iy - ri * 0.38
                g_ = clamp(np.array([[gx_, gy_], [gx_ + gs, gy_ + gs]]))
                if g_[1, 0] - g_[0, 0] > 0.5 and g_[1, 1] - g_[0, 1] > 0.5:
                    b.rects(g_[0, 0], g_[0, 1], g_[1, 0], g_[1, 1], rgba((1, 1, 1), 0.95))
            # веки
            b.segs(X[:-1], up[:-1], X[1:], up[1:], lid_w * 1.6, dark)
            b.segs(X[:-1], lo[:-1], X[1:], lo[1:], lid_w, dark)

    # ------------------------------------------------------------ летающие кости
    @staticmethod
    def _emit_shapes(b, tid, pos, ang, scale, alpha, role_cols):
        """Рисует фигуры в заданном порядке. tid — номер шаблона у каждой фигуры."""
        tpls = shape_templates()
        n = len(tid)
        i = 0
        while i < n:                                   # подряд идущие одинаковые фигуры — одним куском
            j = i + 1
            while j < n and tid[j] == tid[i]:
                j += 1
            tris, roles = tpls[tid[i]]
            ca, sa = np.cos(ang[i:j]), np.sin(ang[i:j])
            sc = scale[i:j]
            X, Y = tris[None, :, :, 0], tris[None, :, :, 1]
            xr = (X * ca[:, None, None] - Y * sa[:, None, None]) * sc[:, None, None] + pos[i:j, 0, None, None]
            yr = (X * sa[:, None, None] + Y * ca[:, None, None]) * sc[:, None, None] + pos[i:j, 1, None, None]
            xy = np.stack([xr, yr], -1).reshape(-1, 3, 2)
            col = np.repeat(role_cols[roles][None], j - i, 0)
            col[..., 3] *= alpha[i:j, None]
            b.tris(xy, col.reshape(-1, 4))
            i = j

    def _bones3d(self, b, pos, sc, al, ang3, lens, p, ih):
        """Low-poly 3D-кости: поворот по трём осям, плоская заливка граней, отбрасывание невидимых."""
        n = len(pos)
        if n == 0:
            return
        V, F, A, tint = bone_mesh()
        R = rot_batch(ang3[:, 0], ang3[:, 1], ang3[:, 2])                 # (n,3,3)
        stretch = np.stack([lens, np.ones(n), np.ones(n)], -1)[:, None, :]
        Vr = np.einsum("nij,nvj->nvi", R, V[None] * stretch)              # (n,V,3)
        Ar = np.einsum("nij,ntj->nti", R, A[None] * stretch)              # (n,T,3)
        P = Vr[:, F]                                                      # (n,T,3,3)
        cen = P.mean(2)
        nrm = np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0])
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9
        flip = np.sum(nrm * (cen - Ar), -1) < 0
        nrm[flip] *= -1
        front = nrm[..., 2] < 0                                           # смотрит на зрителя
        wire = p.get("bone_wire", "Нет")
        diff = np.clip(nrm @ C.LIGHT, 0, 1)
        base = np.array(C.hex2rgb(p["bone_color"]), np.float32)
        shade = (0.24 + 0.9 * diff) * (1 + 0.07 * tint[None])
        col = np.clip(base[None, None] * shade[..., None], 0, 1)          # (n,T,3)
        wc = np.array(C.hex2rgb(p["bone_outline"]), np.float32)
        # экранные координаты
        SX = pos[:, 0, None, None] + P[..., 0] * sc[:, None, None]
        SY = pos[:, 1, None, None] - P[..., 1] * sc[:, None, None]
        # порядок: кости — как пришли (дальние первыми), грани внутри кости — от дальних к ближним
        fo = np.argsort(-cen[..., 2], axis=1)
        ni = np.arange(n)[:, None]
        SX, SY, col, front = SX[ni, fo], SY[ni, fo], col[ni, fo], front[ni, fo]
        keep = front if wire != "Только каркас" else np.ones_like(front)
        bi = np.broadcast_to(np.arange(n)[:, None], keep.shape)[keep]
        xy = np.stack([SX[keep], SY[keep]], -1).astype(np.float32)          # (M,3,2)
        M = len(xy)
        if M == 0:
            return
        alpha = al[bi].astype(np.float32)
        if wire == "Нет":
            fv = np.empty((M, 3, 6), np.float32)
            fv[..., :2] = xy
            fv[..., 2:5] = col[keep][:, None, :]
            fv[..., 5] = alpha[:, None]
            b.parts.append(fv.reshape(-1, 6))
            return
        lw = 1.0 if wire == "Только каркас" else max(1.0, ih / 360)
        e0, e1 = xy, xy[:, [1, 2, 0]]
        q = seg_quads(e0[..., 0].ravel(), e0[..., 1].ravel(), e1[..., 0].ravel(), e1[..., 1].ravel(),
                      lw).reshape(M, 3, 4, 2)
        et = np.stack([q[:, :, [0, 1, 2]], q[:, :, [0, 2, 3]]], 2).reshape(M, 6, 3, 2)
        ev = np.empty((M, 6, 3, 6), np.float32)
        ev[..., :2] = et
        ecol = np.repeat(wc[None], M, 0)
        if wire == "Только каркас":
            ecol = ecol * np.where(front[keep], 1.0, 0.4)[:, None]
        ev[..., 2:5] = ecol[:, None, None, :]
        ev[..., 5] = alpha[:, None, None]
        if wire == "Только каркас":
            b.parts.append(ev.reshape(-1, 6))
            return
        fv = np.empty((M, 1, 3, 6), np.float32)
        fv[:, 0, :, :2] = xy
        fv[:, 0, :, 2:5] = col[keep][:, None, :]
        fv[:, 0, :, 5] = alpha[:, None]
        b.parts.append(np.concatenate([fv, ev], 1).reshape(-1, 6))

    def _draw_bone_set(self, b, tid, pos, rot, sc, al, ang3, lens, role_cols, p, ih):
        """Выводит набор фигур по порядку; кости в 3D-режиме — моделями, остальное — плоско."""
        is3d = (tid == 0) & (p.get("bone_style", "Low poly 3D") == "Low poly 3D")
        n = len(tid)
        i = 0
        while i < n:
            j = i + 1
            while j < n and is3d[j] == is3d[i]:
                j += 1
            if is3d[i]:
                self._bones3d(b, pos[i:j], sc[i:j] * 0.95, al[i:j], ang3[i:j], lens[i:j], p, ih)
            else:
                self._emit_shapes(b, tid[i:j], pos[i:j], rot[i:j], sc[i:j], al[i:j], role_cols)
            i = j

    def _bones(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        kind = p["bone_type"]
        motion = p["bone_motion"]
        sd = c["seed"]
        S = float(p["bone_size"]) * ih * (1 + float(p["bone_pulse"]) * 0.25 * a["kick"])
        spin = float(p["bone_spin"])
        travel = float(p["bone_speed"]) * t + float(p["bone_react"]) * a["cum_bass"] * 0.6
        cx, cy = float(p["bone_x"]) * iw, float(p["bone_y"]) * ih
        role_cols = np.array([rgba(C.hex2rgb(p["bone_outline"])), rgba(C.hex2rgb(p["bone_color"])),
                              rgba(C.hex2rgb(p["bone_outline"]))], np.float32)

        def kinds(n, r, beat_seed):
            """Номер шаблона: 0 кость, 1 череп, 2..7 игральная кость со значением 1..6."""
            if kind == "Кости":
                k = np.zeros(n, int)
            elif kind == "Черепа":
                k = np.ones(n, int)
            elif kind == "Игральные кости":
                k = np.full(n, 2)
            else:
                k = np.arange(n) % 3
                k = np.where(k == 2, 2, k)
            dice = np.random.default_rng([sd, 999, beat_seed]).integers(0, 6, n)   # перебрасываются на удар
            return np.where(k == 2, 2 + dice, k)

        if motion == "Разлетаются на удар":
            ot = c["feat"].onset_times
            life = 2.2
            bt = a["beat"]
            per = int(min(int(p["bone_count"]), 40))
            for k in range(max(0, bt - 10), bt):
                age = t - ot[k]
                if age < 0 or age > life:
                    continue
                r = np.random.default_rng([sd, 888, k])
                ang0 = r.uniform(0, 2 * np.pi, per)
                spd = r.uniform(0.35, 1.0, per) * ih * 0.9 * max(0.2, float(p["bone_speed"]))
                drag = (1 - np.exp(-age * 2.0)) / 2.0
                pos = np.stack([cx + np.cos(ang0) * spd * drag,
                                cy + np.sin(ang0) * spd * drag + 0.35 * ih * age ** 2], -1)
                rot = r.uniform(0, 6.28, per) + age * spin * 5 * r.choice([-1, 1], per)
                sc = S * r.uniform(0.6, 1.1, per)
                al = np.full(per, min(1.0, (life - age) / 0.5))
                ang3 = r.uniform(0, 6.28, (per, 3)) + age * spin * 4 * r.uniform(-1, 1, (per, 3))
                lens = r.uniform(0.75, 1.2, per)
                tid = kinds(per, r, k)
                order = np.argsort(tid, kind="stable")
                self._draw_bone_set(b, tid[order], pos[order], rot[order], sc[order], al[order],
                                    ang3[order], lens[order], role_cols, p, ih)
            return

        n = int(p["bone_count"])
        key = ("bones", sd, n)
        if key not in self.cache:
            r = np.random.default_rng([sd, 777, n])
            self.cache[key] = (r.random(n), r.random(n), r.random(n), r.uniform(0.5, 1.5, n),
                               r.uniform(0, 6.28, n), r.choice([-1.0, 1.0], n),
                               r.uniform(0, 6.28, (n, 3)), r.uniform(-1, 1, (n, 3)), r.uniform(0.75, 1.2, n))
        x0, y0, z0, f, ph, dr, ph3, w3, lens = self.cache[key]
        tid = kinds(n, None, a["beat"])
        rot = ph + t * spin * f * dr
        w3 = np.sign(w3) * (0.4 + 0.6 * np.abs(w3))                       # кувырок по всем осям
        ang3 = ph3 + t * spin * 0.8 * f[:, None] * w3
        if motion == "Летят на зрителя":
            z = (z0 - travel * 0.08) % 1.0 * 0.95 + 0.05
            xs = cx + (x0 * 2 - 1) / z * ih * 0.35
            ys = cy + (y0 * 2 - 1) / z * ih * 0.35
            sc = S * 0.25 / z
            al = np.clip((1 - z) * 1.8, 0, 1)
            vis = (xs > -sc) & (xs < iw + sc) & (ys > -sc) & (ys < ih + sc)
            order = np.argsort(-z)
        elif motion == "Кружат вокруг центра":
            ang = ph + travel * 0.4 * f * dr
            rad = ih * (0.15 + 0.3 * y0)
            xs = cx + np.cos(ang) * rad * 1.3
            ys = cy + np.sin(ang) * rad * 0.45
            depth = np.sin(ang)
            sc = S * (0.75 + 0.35 * depth)
            al = np.ones(n)
            vis = np.ones(n, bool)
            order = np.argsort(depth)
        else:                                          # падают сверху
            sc = S * (0.5 + 0.5 * f)
            ys = ((y0 + travel * 0.06 * f) % 1.3 - 0.15) * ih
            xs = x0 * iw + np.sin(t * 0.7 * f + ph) * iw * 0.02
            al = np.ones(n)
            vis = np.ones(n, bool)
            order = np.argsort(sc)
        order = order[vis[order]]
        pos = np.stack([xs, ys], -1)
        self._draw_bone_set(b, tid[order], pos[order], rot[order], sc[order], al[order],
                            ang3[order], lens[order], role_cols, p, ih)

    # ------------------------------------------------------------ осадки
    def _weather(self, b, c):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        kind = p["wx_type"]
        n = int(p["wx_count"])
        key = ("wx", c["seed"], n)
        if key not in self.cache:
            r = np.random.default_rng([c["seed"], 404, n])
            self.cache[key] = (r.random(n), r.random(n), r.uniform(0.5, 1.5, n), r.uniform(0, 6.28, n),
                               r.random(n))
        x0, y0, f, ph, sz = self.cache[key]
        travel = float(p["wx_speed"]) * t + float(p["wx_react"]) * a["cum_bass"] * 0.6
        wind = float(p["wx_wind"])
        size = float(p["wx_size"]) * ih / 270
        col = C.hex2rgb(p["wx_color"])
        if kind == "Дождь":
            y = ((y0 + travel * 0.9 * f) % 1.2 - 0.1) * ih
            x = ((x0 + wind * travel * 0.25 * f) % 1.2 - 0.1) * iw
            ln = ih * 0.05 * f * float(p["wx_size"])
            d = np.array([wind * 0.28, 1.0])
            d = d / np.linalg.norm(d)
            cols = np.concatenate([np.repeat(np.array(col)[None], n, 0), (0.35 + 0.35 * sz)[:, None]], 1)
            b.segs(x, y, x - d[0] * ln, y - d[1] * ln, max(1.0, size * 0.8), cols)
            return
        if kind == "Искры":
            y = (1.05 - (y0 + travel * 0.14 * f) % 1.15) * ih
            x = ((x0 + wind * travel * 0.04 * f) % 1.1 - 0.05) * iw + np.sin(t * 2.0 * f + ph) * iw * 0.01
            fl = np.array([hash01(c["seed"], 13, i, int(t * 12)) for i in range(n)]) if n <= 400 else                 np.random.default_rng([c["seed"], int(t * 12)]).random(n)
            br = 0.4 + 0.6 * fl
            s_ = np.maximum(1.0, size * (0.6 + sz))
            cols = np.concatenate([np.clip(np.array(col)[None] * br[:, None] * 1.1, 0, 1), np.ones((n, 1))], 1)
            b.segs(x, y, x, y + s_ * 3, s_ * 0.8, cols * np.array([1, 1, 1, 0.45]))
            b.rects(x - s_ / 2, y - s_ / 2, x + s_ / 2, y + s_ / 2, cols)
            return
        fall = 0.07 if kind == "Снег" else 0.035
        y = ((y0 + travel * fall * f) % 1.1 - 0.05) * ih
        sway = 0.012 if kind == "Снег" else 0.025
        x = ((x0 + wind * travel * 0.05 * f) % 1.1 - 0.05) * iw + np.sin(t * 1.2 * f + ph) * iw * sway
        if kind == "Снег":
            s_ = np.maximum(1.0, size * (0.8 + 1.4 * sz))
            cols = np.concatenate([np.repeat(np.array(col)[None], n, 0), (0.55 + 0.45 * sz)[:, None]], 1)
            b.rects(x - s_ / 2, y - s_ / 2, x + s_ / 2, y + s_ / 2, cols)
            return
        # пепел — вращающиеся хлопья разной яркости
        s_ = np.maximum(1.0, size * (1.0 + 2.0 * sz))
        ang = t * (0.8 + f) + ph
        ca, sa = np.cos(ang), np.sin(ang)
        hx, hy = s_ / 2, s_ * 0.3
        q = np.stack([np.stack([x + ca * hx - sa * hy, y + sa * hx + ca * hy], -1),
                      np.stack([x - ca * hx - sa * hy, y - sa * hx + ca * hy], -1),
                      np.stack([x - ca * hx + sa * hy, y - sa * hx - ca * hy], -1),
                      np.stack([x + ca * hx + sa * hy, y + sa * hx - ca * hy], -1)], 1)
        br = 0.45 + 0.55 * sz
        cols = np.concatenate([np.clip(np.array(col)[None] * br[:, None], 0, 1), np.full((n, 1), 0.85)], 1)
        b.quads(q, cols)

    # ------------------------------------------------------------ бегущая строка
    def _ticker(self, c, res):
        p, iw, ih, t = c["p"], c["iw"], c["ih"], c["t"]
        size = float(p["tick_size"]) * ih
        text = str(p["tick_text"]).strip()
        key = (text, int(size), p["tick_color"], p["tick_bg"], bool(p["tick_box"]), p["font_path"])
        ent = self.cache.get("ticker")
        if ent is None or ent[0] != key:
            if ent is not None:
                ent[1].release()
            font = self._font(p["font_path"], size)
            tmp = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
            bb = tmp.textbbox((0, 0), text + "      ", font=font)
            tw = max(8, int(tmp.textlength(text + "      ", font=font)))
            th = max(6, int(size * 1.7))
            bgc = C.rgb_i(C.hex2rgb(p["tick_bg"])) + ((255,) if p["tick_box"] else (0,))
            img = Image.new("RGBA", (tw, th), bgc)
            d = ImageDraw.Draw(img)
            d.fontmode = "1"
            ty = (th - (bb[3] - bb[1])) / 2 - bb[1]
            if not p["tick_box"]:
                sh = max(1, int(ih / 270))
                d.text((sh, ty + sh), text, font=font, fill=(0, 0, 0, 255))
            d.text((0, ty), text, font=font, fill=C.rgb_i(C.hex2rgb(p["tick_color"])) + (255,))
            tex = self.ctx.texture((tw, th), 4, img.tobytes())
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            ent = (key, tex)
            self.cache["ticker"] = ent
        tex = ent[1]
        tw, th = tex.size
        y0 = int(round(float(p["tick_y"]) * ih - th / 2))
        shift = (t * float(p["tick_speed"]) * ih * 0.35) % tw
        x = -shift
        while x < iw:
            xi = int(round(x))
            self._draw_tex(tex, xi, y0, xi + tw, y0 + th, res)
            x += tw

    # ============================================================ СЦЕНЫ И ФИГУРЫ
    def _dancer(self, m, s, R, base, pose, dress, skin, hair, gold):
        """Low-poly балерина на пуанте (одна нога в «пассе»), высота ≈ 1.07·s, носок пуанта — в точке base."""
        def fr(p0, p1, r0, r1, sides, col, **kw):
            m.frustum(np.array(p0) * s, np.array(p1) * s, r0 * s, r1 * s, sides, col, R=R, at=base, **kw)

        def bl(ctr, radii, col, **kw):
            m.blob(np.array(ctr) * s, np.array(radii) * s, col, R=R, at=base, **kw)

        # опорная нога на пуанте
        fr((0.035, 0, 0), (0.035, 0.1, 0), 0.016, 0.03, 6, dress)
        fr((0.035, 0.1, 0), (0.035, 0.34, 0), 0.03, 0.044, 6, skin)
        fr((0.035, 0.34, 0), (0.042, 0.58, 0), 0.044, 0.066, 6, skin)
        # нога в «пассе»: колено в сторону, носок у колена опорной ноги
        fr((-0.042, 0.58, 0), (-0.2, 0.45, -0.06), 0.066, 0.044, 6, skin)
        fr((-0.2, 0.45, -0.06), (-0.03, 0.37, -0.02), 0.044, 0.03, 6, skin)
        fr((-0.03, 0.37, -0.02), (0.02, 0.35, -0.01), 0.03, 0.014, 6, dress)
        bl((-0.2, 0.45, -0.06), (0.045, 0.045, 0.045), skin)                          # колено
        bl((0, 0.6, 0), (0.095, 0.06, 0.07), dress)                                    # таз
        # пачка: два слоя с зубчатым краем
        fr((0, 0.635, 0), (0, 0.59, 0), 0.07, 0.33, 16, dress, zig=0.14)
        fr((0, 0.605, 0), (0, 0.565, 0), 0.06, 0.28, 16, dress * 0.88, zig=0.2)
        # корсаж, плечи, шея, голова
        fr((0, 0.62, 0), (0, 0.8, 0), 0.066, 0.096, 8, dress * 0.95)
        bl((0, 0.765, -0.035), (0.09, 0.05, 0.05), dress * 0.95)
        fr((0, 0.8, 0), (0, 0.845, 0), 0.096, 0.072, 8, skin)
        fr((0, 0.84, 0), (0, 0.905, 0), 0.03, 0.028, 6, skin)
        bl((0, 0.965, 0), (0.058, 0.074, 0.064), skin, sub=1)
        bl((0, 0.99, 0.022), (0.061, 0.058, 0.058), hair, sub=1)                      # гладкая причёска
        bl((0, 1.02, 0.06), (0.032, 0.03, 0.03), hair)                                # пучок
        m.box((0, 1.035 * s, -0.04 * s), (0.05 * s, 0.014 * s, 0.01 * s), gold, R=R, at=base)   # диадема
        # руки
        sh_y = 0.825
        if pose == "Руки в стороны":
            arms = {1: ((0.24, 0.79, -0.02), (0.42, 0.82, -0.05)), -1: ((-0.24, 0.79, -0.02), (-0.42, 0.82, -0.05))}
        elif pose == "Одна рука вверх":
            arms = {1: ((0.2, 0.99, -0.03), (0.07, 1.14, -0.04)), -1: ((-0.24, 0.79, -0.02), (-0.42, 0.82, -0.05))}
        else:
            arms = {1: ((0.2, 0.99, -0.03), (0.07, 1.14, -0.04)), -1: ((-0.2, 0.99, -0.03), (-0.07, 1.14, -0.04))}
        for sx, (elbow, wrist) in arms.items():
            sh = (sx * 0.095, sh_y, 0)
            bl(sh, (0.036, 0.034, 0.036), skin)
            fr(sh, elbow, 0.031, 0.024, 6, skin)
            bl(elbow, (0.024, 0.024, 0.024), skin)
            fr(elbow, wrist, 0.024, 0.016, 6, skin)
            bl(wrist, (0.018, 0.03, 0.014), skin)

    def _music_box(self, b, c):
        """Балерина из музыкальной шкатулки: крупная, на вращающемся круглом подиуме (или в шкатулке)."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        br = float(p["mb_broken"])
        spd = float(p["mb_speed"]) * 1.3
        sd = c["seed"]
        tt = t
        if br > 0:                                        # сломанный завод: замирает, дёргается
            q = math.floor(t * 5)
            if hash01(sd, 501, q) < br * 0.5:
                tt = q / 5.0
            th = spd * (tt + br * 0.6 * math.sin(tt * 1.1))
            if hash01(sd, 503, q) < br * 0.3:
                th += br * 0.35 * math.sin(t * 13)
        else:
            th = spd * t
        bounce = float(p["mb_bounce"]) * 0.05 * a["kick"]
        box_c = np.array(C.hex2rgb(p["mb_box_color"]))
        vel = np.array(C.hex2rgb(p["mb_velvet"]))
        gold = np.array(C.hex2rgb(p["mb_gold"]))
        dress = np.array(C.hex2rgb(p["mb_dancer"]))
        skin = np.array([0.96, 0.84, 0.76])
        hair = np.array([0.22, 0.13, 0.08])
        pose = p.get("mb_pose", "Руки над головой")
        podium = str(p.get("mb_base", "Круглый подиум")).startswith("Круглый")
        m = Mesh3D()
        R = rot_y(th)
        if br > 0:
            R = rot_z(br * 0.06 * math.sin(t * 2.3)) @ R
        cam_amt = float(p["mb_cam"])
        yaw = cam_amt * 0.28 * math.sin(t * 0.2)
        if podium:
            # круглый подиум в два яруса, золотые кольца и заклёпки; вращается вместе с балериной
            at0 = np.zeros(3)
            m.frustum((0, 0, 0), (0, 0.09, 0), 0.6, 0.57, 24, box_c, caps=False, R=R, at=at0)
            m.frustum((0, 0.09, 0), (0, 0.112, 0), 0.585, 0.585, 24, gold, caps=False, R=R, at=at0)
            ang = 2 * np.pi * np.arange(24) / 24                                # золотая «ступенька» между ярусами
            ro = np.stack([np.cos(ang) * 0.585, np.full(24, 0.112), np.sin(ang) * 0.585], -1) @ R.T
            ri = np.stack([np.cos(ang) * 0.46, np.full(24, 0.112), np.sin(ang) * 0.46], -1) @ R.T
            for i in range(24):
                j = (i + 1) % 24
                m.quad(ro[i], ro[j], ri[j], ri[i], gold, (0, -1.0, 0))
            m.frustum((0, 0.112, 0), (0, 0.2, 0), 0.46, 0.44, 24, box_c * 1.15, caps=False, R=R, at=at0)
            m.frustum((0, 0.2, 0), (0, 0.206, 0), 0.44, 0.44, 24, vel, R=R, at=at0)
            m.frustum((0, 0.195, 0), (0, 0.215, 0), 0.452, 0.452, 24, gold, caps=False, R=R, at=at0)
            for k in range(12):
                ang = 2 * np.pi * k / 12
                m.box((0.6 * math.cos(ang), 0.045, 0.6 * math.sin(ang)), (0.05, 0.05, 0.05), gold, R=R, at=at0)
            ang = np.arange(10) * np.pi / 5                                     # тень под ногой
            ring = np.stack([np.cos(ang) * 0.11, np.full(10, 0.207), np.sin(ang) * 0.11], -1) @ R.T
            ctr = np.array([0, 0.207, 0])
            for i in range(10):
                m.tri(ctr, ring[i], ring[(i + 1) % 10], vel * 0.45, (0, -1.0, 0), unlit=True, bias=0.05)
            s = 1.0
            base = np.array([0, 0.207 + bounce, 0])
            tgt = np.array([0, 0.66, 0])
            pos = np.array([math.sin(yaw) * 3.0, 0.82 + 0.08 * cam_amt * math.sin(t * 0.13), -math.cos(yaw) * 3.0])
            F = ih * float(p["mb_size"]) * 2.2
            top_y, rim = 0.21, 0.44
        else:
            # шкатулка: стенки, бархат сверху, золотые кромки, ножки, замочек, заводной ключ
            m.box((0, 0.21, 0), (1.6, 0.42, 1.05), box_c, top_col=vel)
            for x, z, sx, sz in ((0, -0.525, 1.64, 0.04), (0, 0.525, 1.64, 0.04), (-0.8, 0, 0.04, 1.09),
                                 (0.8, 0, 0.04, 1.09)):
                m.box((x, 0.43, z), (sx, 0.03, sz), gold)
            for x in (-0.7, 0.7):
                for z in (-0.42, 0.42):
                    m.box((x, -0.03, z), (0.12, 0.06, 0.12), gold)
            m.box((0, 0.24, -0.53), (0.09, 0.12, 0.02), gold)
            m.frustum((0.8, 0.2, 0), (0.92, 0.2, 0), 0.025, 0.025, 6, gold)
            m.box((0, 0, 0), (0.03, 0.2, 0.05), gold, R=rot_x(th * 0.5), at=(0.95, 0.2, 0))
            if p["mb_lid"]:
                phi = math.radians(103 + br * 4 * math.sin(t * 21) * a["kick"])
                Rl = rot_x(phi)
                hinge = (0, 0.43, 0.525)
                m.box((0, 0.04, -0.525), (1.6, 0.08, 1.05), box_c, R=Rl, at=hinge)
                mir = np.array([[-0.62, -0.004, -0.95], [0.62, -0.004, -0.95], [0.62, -0.004, -0.12],
                                [-0.62, -0.004, -0.12]]) @ Rl.T + np.array(hinge)
                anc = np.array([0, 0.06, -0.525]) @ Rl.T + np.array(hinge)
                glint = 0.55 + 0.1 * a["vol"]
                m.quad(mir[0], mir[1], mir[2], mir[3], np.array([0.62, 0.68, 0.76]) * glint * 1.3, anc,
                       unlit=True, bias=0.15)
                for k in (0.25, 0.42):
                    g0 = mir[0] + (mir[1] - mir[0]) * k
                    g1 = g0 + (mir[1] - mir[0]) * 0.06
                    g3 = mir[3] + (mir[2] - mir[3]) * (k + 0.12)
                    g2 = g3 + (mir[2] - mir[3]) * 0.06
                    m.quad(g0, g1, g2, g3, np.array([0.95, 0.97, 1.0]), anc, unlit=True, bias=0.3)
            m.frustum((0, 0.43, -0.05), (0, 0.5, -0.05), 0.08, 0.06, 8, gold, R=R, at=(0, 0, 0))
            s = 0.62
            base = np.array([0, 0.5 + bounce, -0.05])
            tgt = np.array([0, 0.55, 0])
            pos = np.array([math.sin(yaw) * 3.2, 1.55 + 0.1 * cam_amt * math.sin(t * 0.13), -math.cos(yaw) * 3.2])
            F = ih * float(p["mb_size"]) * 1.3
            top_y, rim = 0.5, 0.3
        self._dancer(m, s, R, base, pose, dress, skin, hair, gold)
        cam = Camera3D(pos, tgt, F, iw, ih, float(p["mb_x"]) * iw, float(p["mb_y"]) * ih)
        if p.get("mb_spot", True):                       # луч прожектора — за балериной, как дымка
            (lx, ly), (rx, ry) = cam.project(np.array([[-rim, top_y, 0], [rim, top_y, 0]]))[0]
            (ax, ay), = cam.project(np.array([[0, 2.6, 0]]))[0]
            warm = (1.0, 0.95, 0.82)
            b.tris_vc(np.array([[[ax, ay], [lx, ly], [rx, ry]]], np.float32),
                      np.array([[[*warm, 0.2], [*warm, 0.07], [*warm, 0.07]]], np.float32))
        draw_mesh(b, m, cam, light=(-0.45, 0.85, -0.5), ambient=0.32, wire=p["mb_wire"],
                  wire_col=gold * 0.4, lw=max(1.0, ih / 400))

    def _skull(self, b, c):
        """Low-poly череп; на удар щёлкает челюстью, глазницы светятся от баса."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        bone = np.array(C.hex2rgb(p["sk_color"]))
        glow = np.array(C.hex2rgb(p["sk_eyes"]))
        g = float(p["sk_glow"]) * min(1.0, a["bass"] * 1.3)
        dark = np.array([0.05, 0.03, 0.03]) * (1 - g) + glow * g
        m = Mesh3D()

        def cran(V):
            V = V.copy()
            low = V[:, 1] < -0.45
            V[low, 1] = -0.45 + (V[low, 1] + 0.45) * 0.4
            return V

        m.blob((0, 0.12, 0.08), (0.5, 0.5, 0.6), bone, sub=1, deform=cran, seed=3, jitter=0.03)
        m.blob((0, -0.2, -0.25), (0.33, 0.22, 0.26), bone, sub=0, seed=4, jitter=0.05)
        for sx in (-1, 1):
            m.blob((sx * 0.29, -0.1, -0.24), (0.12, 0.09, 0.12), bone, seed=5 + sx)
        back = (0, 0, 2.0)
        for sx in (-1, 1):                                          # глазницы
            ang = np.arange(6) * np.pi / 3 + np.pi / 6
            ctr = np.array([sx * 0.17, -0.02, -0.535])
            ring = ctr + np.stack([np.cos(ang) * 0.13, np.sin(ang) * 0.11, np.zeros(6)], -1)
            for i in range(6):
                m.tri(ctr, ring[i], ring[(i + 1) % 6], dark, back, unlit=True, bias=0.12)
        m.tri((0, -0.1, -0.5), (-0.055, -0.22, -0.48), (0.055, -0.22, -0.48), np.array([0.05, 0.03, 0.03]), back,
              unlit=True, bias=0.12)
        for i in range(6):                                          # верхние зубы
            x = -0.15 + i * 0.06
            m.box((x, -0.36, -0.42 + abs(x) * 0.35), (0.045, 0.08, 0.05), bone * 1.02)
        jaw = float(p["sk_jaw"]) * (0.45 * a["kick"] + 0.04 * math.sin(t * 7) * a["vol"])
        Rj = rot_x(-jaw)
        hinge = np.array([0, -0.33, 0.05])
        m.box((0, -0.15, -0.2), (0.48, 0.1, 0.42), bone, R=Rj, at=hinge)
        m.blob((0, -0.19, -0.38), (0.12, 0.07, 0.07), bone, R=Rj, at=hinge)
        for i in range(6):
            x = -0.15 + i * 0.06
            m.box((x, -0.08, -0.36 + abs(x) * 0.35), (0.045, 0.07, 0.05), bone * 0.98, R=Rj, at=hinge)
        # поворот всего черепа
        yaw = float(p["sk_spin"]) * t * 0.9
        R = rot_y(yaw) @ rot_x(0.12 * math.sin(t * 0.8))
        T = np.array(m.tris, float)
        m.tris = list(T @ R.T)
        m.anch = list(np.array(m.anch, float) @ R.T)
        cam = Camera3D((0, 0.1, -3.2), (0, 0, 0), ih * float(p["sk_size"]) * 2.4, iw, ih,
                       float(p["sk_x"]) * iw, float(p["sk_y"]) * ih)
        draw_mesh(b, m, cam, ambient=0.28, wire=p["sk_wire"], wire_col=bone * 0.3, lw=max(1.0, ih / 420))

    def _bust(self, b, c):
        """Голова-статуя в духе вейпорвейва: мрамор, нос, кудри, бюст на постаменте; срезы-глитч на удар."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        key = ("bust_mesh",)
        marble = np.array(C.hex2rgb(p["bu_color"]))
        if key not in self.cache:
            marble0 = np.array(C.hex2rgb(C.DEFAULTS["bu_color"]))
            def head(V0):
                U = V0 / np.linalg.norm(V0, axis=1, keepdims=True)
                V = V0.copy()
                front = np.clip(-U[:, 2], 0, 1)
                V[:, 0] *= 1 - 0.16 * front                                    # лицо уже затылка
                V[:, 2] += 0.08 * np.clip(U[:, 2], 0, 1)                       # затылок
                return V

            mm = Mesh3D()
            mm.blob((0, 0.6, 0.03), (0.36, 0.46, 0.42), marble0, sub=2, deform=head, seed=11, jitter=0.012)
            inside = (0, 0.58, -0.2)
            T, Pn, L, R = (0, 0.7, -0.38), (0, 0.47, -0.55), (-0.065, 0.45, -0.41), (0.065, 0.45, -0.41)
            mm.tri(T, Pn, L, marble0, inside)                                  # нос-клин
            mm.tri(T, R, Pn, marble0, inside)
            mm.tri(L, Pn, R, marble0, inside)
            mm.box((0, 0.71, -0.37), (0.34, 0.045, 0.07), marble0 * 0.98)      # надбровье
            for sx in (-1, 1):                                                 # глаза (без зрачков, как у статуй)
                ang = np.arange(6) * np.pi / 3
                ctr = np.array([sx * 0.13, 0.62, -0.395])
                ring = ctr + np.stack([np.cos(ang) * 0.065, np.sin(ang) * 0.04, np.zeros(6)], -1)
                for i in range(6):
                    mm.tri(ctr, ring[i], ring[(i + 1) % 6], marble0 * 0.8, inside, bias=0.05)
                mm.blob((sx * 0.355, 0.58, 0.04), (0.04, 0.1, 0.07), marble0 * 0.96, seed=21 + sx)   # уши
            mm.box((0, 0.37, -0.405), (0.14, 0.035, 0.05), marble0 * 0.92)      # губы
            mm.blob((0, 0.27, -0.33), (0.13, 0.08, 0.09), marble0, seed=23)    # подбородок
            rng = np.random.default_rng(12)
            for _ in range(22):                                                # кудри
                th_, ph_ = rng.uniform(0, 2 * np.pi), rng.uniform(0.15, 1.35)
                ctr = (0.36 * math.cos(th_) * math.sin(ph_), 0.6 + 0.46 * math.cos(ph_),
                       0.42 * math.sin(th_) * math.sin(ph_) + 0.05)
                if ctr[2] < -0.05 and ctr[1] < 0.98:
                    continue
                mm.blob(ctr, (0.085, 0.075, 0.08), marble0 * 0.97, seed=int(rng.integers(1000)), jitter=0.12)
            mm.frustum((0, 0.1, 0.02), (0, 0.32, 0.02), 0.17, 0.15, 7, marble0)  # шея

            def chest(V):
                V = V.copy()
                V[V[:, 1] < -0.2, 1] = -0.2
                return V
            mm.blob((0, -0.12, 0.02), (0.62, 0.36, 0.34), marble0, sub=1, deform=chest, seed=13, jitter=0.02)
            mm.box((0, -0.26, 0.02), (0.8, 0.12, 0.5), marble0 * 0.92)              # постамент
            mm.box((0, -0.4, 0.02), (0.62, 0.16, 0.42), marble0 * 0.88)
            self.cache[key] = (np.array(mm.tris, float), np.array(mm.cols, float), np.array(mm.anch, float))
        T0, cols0, A0 = self.cache[key]
        T, A = T0.copy(), A0.copy()
        cols = cols0 * (marble / np.maximum(np.array(C.hex2rgb(C.DEFAULTS["bu_color"])), 1e-3))
        gl = float(p["bu_glitch"]) * a["kick"]
        if gl > 0.05:                                                         # горизонтальные срезы
            rng = np.random.default_rng([c["seed"], 77, a["beat"]])
            bands = np.sort(rng.uniform(-0.45, 1.05, 6))
            yc = T.mean(1)[:, 1]
            for i in range(0, len(bands) - 1, 2):
                sel = (yc > bands[i]) & (yc < bands[i + 1])
                T[sel, :, 0] += rng.uniform(-0.25, 0.25) * gl
        yaw = float(p["bu_spin"]) * t * 0.8
        R = rot_y(yaw)
        m = Mesh3D()
        m.tris = list(T @ R.T)
        m.anch = list(A @ R.T)
        m.cols = list(cols)
        m.flat = [False] * len(m.tris)
        cam = Camera3D((0, 0.35, -3.3), (0, 0.25, 0), ih * float(p["bu_size"]) * 2.2, iw, ih,
                       float(p["bu_x"]) * iw, float(p["bu_y"]) * ih)
        draw_mesh(b, m, cam, light=(-0.6, 0.6, -0.5), ambient=0.3, wire=p["bu_wire"], wire_col=marble * 0.35,
                  lw=max(1.0, ih / 420))

    def _silhouette(self, b, c):
        """Тёмная вытянутая фигура: мелькает на ударах, стоит вдали или приближается."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        sd, fi = c["seed"], c["fi"]
        mode = p["sil_mode"]
        S = float(p["sil_size"]) * ih
        shows = []                                              # (x низа, y низа, высота, помехи)
        if mode.startswith("Мелькает"):
            ot = c["feat"].onset_times
            for k in range(max(0, a["beat"] - 3), a["beat"]):
                age = t - ot[k]
                if 0 <= age < 0.16 and hash01(sd, 801, k) < float(p["sil_chance"]):
                    shows.append((iw * (0.12 + 0.76 * hash01(sd, 803, k)), ih * (0.88 + 0.08 * hash01(sd, 805, k)),
                                  S * (0.6 + 0.7 * hash01(sd, 807, k)), 1.0))
        else:
            clip0 = float(p["clip_start"])
            u = min(1.0, max(0.0, (t - clip0) / max(0.1, float(p["clip_len"]))))
            if mode.startswith("Приближается"):
                h, yb, gl = S * (0.28 + 1.5 * u * u), ih * (0.8 + 0.3 * u * u), 0.3 + 0.7 * u
            else:
                h, yb, gl = S * 0.45, ih * 0.8, 0.3
            if hash01(sd, 811, fi) > 0.06 + 0.1 * a["kick"]:    # иногда пропадает на кадр
                sway = math.sin(t * 0.7) * iw * 0.004
                shows.append((float(p["sil_x"]) * iw + sway, yb, h, gl))
        col = rgba(C.hex2rgb(p["sil_color"]))
        for x0, y0, h, gl in shows:
            polys = []
            ang = np.arange(12) * np.pi / 6
            polys.append(np.stack([0.07 * np.cos(ang), 0.905 + 0.09 * np.sin(ang)], -1))                 # голова
            polys.append(np.array([[-0.028, 0.8], [0.028, 0.8], [0.03, 0.84], [-0.03, 0.84]]))          # шея
            polys.append(np.array([[-0.17, 0.78], [0.17, 0.78], [0.12, 0.44], [-0.12, 0.44]]))          # туловище
            for sx in (-1, 1):
                polys.append(np.array([[sx * 0.15, 0.77], [sx * 0.19, 0.76], [sx * 0.24, 0.27], [sx * 0.2, 0.27]]))
                for f in (-0.015, 0.0, 0.015):                                                       # пальцы
                    polys.append(np.array([[sx * 0.22 + f - 0.004, 0.27], [sx * 0.22 + f + 0.004, 0.27],
                                           [sx * 0.225 + f * 1.4 + 0.003, 0.19], [sx * 0.225 + f * 1.4 - 0.003, 0.19]]))
                polys.append(np.array([[sx * 0.02, 0.45], [sx * 0.11, 0.45], [sx * 0.08, 0.0], [sx * 0.04, 0.0]]))
            rng = np.random.default_rng([sd, 821, fi])
            cuts = np.sort(rng.uniform(0, 1, 4))
            shifts = (rng.random(3) - 0.5) * 0.25 * gl * float(p["sil_glitch"])
            for poly in polys:
                q = poly.copy()
                for i in range(0, 3):
                    if i % 2 == 0:
                        sel = (q[:, 1] > cuts[i]) & (q[:, 1] < cuts[i + 1])
                        q[sel, 0] += shifts[i]
                xs = x0 + q[:, 0] * h
                ys = y0 - q[:, 1] * h
                pts = np.stack([xs, ys], -1)
                ctr = pts.mean(0)
                b.fan(ctr[0], ctr[1], pts, col, col)
            if p["sil_eyes"]:
                for sx in (-1, 1):
                    ex, ey = x0 + sx * 0.026 * h, y0 - 0.915 * h
                    s_ = max(1.0, 0.012 * h)
                    b.rects(ex - s_, ey - s_ * 0.6, ex + s_, ey + s_ * 0.6, rgba((1, 1, 1)))

    def _cctv(self, c, res):
        """Интерфейс камеры наблюдения: название, дата и бегущее время, REC, уголки, перекрестье."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        try:
            hh, mm_, ss = (int(x) for x in str(p["cctv_time"]).split(":"))
        except ValueError:
            hh, mm_, ss = 3, 14, 7
        el = int(max(0.0, t - float(p["clip_start"])))
        tot = hh * 3600 + mm_ * 60 + ss + el
        clock = "%02d:%02d:%02d" % ((tot // 3600) % 24, (tot // 60) % 60, tot % 60)
        rec = int(t * 1.6) % 2 == 0
        motion = bool(p["cctv_motion"]) and a["kick"] > 0.5 and int(t * 6) % 2 == 0
        name, date, fpath = str(p["cctv_name"]), str(p["cctv_date"]), p["font_path"]
        key = ("cctv", clock, rec, motion, name, date, fpath)

        def paint(d):
            s = ih / 270
            font = self._font(fpath, 12 * s)
            big = self._font(fpath, 15 * s)
            m = int(14 * s)
            sh = max(1, int(s))
            white = (235, 235, 235, 255)

            def txt(x, y, text, anchor="la", f=font, fill=white):
                d.text((x + sh, y + sh), text, font=f, fill=(0, 0, 0, 255), anchor=anchor)
                d.text((x, y), text, font=f, fill=fill, anchor=anchor)

            L = int(18 * s)
            w2 = max(1, int(1.5 * s))
            for cx, cy, dx, dy in ((m, m, 1, 1), (iw - m, m, -1, 1), (m, ih - m, 1, -1), (iw - m, ih - m, -1, -1)):
                d.line([(cx, cy), (cx + dx * L, cy)], fill=white, width=w2)
                d.line([(cx, cy), (cx, cy + dy * L)], fill=white, width=w2)
            cx, cy = iw / 2, ih / 2
            d.line([(cx - 8 * s, cy), (cx + 8 * s, cy)], fill=white, width=w2)
            d.line([(cx, cy - 8 * s), (cx, cy + 8 * s)], fill=white, width=w2)
            txt(m + 6 * s, m + 4 * s, name)
            txt(iw - m - 6 * s, m + 4 * s, date + "  " + clock, "ra")
            if rec:
                r = 4 * s
                d.ellipse([m + 6 * s, ih - m - 14 * s, m + 6 * s + 2 * r, ih - m - 14 * s + 2 * r], fill=(225, 25, 25, 255))
            txt(m + 18 * s, ih - m - 4 * s, "REC", "ld")
            txt(iw - m - 6 * s, ih - m - 4 * s, "1/4  ИК ВКЛ", "rd")
            if motion:
                txt(iw / 2, ih - m - 4 * s, "ДВИЖЕНИЕ ОБНАРУЖЕНО", "md", big, (255, 60, 60, 255))

        tex = self._layer("cctv", key, iw, ih, paint)
        self._draw_tex(tex, 0, 0, iw, ih, res)

    def _slate(self, c, res):
        """Заставка эфира на весь кадр: экстренное оповещение / технические неполадки / пожалуйста, подождите."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        kind = p["slate_kind"]
        defaults = {
            "Экстренное оповещение": ("ЭКСТРЕННОЕ ОПОВЕЩЕНИЕ",
                                      "НЕ ВЫХОДИТЕ ИЗ ДОМА|ЗАКРОЙТЕ ОКНА И ДВЕРИ|НЕ СМОТРИТЕ НА НЕБО"),
            "Технические неполадки": ("ТЕХНИЧЕСКИЕ НЕПОЛАДКИ", "ПРИНОСИМ СВОИ ИЗВИНЕНИЯ|ОСТАВАЙТЕСЬ С НАМИ"),
            "Пожалуйста, подождите": ("ПОЖАЛУЙСТА, ПОДОЖДИТЕ", "ВЕЩАНИЕ СКОРО ВОЗОБНОВИТСЯ"),
        }
        title = str(p["slate_title"]).strip() or defaults.get(kind, ("", ""))[0]
        body = str(p["slate_text"]).strip() or defaults.get(kind, ("", ""))[1]
        blink = bool(p["slate_blink"]) and int(t * 1.5) % 2 == 1
        acc = C.rgb_i(C.hex2rgb(p["slate_color"]))
        hand = round((t * 0.5) % 1.0, 2) if kind.startswith("Пожалуйста") else 0
        fpath = p["font_path"]
        key = ("slate", kind, title, body, blink, acc, hand, fpath)

        def paint(d):
            s = ih / 270
            f_t = self._font(fpath, 20 * s)
            f_b = self._font(fpath, 13 * s)
            lines = body.split("|")
            white = (240, 240, 240, 255)
            if kind == "Экстренное оповещение":
                d.rectangle([0, 0, iw, ih], fill=(6, 6, 10, 255))
                d.rectangle([0, int(28 * s), iw, int(74 * s)], fill=acc + (255,))
                if not blink:
                    d.text((iw / 2, 51 * s), title, font=f_t, fill=white, anchor="mm")
                for sx in (int(30 * s), iw - int(30 * s)):            # знаки «!»
                    tri = [(sx, 36 * s), (sx - 17 * s, 66 * s), (sx + 17 * s, 66 * s)]
                    d.polygon(tri, fill=(255, 220, 0, 255) if not blink else (60, 60, 60, 255))
                    d.text((sx, 57 * s), "!", font=f_t, fill=(0, 0, 0, 255), anchor="mm")
                y = ih * 0.45
                for ln in lines:
                    d.text((iw / 2, y), ln, font=f_b, fill=white, anchor="mm")
                    y += 20 * s
                d.rectangle([0, ih - int(36 * s), iw, ih], fill=acc + (255,))
                d.text((iw / 2, ih - 18 * s), "ЭТО НЕ УЧЕБНАЯ ТРЕВОГА", font=f_b, fill=white, anchor="mm")
            elif kind == "Технические неполадки":
                top = ["c0c0c0", "c0c000", "00c0c0", "00c000", "c000c0", "c00000", "0000c0"]
                for i, hx in enumerate(top):
                    d.rectangle([iw * i / 7, 0, iw * (i + 1) / 7, ih], fill=C.rgb_i(C.hex2rgb(hx)) + (255,))
                bw, bh = iw * 0.7, ih * 0.34
                d.rectangle([(iw - bw) / 2, (ih - bh) / 2, (iw + bw) / 2, (ih + bh) / 2], fill=(10, 10, 10, 255),
                            outline=white, width=max(1, int(2 * s)))
                if not blink:
                    d.text((iw / 2, ih / 2 - 18 * s), title, font=f_t, fill=white, anchor="mm")
                y = ih / 2 + 8 * s
                for ln in lines:
                    d.text((iw / 2, y), ln, font=f_b, fill=(220, 220, 220, 255), anchor="mm")
                    y += 16 * s
            else:
                d.rectangle([0, 0, iw, ih], fill=(20, 48, 170, 255))
                cx, cy, r = iw / 2, ih * 0.38, 34 * s
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=white, width=max(1, int(3 * s)))
                ang = hand * 2 * math.pi - math.pi / 2
                d.line([(cx, cy), (cx + math.cos(ang) * r * 0.8, cy + math.sin(ang) * r * 0.8)], fill=white,
                       width=max(1, int(3 * s)))
                d.line([(cx, cy), (cx + r * 0.45, cy)], fill=white, width=max(1, int(3 * s)))
                if not blink:
                    d.text((iw / 2, ih * 0.66), title, font=f_t, fill=white, anchor="mm")
                y = ih * 0.66 + 24 * s
                for ln in lines:
                    d.text((iw / 2, y), ln, font=f_b, fill=(210, 220, 255, 255), anchor="mm")
                    y += 16 * s

        tex = self._layer("slate", key, iw, ih, paint)
        self._draw_tex(tex, 0, 0, iw, ih, res)

    def _sea(self, b, c):
        """Low-poly море: грани-волны, бегущие навстречу; ниже горизонта — цвет глубины, гребни светлее."""
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        react = float(p["bg_react"])
        travel = float(p["bg_speed"]) * t + react * a["cum_bass"] * 0.5
        c2 = C.hex2rgb(p["bg_color2"])
        hy = ih * float(p["horizon"])
        s1, s2 = np.array(C.hex2rgb(p["sea_color1"])), np.array(C.hex2rgb(p["sea_color2"]))
        NX, NZ = 32, 26
        xs = np.linspace(-24, 24, NX + 1)
        tr = travel * 2.0
        base = math.floor(tr)
        zw = base + np.arange(NZ + 1, dtype=float)
        zv = zw - tr + 1.0
        X, ZW = np.meshgrid(xs, zw)
        amp = 0.35 * float(p["sea_wave"]) * (1 + 0.8 * react * a["bass"])
        T = t * 1.2
        Hh = amp * (np.sin(0.55 * X + 1.1 * T) + 0.6 * np.sin(0.8 * ZW - 1.3 * T + 0.3 * X)
                    + 0.35 * np.sin(1.7 * X + 2.1 * ZW + 2.0 * T))
        Z = np.broadcast_to(zv[:, None], X.shape)
        f = ih * 1.0
        SX = iw / 2 + f * X / Z
        SY = hy - f * (Hh - 1.6) / Z
        P3 = np.stack([X, Hh, Z], -1)
        key = ("terr_idx", NX, NZ)
        if key not in self.cache:
            tris = []
            for iz in range(NZ - 1, -1, -1):
                for ix in range(NX):
                    tris.append(((iz, ix), (iz, ix + 1), (iz + 1, ix)))
                    tris.append(((iz, ix + 1), (iz + 1, ix + 1), (iz + 1, ix)))
            self.cache[key] = (np.array([[q[0] for q in tt] for tt in tris]),
                               np.array([[q[1] for q in tt] for tt in tris]))
        tz, tx = self.cache[key]
        V = P3[tz, tx]
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        n *= np.where(n[:, 1:2] < 0, -1, 1)
        sun = np.array([0.0, 0.45, 1.0])
        sun /= np.linalg.norm(sun)
        spec = np.clip(n @ sun, 0, 1) ** 6
        hg = np.clip(V[:, :, 1].mean(1) / max(1e-6, amp * 1.9) * 0.5 + 0.5, 0, 1)[:, None]
        col = s1 * (1 - hg) + s2 * hg
        col = col * (0.55 + 0.6 * np.clip(n[:, 1], 0, 1))[:, None] + spec[:, None] * np.array(c2) * 0.9
        fz = (np.clip((V[:, :, 2].mean(1) - 2) / (NZ - 2), 0, 1) ** 1.2 * float(p["fog"]))[:, None]
        col = np.clip(col * (1 - fz) + np.array(c2) * fz, 0, 1)
        PX, PY = SX[tz, tx], SY[tz, tx]
        vis = ~((PX.max(1) < 0) | (PX.min(1) > iw) | (PY.min(1) > ih) | (PY.max(1) < 0))
        xy = np.stack([PX[vis], PY[vis]], -1).astype(np.float32)
        if len(xy):
            b.tris(xy, np.concatenate([col[vis], np.ones((vis.sum(), 1))], 1).astype(np.float32))

    def _logo(self, c, res):
        p, a, iw, ih = c["p"], c["a"], c["iw"], c["ih"]
        tex = self._logo_tex(p["logo_path"])
        if tex is None:
            return
        lw_, lh_ = tex.size
        h = float(p["logo_size"]) * ih * (1 + 0.25 * float(p["logo_pulse"]) * a["kick"])
        w = h * lw_ / max(1, lh_)
        if w > iw * 1.5:
            w, h = iw * 1.5, iw * 1.5 * lh_ / lw_
        sh = float(p["logo_shake"]) * a["kick"] * ih * 0.04
        dx, dy = c["rng"].uniform(-sh, sh), c["rng"].uniform(-sh, sh)
        x = int(float(p["logo_x"]) * iw - w / 2 + dx)
        y = int(float(p["logo_y"]) * ih - h / 2 + dy)
        self._draw_tex(tex, x, y, x + int(w), y + int(h), res)

    def _draw_tex_quads(self, tex, quads, res, alpha=1.0, uv=None, cmul=1.0):
        """Рисует текстуру в нескольких (повёрнутых) четырёхугольниках за один вызов.
        quads: (N,4,2) — углы: верх-лево, верх-право, низ-право, низ-лево (пиксели)."""
        q = np.asarray(quads, np.float32)
        if len(q) == 0:
            return
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32) if uv is None else np.asarray(uv, np.float32)
        idx = [0, 1, 3, 1, 2, 3]
        v = np.concatenate([q[:, idx, :], np.broadcast_to(uv[idx], (len(q), 6, 2))], -1).reshape(-1, 4)
        data = np.ascontiguousarray(v, np.float32).tobytes()
        if len(data) > self.tex_vbo.size:
            self.tex_vbo.orphan(len(data) * 2)
        self.tex_vbo.write(data)
        tex.use(0)
        self._set(self.p_tex, res=res, tex=0, amul=float(alpha), cmul=float(cmul))
        self.tex_vao.render(moderngl.TRIANGLES, vertices=len(v))

    def _text_tile(self, i, lines, size, col, stroke_px, stroke_col, box, box_col, align, fpath, ih):
        """Плитка с текстом (все строки, обводка, плашка). Перерисовывается только при изменениях."""
        key = (tuple(lines), int(size), C.rgb_i(col), stroke_px, stroke_col, box, box_col, align, fpath)
        ent = self.cache.get(("tlayer", i))
        if ent is not None and ent[0] == key:
            return ent[1]
        font = self._font(fpath, size)
        tmp = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
        boxes = [tmp.textbbox((0, 0), ln if ln else " ", font=font, stroke_width=stroke_px) for ln in lines]
        widths = [bb[2] - bb[0] for bb in boxes]
        lh = max(bb[3] - bb[1] for bb in boxes) * 1.25
        mw = max(widths)
        shadow = max(1, int(ih / 270)) if (stroke_px == 0 and not box) else 0
        pad = (lh * 0.35 if box else 0) + 2 + shadow
        W = int(mw + 2 * pad) + 2
        H = int(lh * len(lines) - lh * 0.25 + 2 * pad) + 2
        img = Image.new("RGBA", (W, H), (C.rgb_i(C.hex2rgb(box_col)) + (255,)) if box else (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.fontmode = "1"
        fill = C.rgb_i(col) + (255,)
        sfill = C.rgb_i(C.hex2rgb(stroke_col)) + (255,)
        for k, (ln, bb, w) in enumerate(zip(lines, boxes, widths)):
            if align == "По левому краю":
                x = pad
            elif align == "По правому краю":
                x = pad + mw - w
            else:
                x = pad + (mw - w) / 2
            x -= bb[0]
            y = pad + k * lh - bb[1]
            if shadow:
                d.text((x + shadow, y + shadow), ln, font=font, fill=(0, 0, 0, 255))
            d.text((x, y), ln, font=font, fill=fill, stroke_width=stroke_px, stroke_fill=sfill)
        tex = self.ctx.texture((W, H), 4, img.tobytes())
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        if ent is not None:
            ent[1].release()
        self.cache[("tlayer", i)] = (key, tex)
        return tex

    def _text_layer(self, c, res, i):
        p, a, iw, ih, t = c["p"], c["a"], c["iw"], c["ih"], c["t"]
        rng = c["rng"]
        P = lambda name: p.get(C.TK(i, name), C.DEFAULTS.get(C.TK(i, name)))   # noqa: E731
        lines = str(P("value")).split("|")
        tw_ = float(P("typewriter"))
        if tw_ > 0:
            shown = int(max(0.0, t - float(p["clip_start"])) * tw_)
            out, left = [], shown
            for ln in lines:
                out.append(ln[:max(0, left)])
                left -= len(ln)
            lines = out
        if not any(ln.strip() for ln in lines):
            return
        gl = float(P("glitch"))
        if gl > 0 and a["kick"] > 0.25:
            junk = "#@%&$?!/\\<>*+=ЖЩЪЫЭЮЯ0123456789"
            prob = gl * a["kick"] * 0.6
            lines = ["".join(junk[rng.integers(len(junk))] if (ch != " " and rng.random() < prob) else ch
                             for ch in ln) for ln in lines]
        col = C.hex2rgb(P("color"))
        fl = float(P("flicker"))
        if fl > 0 and rng.random() < fl * 0.45:
            col = tuple(v * 0.35 for v in col)
        size = float(P("size")) * ih
        stroke = int(P("stroke"))
        stroke_px = max(1, int(round(stroke * ih / 360))) if stroke > 0 else 0
        align = P("align")
        tex = self._text_tile(i, lines, size, col, stroke_px, P("stroke_color"), bool(P("box")),
                              P("box_color"), align, P("font") or p.get("font_path", ""), ih)
        tw, th = tex.size
        shk = float(P("shake")) * a["kick"] * ih * 0.025
        sx, sy = rng.uniform(-shk, shk), rng.uniform(-shk, shk)
        ax, ay = float(P("x")) * iw + sx, float(P("y")) * ih + sy
        ang = math.radians(float(P("angle")))
        u = np.array([math.cos(ang), math.sin(ang)])            # вдоль текста
        n = np.array([-math.sin(ang), math.cos(ang)])           # поперёк (вниз)
        motion = P("motion")
        speed = float(P("speed"))
        dsign = -1.0 if str(P("dir")).startswith("Влево") else 1.0
        rows = max(1, int(P("rows")))
        alt = bool(P("alt"))
        amp = float(P("amp"))
        gap = float(P("rep_gap")) * size
        L = math.hypot(iw, ih)
        def row_dirs():
            for r in range(rows):
                d = dsign * (-1.0 if (alt and r % 2 == 1) else 1.0)
                yield r, (r - (rows - 1) / 2), d

        frame = c["fi"]
        # --- появление и уход (привязаны к началу и концу фрагмента)
        clip0 = float(p["clip_start"])
        clip1 = clip0 + max(0.1, float(p["clip_len"]))
        intro, outro = str(P("intro")), str(P("outro"))
        stream_in, stream_out = intro.startswith("Втекает"), outro.startswith("Утекает")
        fade_in, fade_out = intro.startswith("Проявляется"), outro.startswith("Гаснет")
        tl = max(0.05, float(P("trans_len")))
        stag = float(P("stagger"))
        t_in0 = clip0 + float(P("in_delay"))
        t_out1 = clip1 - float(P("out_early"))
        is_ribbon = motion in ("Лента по горизонтали", "Лента по вертикали")
        nrows = rows if (is_ribbon or motion.startswith("Маятник")) else 1
        order = str(P("order"))
        mid = (nrows - 1) / 2
        if order.startswith("В обратном"):
            ranks = [nrows - 1 - r for r in range(nrows)]
        elif order.startswith("От центра"):
            ranks = [int(round(abs(r - mid))) for r in range(nrows)]
        elif order.startswith("Вразнобой"):
            ranks = list(np.random.default_rng([c["seed"], 61, i, nrows]).permutation(nrows))
        else:
            ranks = list(range(nrows))
        maxr = max(ranks) if ranks else 0
        corners = np.array([[0, 0], [iw, 0], [iw, ih], [0, ih]], float)

        def extents(axis, origin):
            pr = (corners - origin) @ axis
            return pr.min(), pr.max()

        def fade_state(r):
            """(показывать ли, прозрачность, сдвиг-дрожь) для режима «проявляется / гаснет»."""
            f = 1.0
            ts = t_in0 + ranks[r] * stag
            if fade_in:
                f = min(f, (t - ts) / tl)
            if fade_out:
                te = t_out1 - tl - (maxr - ranks[r]) * stag
                f = min(f, 1.0 - (t - te) / tl)
            if f <= 0:
                return False, 0.0, 0.0
            if f >= 1:
                return True, 1.0, 0.0
            hv = hash01(c["seed"], 67, i, r, frame)
            if hv > f ** 0.6:                      # мерцает, как ловящийся сигнал
                return False, 0.0, 0.0
            jit = (hash01(c["seed"], 71, i, r, frame) - 0.5) * size * 0.8 * (1 - f)
            return True, 0.35 + 0.65 * f, jit

        groups = []                                 # (прозрачность, центры)

        if is_ribbon:
            horiz = motion == "Лента по горизонтали"
            axis, perp = (u, n) if horiz else (n, u)
            along = tw if horiz else th
            spacing = (th if horiz else tw) * float(P("row_gap"))
            per = along + gap
            v = speed * ih * 0.35
            A = np.array([ax, ay])
            e_min, e_max = extents(axis, A)
            span_t = (e_max - e_min + along) / v if v > 0 else 0.0
            for r, ro, d in row_dirs():
                show, alpha, jit = fade_state(r)
                if not show:
                    continue
                off = v * d * t + r * per * 0.37
                k0 = int(math.floor((e_min - along - off) / per))
                k1 = int(math.ceil((e_max + along - off) / per))
                X = np.arange(k0, k1 + 1) * per + off
                keep = np.ones(len(X), bool)
                if v > 0 and (stream_in or stream_out):
                    e_in = (e_max + along / 2) if d < 0 else (e_min - along / 2)
                    t_cross = t + (e_in - X) / (v * d)       # когда копия пересекла край входа
                    if stream_in:
                        keep &= t_cross >= t_in0 + ranks[r] * stag
                    if stream_out:
                        keep &= t_cross <= t_out1 - span_t - (maxr - ranks[r]) * stag
                elif v <= 0 and (stream_in or stream_out):  # лента стоит — просто проявляем
                    keep &= (t >= t_in0 + ranks[r] * stag) and (t <= t_out1 - (maxr - ranks[r]) * stag)
                X = X[keep] + jit
                if len(X):
                    base = A + perp * ro * spacing
                    groups.append((alpha, base[None, :] + X[:, None] * axis[None, :]))
        else:
            items = []                              # (номер ряда, центр, ось сдвига, направление)
            if motion in ("Маятник по горизонтали", "Маятник по вертикали"):
                horiz = motion.endswith("горизонтали")
                reach = amp * max(0.0, ((iw - tw) if horiz else (ih - th)) / 2)
                for r, ro, d in row_dirs():
                    sw = math.sin(2 * math.pi * t * speed * 0.25) * d
                    if horiz:
                        base = np.array([iw / 2, ay]) + n * ro * th * float(P("row_gap"))
                        items.append((r, base + u * reach * sw, u, d))
                    else:
                        base = np.array([ax, ih / 2]) + u * ro * tw * float(P("row_gap"))
                        items.append((r, base + n * reach * sw, n, d))
            elif motion == "Отскок от краёв":
                def tri(x):
                    return 1 - abs((x % 2) - 1)
                fx = tri(t * speed * 0.16 + float(P("x")))
                fy = tri(t * speed * 0.123 + float(P("y")))
                items.append((0, np.array([tw / 2 + fx * max(0, iw - tw), th / 2 + fy * max(0, ih - th)]),
                              u, dsign))
            elif motion == "Блуждание":
                sd = c["seed"] + i * 17
                ox = (C.vnoise2(t * speed * 0.35, 1.3, sd) - 0.5) * 2
                oy = (C.vnoise2(t * speed * 0.35, 7.9, sd + 1) - 0.5) * 2
                items.append((0, np.array([ax + ox * amp * iw * 0.3, ay + oy * amp * ih * 0.3]), u, dsign))
            else:                                   # стоит
                if align == "По левому краю":
                    cx = ax + tw / 2
                elif align == "По правому краю":
                    cx = ax - tw / 2
                else:
                    cx = ax
                items.append((0, np.array([cx, ay]), u, dsign))
            for r, ctr, axis, d in items:
                along = tw if axis is u else th
                if stream_in or stream_out:          # въезд из-за края и уезд за противоположный
                    e_min, e_max = extents(axis, ctr)
                    ts = t_in0 + ranks[r] * stag
                    te = t_out1 - tl - (maxr - ranks[r]) * stag
                    shift = 0.0
                    if stream_in:
                        if t < ts:
                            continue
                        q = min(1.0, (t - ts) / tl)
                        dist = (e_max + along / 2) if d < 0 else (e_min - along / 2)
                        shift += dist * (1 - q) ** 3
                    if stream_out and t > te:
                        q = min(1.0, (t - te) / tl)
                        if q >= 1:
                            continue
                        dist = (e_min - along / 2) if d < 0 else (e_max + along / 2)
                        shift += dist * q ** 3
                    ctr = ctr + axis * shift
                show, alpha, jit = fade_state(r)
                if not show:
                    continue
                groups.append((alpha, (ctr + axis * jit)[None, :]))

        rad = math.hypot(tw, th) / 2
        hu, hn = u * tw / 2, n * th / 2
        for alpha, cs in groups:
            vis = (cs[:, 0] > -rad) & (cs[:, 0] < iw + rad) & (cs[:, 1] > -rad) & (cs[:, 1] < ih + rad)
            cs = cs[vis]
            if not len(cs):
                continue
            quads = np.stack([cs - hu - hn, cs + hu - hn, cs + hu + hn, cs - hu + hn], 1)
            self._draw_tex_quads(tex, np.round(quads), res, alpha)

    def _osd(self, c, res):
        p, iw, ih, t = c["p"], c["iw"], c["ih"], c["t"]
        rec = bool(p["osd_rec"]) and int(t * 1.4) % 2 == 0
        tt = max(0.0, t)
        tc = "SP  %d:%02d:%02d" % (tt // 3600, tt % 3600 // 60, tt % 60) if p["osd_time"] else ""
        corner, date, fpath = str(p["osd_corner"]).strip(), str(p["osd_date"]).strip(), p["font_path"]
        key = (rec, tc, corner, date, fpath)

        def paint(d):
            s = ih / 270
            font = self._font(fpath, 13 * s)
            m = int(12 * s)
            sh = max(1, int(s))
            white = (235, 235, 235, 255)

            def txt(x, y, text, anchor="la"):
                d.text((x + sh, y + sh), text, font=font, fill=(0, 0, 0, 255), anchor=anchor)
                d.text((x, y), text, font=font, fill=white, anchor=anchor)

            if rec:
                r = 4.5 * s
                d.ellipse([m, m + s, m + 2 * r, m + s + 2 * r], fill=(225, 25, 25, 255))
                txt(m + 2 * r + 5 * s, m, "REC")
            if corner:
                txt(iw - m, m, corner, "ra")
            if tc:
                txt(m, ih - m, tc, "ld")
            if date:
                txt(iw - m, ih - m, date, "rd")

        tex = self._layer("osd", key, iw, ih, paint)
        self._draw_tex(tex, 0, 0, iw, ih, res)

    # ============================================================ ЭФФЕКТЫ
    def _color_uniforms(self, c):
        p, a = c["p"], c["a"]
        sat = float(p["saturation"])
        tint = p["tint"]
        if tint == "Ч/Б":
            sat = sat * (1 - float(p["tint_amt"]))
        ang = 2 * np.pi * (float(p["hue_shift"]) + float(p["hue_react"]) * (a["cum_vol"] * 0.3 + a["bass"] * 0.15))
        use_m = sat != 1 or (ang % (2 * np.pi)) != 0
        M = np.eye(3)
        if use_m:
            to_yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
            ca, sa = math.cos(ang), math.sin(ang)
            Mr = np.array([[1, 0, 0], [0, ca * sat, -sa * sat], [0, sa * sat, ca * sat]])
            M = np.linalg.inv(to_yiq) @ Mr @ to_yiq
        tints = {"Зелёный": (0.55, 1.0, 0.6), "Красный": (1.0, 0.35, 0.3), "Сепия": (1.0, 0.82, 0.58),
                 "Синий": (0.5, 0.7, 1.0)}
        fl = float(p["kick_flash"])
        inv = bool(p["kick_invert"]) and a["since"] < 0.09 and a["beat"] % 4 == 1
        self._set(self.p_color, bright=float(p["brightness"]), contrast=float(p["contrast"]),
                  M=tuple(M.T.flatten().tolist()), use_m=int(use_m), tint_on=int(tint in tints),
                  tint_col=tints.get(tint, (1.0, 1.0, 1.0)), tint_amt=float(p["tint_amt"]),
                  flash=fl * a["kick"] ** 2 * 0.6 if fl > 0 else 0.0, invert=int(inv))

    def _pix_uniforms(self, c):
        p, a, iw, ih = c["p"], c["a"], c["iw"], c["ih"]
        blk = np.zeros((12, 4), np.float32)
        bx = np.zeros((12, 2), np.float32)
        nb = 0
        if float(p["glitch"]) > 0 and a["kick"] >= 0.3:
            rng = c["rng"]
            nb = min(12, int(float(p["glitch"]) * a["kick"] * 9) + 1)
            for i in range(nb):
                h = int(rng.integers(max(1, ih // 40), max(2, ih // 6)))
                w = int(rng.integers(max(2, iw // 8), max(3, iw // 2)))
                y = int(rng.integers(0, max(1, ih - h)))
                x = int(rng.integers(0, max(1, iw - w)))
                dx = int(rng.integers(-iw // 6, iw // 6 + 1))
                blk[i] = (x, y, w, h)
                bx[i] = (dx, 1.0 if rng.random() < 0.35 else 0.0)
        pal, dit = p["palette"], p["dither"]
        quant = int(not (pal == "Нет" and dit == "Нет"))
        cols = np.zeros((16, 3), np.float32)
        npal = 0
        if pal in C.PALETTE_HEX:
            lst = [C.hex2rgb(h) for h in C.PALETTE_HEX[pal].split()]
            npal = len(lst)
            cols[:npal] = lst
        dn = {"Bayer 2×2": 2, "Bayer 4×4": 4, "Bayer 8×8": 8}.get(dit, 0)
        damt = float(p["dither_amt"]) * (0.35 if pal != "Нет" else 0.33)
        self._set(self.p_pix, src=0, isz=(iw, ih), nblk=nb, npal=npal, dn=dn, quant=quant, damt=damt)
        self._write(self.p_pix, "blk", blk)
        self._write(self.p_pix, "blkx", bx)
        self._write(self.p_pix, "pal", cols)

    def _screen_uniforms(self, c, W, H, useed):
        p, a, t = c["p"], c["a"], c["t"]
        rng = c["rng"]
        s = H / 1080.0
        ch = float(p["chroma"]) + float(p["chroma_react"]) * a["bass"]
        sh = int(round(W * 0.006 * ch)) if ch > 0 else 0
        bl = float(p["bleed"])
        bk = min(64, max(2, int(W * 0.012 * bl))) if bl > 0 else 0
        drops = np.zeros((24, 4), np.float32)
        dv = np.zeros(24, np.float32)
        nd = 0
        dr = float(p["dropouts"])
        if dr > 0:
            nd = min(24, int(rng.poisson(dr * 7)))
            for i in range(nd):
                yy = int(rng.integers(0, H))
                x0 = int(rng.integers(0, W))
                ln = int(W * rng.uniform(0.02, 0.3))
                hh = max(1, int(rng.integers(1, 3) * s * 2))
                drops[i] = (x0, yy, ln, hh)
                dv[i] = 0.75 + 0.25 * rng.random()
        fk = float(p["flicker"])
        flick = (1 - fk * 0.22 * rng.random() - fk * 0.06 * math.sin(t * 9)) if fk > 0 else 1.0
        gs = max(1, int(round(int(p["grain_size"]) * max(1.0, s * 1.5))))
        self._set(self.p_scr_a, pix=0, isz=self.isize, osz=(W, H), t=t, jit=float(p["jitter"]),
                  trk=float(p["tracking"]), sh=sh, seed=useed)
        self._set(self.p_scr_b, stage=0, osz=(W, H), bl=bl, sc=float(p["scan"]),
                  nl=float(min(int(p["scan_lines"]), H / 3)), gr=float(p["grain"]),
                  vg=float(p["vignette"]), flick=flick, curvek=float(p["curve"]) * 0.22,
                  bk=bk, gs=gs, ndrop=nd, seed=useed)
        self._write(self.p_scr_b, "drop", drops)
        self._write(self.p_scr_b, "dropv", dv)


# ============================================================================
#  РЕНДЕР В MP4 (кадры с GPU → ffmpeg в отдельном потоке)
# ============================================================================
def popen_kw():
    return C._popen_kw()


class VideoJob:
    """Рендер фрагмента. Вызывайте step() — он рисует кадры, пока не выйдет бюджет времени,
    поэтому окно не зависает. Кодирование идёт параллельно в отдельном потоке."""

    def __init__(self, ctx, params, feat, out_path):
        if not C.FFMPEG:
            raise RuntimeError("Не найден ffmpeg. Установите пакет: pip install imageio-ffmpeg")
        self.p = dict(params)
        self.feat = feat
        self.path = out_path
        self.W, self.H = C.parse_res(params["out_res"])
        self.fps = int(params["fps"])
        self.start = max(0.0, float(params["clip_start"]))
        self.dur = max(0.1, float(params["clip_len"]))
        self.n = max(1, int(round(self.dur * self.fps)))
        self.i = 0
        self.r = GPURenderer(ctx)
        self.alpha = is_prores(params)
        self.comps = 4 if self.alpha else 3
        cmd = [C.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba" if self.alpha else "rgb24",
               "-s", f"{self.W}x{self.H}", "-r", str(self.fps), "-i", "-"]
        if bool(params["with_audio"]) and feat.playable and feat.path:
            cmd += ["-ss", f"{self.start:.3f}", "-t", f"{self.dur:.3f}", "-i", feat.path,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest"]
            vol = max(0.0, float(params.get("audio_volume", 100))) / 100.0
            if abs(vol - 1.0) > 1e-3:
                cmd += ["-af", f"volume={vol:.3f}"]
        vf = "vflip"
        cw, chh = C.canvas_res(params["out_res"])
        if (cw, chh) != (self.W, self.H):     # 4:3 внутри 16:9 — полосы по бокам
            if self.alpha:
                padc = "black@0.0"
            elif params.get("transp_on"):
                padc = "0x%02x%02x%02x" % tuple(int(v * 255) for v in key_rgb(params))
            else:
                padc = "black"
            vf += f",pad={cw}:{chh}:{(cw - self.W) // 2}:{(chh - self.H) // 2}:color={padc}"
        if self.alpha:          # MOV ProRes 4444 с настоящей прозрачностью
            cmd += ["-vf", vf, "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                    "-vendor", "apl0", "-alpha_bits", "8", "-t", f"{self.n / self.fps:.3f}", out_path]
        else:
            cmd += ["-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-t", f"{self.n / self.fps:.3f}", out_path]
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=self.log, **popen_kw())
        self.q = queue.Queue(maxsize=6)
        self.err = None
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()
        self.cancelled = False
        self.closed = False

    def _write_loop(self):
        try:
            while True:
                data = self.q.get()
                if data is None:
                    break
                self.proc.stdin.write(data)
        except (BrokenPipeError, OSError) as ex:
            self.err = ex
            while True:          # освобождаем очередь, чтобы основной поток не повис
                try:
                    if self.q.get_nowait() is None:
                        break
                except queue.Empty:
                    break

    @property
    def done(self):
        return self.i >= self.n or self.cancelled

    def step(self, budget=0.03):
        import time
        t_end = time.perf_counter() + budget
        while self.i < self.n and not self.cancelled and self.err is None:
            t = self.start + self.i / self.fps
            self.r.render(t, self.p, self.feat, self.W, self.H, ref_w=self.W,
                          frame_idx=int(round(t * self.fps)))
            data = self.r.out_fbo.read(components=self.comps, alignment=1)
            self.q.put(data)
            self.i += 1
            if time.perf_counter() > t_end:
                break
        return self.i, self.n

    def cancel(self):
        self.cancelled = True

    def finish(self):
        """Закрывает ffmpeg. Возвращает True, если файл готов."""
        if self.closed:
            return not self.cancelled
        self.closed = True
        self.q.put(None)
        self.writer.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait()
        self.r.release()
        if self.cancelled:
            try:
                os.remove(self.path)
            except OSError:
                pass
            return False
        if self.proc.returncode != 0 or self.err is not None:
            self.log.seek(0)
            raise RuntimeError("ffmpeg завершился с ошибкой:\n" +
                               self.log.read().decode("utf-8", "ignore")[-600:])
        return True


def standalone_ctx():
    return moderngl.create_standalone_context(require=330)


def render_png(ctx, params, feat, t, path):
    W, H = C.parse_res(params["out_res"])
    r = GPURenderer(ctx)
    r.render(t, params, feat, W, H, ref_w=W, frame_idx=int(t * int(params["fps"])))
    if is_prores(params):                      # PNG с прозрачностью
        img = Image.fromarray(r.read_rgba(), "RGBA")
    else:
        img = Image.fromarray(r.read_rgb())
    cw, chh = C.canvas_res(params["out_res"])
    if (cw, chh) != (W, H):
        if is_prores(params):
            bgc = (0, 0, 0, 0)
        elif params.get("transp_on"):
            bgc = tuple(int(v * 255) for v in key_rgb(params))
        else:
            bgc = (0, 0, 0)
        canvas = Image.new(img.mode, (cw, chh), bgc)
        canvas.paste(img, ((cw - W) // 2, (chh - H) // 2))
        img = canvas
    img.save(path)
    r.release()


def main_cli(argv):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Рендер визуализации без окна")
    ap.add_argument("--preset", default="8-bit аркада", help="имя встроенного пресета")
    ap.add_argument("--config", help="JSON с параметрами (сохранённый из окна)")
    ap.add_argument("--audio", help="аудио или видео со звуком")
    ap.add_argument("--start", type=float)
    ap.add_argument("--len", type=float)
    ap.add_argument("--res")
    ap.add_argument("--out", default="visual.mp4")
    ap.add_argument("--png", help="вместо видео сохранить один кадр (время в сек)", type=float)
    a = ap.parse_args(argv)
    p = C.preset_params(a.preset)
    if a.config:
        with open(a.config, encoding="utf-8") as fh:
            p.update(json.load(fh))
    if a.start is not None:
        p["clip_start"] = a.start
    if a.len is not None:
        p["clip_len"] = a.len
    if a.res:
        p["out_res"] = a.res
    feat = C.AudioFeatures(C.decode_audio(a.audio), a.audio) if a.audio else C.AudioFeatures()
    ctx = standalone_ctx()
    if a.png is not None:
        render_png(ctx, p, feat, a.png, a.out)
        return
    job = VideoJob(ctx, p, feat, a.out)
    last = -1
    while not job.done:
        i, n = job.step(0.2)
        if i * 100 // n != last:
            last = i * 100 // n
            print(f"\r{last}%", end="", flush=True)
    job.finish()
    print("\nГотово:", a.out)
