#!/usr/bin/env python3
"""
lyric_code_video.py
Turn an audio file + a lyrics .txt into a vertical (1080x1920) video where the
lyrics are "typed" inside a code editor, in sync with the music.

Usage (auto timing, recommended):
    python lyric_code_video.py --audio song.mp3 --lyrics lyrics.txt \
        --start 35 --end 83 --out video.mp4

Usage (light mode, timestamps from an .lrc file you provide - no AI, works on Alpine):
    python lyric_code_video.py --audio song.mp3 --lrc song.lrc --start 35 --end 83 --out video.mp4

Usage (no AI timing, pick lines yourself):
    python lyric_code_video.py --audio song.mp3 --lyrics lyrics.txt \
        --start 35 --end 83 --no-align --lines 1-12 --out video.mp4

Lyrics are only read from the file you give it; nothing is bundled or sent anywhere.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --------------------------------------------------------------------------- #
# Design tokens (kept in one place: no magic numbers scattered in the renderer)
# --------------------------------------------------------------------------- #
W, H, FPS = 1080, 1920, 30
HERE = Path(__file__).resolve().parent

COLORS = {
    "bg": (11, 13, 20),
    "bg_glow": (22, 27, 44),
    "panel": (15, 18, 28),
    "line_hl": (28, 36, 60),
    "border": (38, 44, 66),
    "gutter": (74, 82, 108),
    "gutter_active": (150, 160, 190),
    "text": (214, 220, 236),
    "muted": (120, 128, 154),
    "func": (122, 162, 247),
    "method": (97, 175, 239),
    "string": (166, 218, 149),
    "keyword": (187, 154, 247),
    "punct": (255, 199, 119),
    "cursor": (240, 244, 255),
    "tab_active": (122, 162, 247),
    "ok": (166, 218, 149),
}

# Structural wrappers only. These are code decoration, not lyrics.
LINE_WRAPPERS = ["i.say(", "then(", ".and(", "i.know(", "cue(", "ask(", ".but("]

FONT_SIZE = 46
LINE_H = 86
CODE_X = 150
GUTTER_X = 84
EDITOR_TOP = 400
VISIBLE_LINES = 12
TERMINAL_H = 250


# --------------------------------------------------------------------------- #
# Fonts
# --------------------------------------------------------------------------- #
def load_font(italic: bool, size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    path = HERE / "fonts" / ("OpenSans-Italic.ttf" if italic else "OpenSans.ttf")
    font = ImageFont.truetype(str(path), size)
    try:  # variable font axes: width, weight
        font.set_variation_by_axes([100, weight])
    except Exception:
        pass
    return font


FONT = load_font(False, FONT_SIZE)
FONT_IT = load_font(True, FONT_SIZE)
FONT_SM = load_font(False, 26, 500)
FONT_XS = load_font(False, 22, 500)
FONT_NUM = load_font(False, 26, 500)


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
@dataclass
class TimedLine:
    text: str
    start: float
    end: float
    # per-character reveal times for `text` (len == len(text))
    char_times: list[float]


def read_lyrics(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8").splitlines()
    return [ln.rstrip() for ln in raw]


def linear_char_times(text: str, start: float, end: float) -> list[float]:
    n = max(len(text), 1)
    return [start + (end - start) * (i / n) for i in range(len(text))]


def align_with_whisper(audio: Path, lines: list[str], model_name: str, language: str):
    """Forced alignment of known lyrics to audio. Returns [(line_text, start, end, char_times)]."""
    try:
        import stable_whisper
    except ImportError:
        sys.exit("stable-ts belum terpasang. Jalankan: pip install stable-ts")

    sung = [ln for ln in lines if ln.strip()]
    model = stable_whisper.load_model(model_name)
    result = model.align(
        str(audio),
        "\n".join(sung),
        language=language,
        original_split=True,
    )
    segs = result.segments
    if len(segs) != len(sung):
        sys.exit(
            f"Hasil alignment ({len(segs)} segmen) tidak cocok dengan jumlah baris lirik "
            f"({len(sung)}). Coba model lebih besar (--model medium) atau pakai --no-align."
        )

    out = []
    for text, seg in zip(sung, segs):
        words = [w for w in seg.words if w.word.strip()]
        joined = "".join(w.word for w in words).strip()
        if joined.replace(" ", "") == text.replace(" ", "") and words:
            times: list[float] = []
            cursor = 0
            for w in words:
                token = w.word.strip()
                # find token in text starting at cursor (skip spaces)
                while cursor < len(text) and text[cursor] == " ":
                    times.append(float(w.start))
                    cursor += 1
                span = len(token)
                for k in range(span):
                    times.append(float(w.start) + (float(w.end) - float(w.start)) * (k / max(span, 1)))
                cursor += span
            while len(times) < len(text):
                times.append(float(seg.end))
            times = times[: len(text)]
        else:
            times = linear_char_times(text, float(seg.start), float(seg.end))
        out.append((text, float(seg.start), float(seg.end), times))
    return out


LRC_TAG = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")


def timeline_from_lrc(path: Path, clip_start: float, clip_end: float) -> list[TimedLine | None]:
    """Read an .lrc file ([mm:ss.xx] text per line) and build the timeline for the clip window."""
    entries: list[tuple[float, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        tags = list(LRC_TAG.finditer(raw))
        if not tags:
            continue
        text = LRC_TAG.sub("", raw).strip()
        for m in tags:
            entries.append((int(m.group(1)) * 60 + float(m.group(2)), text))
    entries.sort(key=lambda e: e[0])
    result: list[TimedLine | None] = []
    for i, (ts, text) in enumerate(entries):
        nxt = entries[i + 1][0] if i + 1 < len(entries) else ts + 4.0
        if ts < clip_start - 0.3 or ts > clip_end:
            continue
        if not text:
            if result and result[-1] is not None:
                result.append(None)
            continue
        end = max(ts + 0.8, min(nxt - 0.25, ts + 0.075 * len(text) + 0.6))
        s0, e0 = ts - clip_start, end - clip_start
        result.append(TimedLine(text, s0, e0, linear_char_times(text, s0, e0)))
    return result


def build_timeline(args, lines: list[str]) -> list[TimedLine | None]:
    """Return list aligned to the lyric file lines: TimedLine for sung lines, None for blank."""
    clip_start, clip_end = args.start, args.end
    dur = clip_end - clip_start

    if args.lrc:
        return timeline_from_lrc(Path(args.lrc), clip_start, clip_end)

    if args.no_align:
        a, b = (int(x) for x in args.lines.split("-"))
        chosen = [ln for ln in lines[a - 1 : b]]
        weights = [max(len(ln), 1) if ln.strip() else 0 for ln in chosen]
        total = sum(weights) or 1
        usable = dur - 1.5
        t = 0.3
        result: list[TimedLine | None] = []
        for ln, wgt in zip(chosen, weights):
            if not ln.strip():
                result.append(None)
                continue
            span = usable * wgt / total
            result.append(TimedLine(ln, t, t + span * 0.85, linear_char_times(ln, t, t + span * 0.85)))
            t += span
        return result

    aligned = align_with_whisper(Path(args.audio), lines, args.model, args.language)
    it = iter(aligned)
    result = []
    pending_blank = False
    for ln in lines:
        if not ln.strip():
            pending_blank = True
            continue
        text, s, e, times = next(it)
        if e < clip_start - 0.5 or s > clip_end + 0.5:
            continue
        if pending_blank and result:
            result.append(None)
        pending_blank = False
        shift = clip_start
        result.append(TimedLine(text, s - shift, e - shift, [x - shift for x in times]))
    return result


# --------------------------------------------------------------------------- #
# Code model: lyrics -> syntax-highlighted code with per-char reveal times
# --------------------------------------------------------------------------- #
Segment = tuple[str, tuple[int, int, int], bool]  # text, color, italic


@dataclass
class CodeLine:
    segments: list[Segment]
    times: list[float]  # one per character across all segments
    indent: int
    start: float

    @property
    def length(self) -> int:
        return len(self.times)


def build_code(timeline: list[TimedLine | None], title: str) -> list[CodeLine]:
    first_start = next((t.start for t in timeline if t), 0.5)
    head_t = max(first_start - 1.0, 0.0)

    def typed(segments: list[Segment], t0: float, t1: float, indent: int) -> CodeLine:
        n = sum(len(s[0]) for s in segments)
        times = [t0 + (t1 - t0) * (i / max(n, 1)) for i in range(n)]
        return CodeLine(segments, times, indent, t0)

    code: list[CodeLine] = []
    code.append(
        typed(
            [("async function ", COLORS["keyword"], True), (title, COLORS["func"], False),
             ("(you) {", COLORS["punct"], False)],
            max(head_t - 0.2, 0.0), max(head_t, 0.35), 0,
        )
    )
    wrapper_i = 0
    for item in timeline:
        if item is None:
            code.append(CodeLine([], [], 1, code[-1].times[-1] if code[-1].times else 0.0))
            continue
        wrap = LINE_WRAPPERS[wrapper_i % len(LINE_WRAPPERS)]
        wrapper_i += 1
        indent = 2 if wrap.startswith(".") else 1
        pre_t0 = max(item.start - 0.35, 0.0)
        pre = wrap + '"'
        pre_times = [pre_t0 + 0.35 * (i / len(pre)) for i in range(len(pre))]
        suf = '");'
        suf_times = [item.end + 0.12 * (i / len(suf)) for i in range(len(suf))]
        wrap_name, wrap_paren = wrap[:-1], "("
        segments: list[Segment] = [
            (wrap_name, COLORS["method"], False),
            (wrap_paren, COLORS["punct"], False),
            ('"' + "", COLORS["string"], False),
            (item.text, COLORS["string"], False),
            ('")', COLORS["string"], False),
            (";", COLORS["text"], False),
        ]
        # times must line up with segment chars: name+paren+quote | text | quote+paren+semicolon
        times = pre_times + list(item.char_times) + suf_times
        # '");' is 3 chars; segments above cover `")` + `;` = 3 chars. OK.
        code.append(CodeLine(segments, times, indent, pre_t0))
    last_t = max((l.times[-1] for l in code if l.times), default=1.0)
    code.append(typed([("}", COLORS["punct"], False)], last_t + 0.1, last_t + 0.25, 0))
    return code


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def make_background() -> Image.Image:
    bg = Image.new("RGB", (W, H), COLORS["bg"])
    glow = Image.new("RGB", (W, H), COLORS["bg"])
    d = ImageDraw.Draw(glow)
    d.ellipse((-200, 300, W + 200, 1500), fill=COLORS["bg_glow"])
    glow = glow.filter(ImageFilter.GaussianBlur(220))
    return Image.blend(bg, glow, 0.9)


BACKGROUND = make_background()


def text_w(font, s: str) -> int:
    return int(font.getlength(s))


def visible_count(line: CodeLine, t: float) -> int:
    return sum(1 for x in line.times if x <= t)


def draw_code_line(d: ImageDraw.ImageDraw, line: CodeLine, count: int, x: int, y: int):
    shown = count
    cx = x + line.indent * 44
    for text, color, italic in line.segments:
        if shown <= 0:
            break
        chunk = text[:shown]
        shown -= len(chunk)
        font = FONT_IT if italic else FONT
        d.text((cx, y), chunk, font=font, fill=color)
        cx += text_w(font, chunk)
    return cx


def render_frame(code: list[CodeLine], t: float, duration: float, term_t: float) -> Image.Image:
    frame = BACKGROUND.copy()
    d = ImageDraw.Draw(frame, "RGBA")

    # editor panel
    panel_top, panel_bottom = EDITOR_TOP - 120, EDITOR_TOP + VISIBLE_LINES * LINE_H + 40
    d.rounded_rectangle((36, panel_top, W - 36, panel_bottom), radius=20, fill=COLORS["panel"] + (235,),
                        outline=COLORS["border"], width=2)
    # tabs
    d.rounded_rectangle((64, panel_top + 20, 330, panel_top + 70), radius=10, fill=(26, 32, 52, 255))
    d.rectangle((64, panel_top + 66, 330, panel_top + 70), fill=COLORS["tab_active"])
    d.text((92, panel_top + 31), "song.ts  ×", font=FONT_SM, fill=COLORS["text"])
    d.text((360, panel_top + 31), "index.ts", font=FONT_SM, fill=COLORS["muted"])
    d.text((64, panel_top + 90), "PROJECT  ›  src  ›  song.ts  ›  ƒ song", font=FONT_XS, fill=COLORS["muted"])

    # which line is active (last line that has started typing and isn't complete)
    active = 0
    for i, ln in enumerate(code):
        if ln.length and ln.times[0] <= t:
            active = i
    # scrolling window
    first = max(0, min(active - (VISIBLE_LINES - 4), len(code) - VISIBLE_LINES))
    first = max(first, 0)

    cursor_xy = None
    for row in range(VISIBLE_LINES):
        i = first + row
        if i >= len(code):
            break
        y = EDITOR_TOP + row * LINE_H
        ln = code[i]
        if i == active:
            d.rectangle((52, y - 8, W - 52, y + LINE_H - 14), fill=COLORS["line_hl"] + (255,))
        num_color = COLORS["gutter_active"] if i == active else COLORS["gutter"]
        d.text((GUTTER_X - 28, y + 8), f"{i + 1:02d}", font=FONT_NUM, fill=num_color)
        if ln.length:
            n = visible_count(ln, t)
            end_x = draw_code_line(d, ln, n, CODE_X, y)
            if i == active:
                cursor_xy = (end_x + 4, y)
        elif i == active:
            cursor_xy = (CODE_X + ln.indent * 44, y)

    # blinking cursor
    if cursor_xy and (int(t * 2) % 2 == 0 or t < 0.2):
        cx, cy = cursor_xy
        d.rectangle((cx, cy + 4, cx + 4, cy + FONT_SIZE + 14), fill=COLORS["cursor"])

    # terminal
    term_top = panel_bottom + 30
    d.rounded_rectangle((36, term_top, W - 36, term_top + TERMINAL_H), radius=20, fill=(10, 12, 18, 240),
                        outline=COLORS["border"], width=2)
    d.text((64, term_top + 18), "OUTPUT     TERMINAL     DEBUG CONSOLE", font=FONT_XS, fill=COLORS["muted"])
    d.line((176, term_top + 52, 300, term_top + 52), fill=COLORS["tab_active"], width=3)
    if t >= term_t:
        cmd = "~/project (main) $ node play.js"
        k = min(len(cmd), int((t - term_t) * 28))
        d.text((64, term_top + 80), cmd[:k], font=FONT_SM, fill=COLORS["text"])
        if t >= term_t + len(cmd) / 28 + 0.3:
            d.text((64, term_top + 124), "✓ playing…", font=FONT_SM, fill=COLORS["ok"])
            d.text((64, term_top + 166), "process exited with code 0", font=FONT_XS, fill=COLORS["muted"])

    # fade in / out
    fade = min(1.0, t / 0.5, max(0.0, (duration - t) / 0.6))
    if fade < 1.0:
        black = Image.new("RGB", (W, H), (0, 0, 0))
        frame = Image.blend(black, frame, fade)
    return frame


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Lyrics + audio -> code-editor lyric video (1080x1920)")
    p.add_argument("--audio", required=True)
    p.add_argument("--lyrics", help="lirik .txt (untuk mode alignment otomatis atau --no-align)")
    p.add_argument("--lrc", help="file .lrc berisi [mm:ss.xx] per baris (tanpa AI, ringan, cocok untuk Alpine/HP)")
    p.add_argument("--start", type=float, default=0.0, help="clip start (seconds)")
    p.add_argument("--end", type=float, required=True, help="clip end (seconds)")
    p.add_argument("--out", default="lyric_video.mp4")
    p.add_argument("--title", default="song", help="function name shown in the editor")
    p.add_argument("--model", default="small", help="whisper model for alignment: base|small|medium")
    p.add_argument("--language", default="en")
    p.add_argument("--no-align", action="store_true", help="skip AI timing; needs --lines")
    p.add_argument("--lines", default="1-10", help="with --no-align: lyric line range, e.g. 1-12")
    return p.parse_args()


def main():
    args = parse_args()
    if args.end <= args.start:
        sys.exit("--end harus lebih besar dari --start")
    duration = args.end - args.start

    if not args.lrc and not args.lyrics:
        sys.exit("Isi --lyrics (txt) atau --lrc (file .lrc).")
    lines = read_lyrics(Path(args.lyrics)) if args.lyrics else []
    timeline = build_timeline(args, lines)
    if not any(timeline):
        sys.exit("Tidak ada baris lirik di rentang waktu itu. Cek --start/--end.")
    # drop leading/trailing blanks
    while timeline and timeline[0] is None:
        timeline.pop(0)
    while timeline and timeline[-1] is None:
        timeline.pop()

    code = build_code(timeline, args.title)
    last_typed = max((l.times[-1] for l in code if l.times), default=1.0)
    term_t = min(last_typed + 0.6, duration - 2.0)

    total_frames = int(duration * FPS)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-ss", str(args.start), "-t", str(duration), "-i", args.audio,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-af", f"afade=t=out:st={duration - 0.6}:d=0.6",
        "-shortest", "-movflags", "+faststart", args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(total_frames):
        img = render_frame(code, f / FPS, duration, term_t)
        proc.stdin.write(np.asarray(img).tobytes())
        if f % FPS == 0:
            print(f"\rrender {f / FPS:5.1f}s / {duration:.1f}s", end="", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"\nselesai -> {args.out}")


if __name__ == "__main__":
    main()
