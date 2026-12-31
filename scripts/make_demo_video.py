"""生成 ≤60 秒的项目运行 DEMO 视频（1920×1080，AI 旁白 + 字幕）。

与第一版（纯幻灯片）的区别：本版加入**程序运行实录**画面——
  · 终端场景：现场执行 `python scripts/run_all.py`，把真实 stdout 渲染成终端画面；
  · 看板场景：用无头 Edge 打开 `dashboard/index.html?code=CONFLICTING&q=0013`，
    截取真实交互状态（筛选决策码 + 搜索 sample_id）的截图。

流水线：Pillow 画幻灯片 / 终端 / 浏览器框 → edge-tts 合成旁白 → imageio-ffmpeg 合成 mp4。

依赖（联网）：pip install edge-tts imageio-ffmpeg pillow
用法：python scripts/make_demo_video.py
输出：docs/202425220211_梁焯毅_DEMO.mp4、docs/DEMO_字幕.srt
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DOCS = ROOT / "docs"
BUILD = DOCS / "_demo_build"
FF = imageio_ffmpeg.get_ffmpeg_exe()

VOICE = "zh-CN-XiaoxiaoNeural"
OUT_MP4 = DOCS / "202425220211_梁焯毅_DEMO.mp4"
OUT_SRT = DOCS / "DEMO_字幕.srt"

W, H = 1920, 1080
BG = (15, 23, 32)
CARD = (24, 35, 46)
FG = (232, 238, 245)
MUTED = (143, 163, 184)
ACCENT = (77, 163, 255)
GOOD = (95, 208, 138)
WARN = (255, 143, 90)
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"
FONT_R = "C:/Windows/Fonts/msyh.ttc"
FONT_MONO = "C:/Windows/Fonts/consolab.ttf"

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

# 每场：kind = cards | figure | terminal | web
SCENES = [
    {
        "id": "s1",
        "kind": "cards",
        "kicker": "开场",
        "title": "系统什么时候不该作答？",
        "bullets": [
            "骨干系统 CSC-RAG：客家话低资源问答，幻觉率 0.00%，准确率 76.42%",
            "但 246 题里 55 题作答答错（另有 3 例保守拒答）——系统仍然“很自信”",
            "本文新增：证据路径搜索 · 置信度校准 · 五档决策与显式弃权",
        ],
        "cards": [
            ("作答误答率", "0.226 → 0.124", WARN),
            ("校准 Brier", "0.185 → 0.164", GOOD),
            ("证据信号 AUROC", "0.577 → 0.643", GOOD),
            ("风险-覆盖 AURC", "0.219 → 0.127", GOOD),
        ],
        "narration": "人工智能期末课程论文演示：在 CSC-RAG 之上回答一个问题，系统什么时候不该作答。",
    },
    {
        "id": "s2",
        "kind": "figure",
        "kicker": "诊断",
        "title": "NLI 校验分，预测不了对错",
        "bullets": [
            "神经 NLI 校验分与“答案是否正确”的 AUROC 只有 0.577 / 0.612",
            "平均置信 0.846 > 实际正确率 0.764 —— 系统性过度自信",
            "陈述级证据支撑度（主口径，剔除元说明）：AUROC 0.643",
        ],
        "figure": "fig1_signal_auroc.png",
        "narration": "先诊断：NLI 校验分预测对错，AUROC 只有 0.58；换成主口径的证据支撑度是 0.64。",
    },
    {
        "id": "s3",
        "kind": "terminal",
        "kicker": "模块① 现场运行",
        "title": "证据路径搜索（A* / MCTS）",
        "command": "python scripts/run_all.py",
        "max_lines": 16,
        "narration": "终端里跑实验脚本：A 星路径搜索与 MCTS 判别力一致，扩展量只有十四点八对一百六十七。",
    },
    {
        "id": "s4",
        "kind": "figure",
        "kicker": "模块②",
        "title": "置信度校准：Tukey + Top-K 统计矩迁移",
        "bullets": [
            "Tukey 幂变换修刻度 → Top-K 矩迁移做标准化 → logistic 标定（5 折交叉拟合）",
            "Brier 0.185 → 0.164，log-loss 1.084 → 0.527",
            "AUROC 0.577 → 0.752；ECE 0.107 → 0.112（10 箱、n=246，噪声内）",
        ],
        "figure": "fig2_reliability.png",
        "narration": "模块二校准：Brier 从 0.185 降到 0.164，log-loss 从 1.08 降到 0.53。",
    },
    {
        "id": "s5",
        "kind": "web",
        "kicker": "模块③ 看板实录",
        "title": "五档决策码 + 显式弃权（按 CONFLICTING 筛选）",
        "url": "dashboard/index.html?view=table&code=CONFLICTING&q=0013",
        "narration": "模块三五档决策：看板按冲突筛选，证据不足的题一律不作答。",
    },
    {
        "id": "s6",
        "kind": "figure",
        "kicker": "结论",
        "title": "误答率 0.226 → 0.124，覆盖率 0.659",
        "bullets": [
            "负结果也如实报告：多跳不比 1 跳更准；支撑度直接当概率刻度会校准失败",
            "复现：pip install -r requirements.txt && python scripts/run_all.py（约 1 秒）",
            "github.com/linke12331/trust-rag",
        ],
        "figure": "fig4_policies.png",
        "narration": "误答率从 22.6% 降到 12.4%，覆盖率仍近 66%；代码与论文都在 GitHub 仓库，谢谢。",
    },
]


# ------------------------------ 通用绘制 ------------------------------- #
def font(path: str, size: int):
    return ImageFont.truetype(path, size)


def wrap(draw, text: str, fnt, max_w: int):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=fnt) <= max_w:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def base_slide() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=ACCENT)
    d.text((80, 60), "trust-rag · 低资源语言检索增强推理的可信性", font=font(FONT_B, 30), fill=MUTED)
    d.line([(80, H - 96), (W - 80, H - 96)], fill=(36, 49, 63), width=2)
    d.text((80, H - 76), "202425220211 梁焯毅　·　github.com/linke12331/trust-rag",
           font=font(FONT_R, 26), fill=MUTED)
    return img, d


def footer_page(d, index: int, total: int):
    d.text((W - 200, H - 76), f"{index}/{total}", font=font(FONT_MONO, 28), fill=MUTED)


def paste_figure(img, name: str, box=(1010, 330, 1840, 960)):
    fig = Image.open(FIG / name).convert("RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    scale = min(bw / fig.width, bh / fig.height)
    fig = fig.resize((int(fig.width * scale), int(fig.height * scale)), Image.LANCZOS)
    px = box[0] + (bw - fig.width) // 2
    py = box[1] + (bh - fig.height) // 2
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([px - 14, py - 14, px + fig.width + 14, py + fig.height + 14], 14,
                        fill=(255, 255, 255))
    img.paste(fig, (px, py))


def render_slide(scene: dict, index: int, total: int) -> Path:
    img, d = base_slide()
    d.text((80, 110), scene["kicker"], font=font(FONT_B, 34), fill=ACCENT)
    d.text((80, 165), scene["title"], font=font(FONT_B, 58), fill=FG)

    has_fig = bool(scene.get("figure"))
    text_w = 880 if has_fig else 1720
    y = 300
    for b in scene.get("bullets", []):
        f = font(FONT_R, 33)
        for line in wrap(d, "· " + b, f, text_w):
            d.text((84, y), line, font=f, fill=(207, 224, 240))
            y += 50
        y += 12

    if scene.get("cards"):
        y += 20
        x = 84
        for name, val, color in scene["cards"]:
            cw, ch = 420, 150
            d.rounded_rectangle([x, y, x + cw, y + ch], 16, fill=CARD, outline=(36, 49, 63))
            d.text((x + 26, y + 22), name, font=font(FONT_R, 28), fill=MUTED)
            d.text((x + 26, y + 74), val, font=font(FONT_B, 42), fill=color)
            x += cw + 20
            if x > 84 + 3 * (420 + 20):
                x, y = 84, y + ch + 20

    if has_fig:
        paste_figure(img, scene["figure"])
    footer_page(d, index, total)
    out = BUILD / f"slide_{index:02d}.png"
    img.save(out)
    return out


# ------------------------- 终端 / 看板 真实画面 ------------------------- #
def run_and_capture(cmd: list[str]) -> list[str]:
    """真跑一遍脚本，抓真实 stdout（终端场景的内容）。"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env=env)
    lines = [ln.rstrip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    return lines


def render_terminal(scene: dict, index: int, total: int, lines: list[str]) -> Path:
    img = Image.new("RGB", (W, H), (11, 15, 20))
    d = ImageDraw.Draw(img)
    # 窗口标题栏
    d.rectangle([0, 0, W, 62], fill=(28, 34, 42))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([26 + i * 34, 22, 46 + i * 34, 42], fill=c)
    d.text((150, 18), f"{scene['command']}  —  trust-rag", font=font(FONT_R, 26), fill=(170, 183, 197))

    y = 158
    d.text((60, y), "PS>", font=font(FONT_MONO, 30), fill=(120, 200, 120))
    d.text((140, y), scene["command"], font=font(FONT_MONO, 30), fill=(230, 237, 243))
    y += 58
    for ln in lines[: scene.get("max_lines", 16)]:
        color = (140, 200, 255) if ln.startswith("==") else (205, 214, 224)
        if "AUROC" in ln:
            color = (232, 238, 245)
        d.text((60, y), ln[:118], font=font(FONT_R, 27), fill=color)
        y += 42
        if y > H - 110:
            break
    # 角标
    d.rectangle([0, 0, W, 8], fill=ACCENT)
    d.text((60, 92), scene["kicker"], font=font(FONT_B, 30), fill=ACCENT)
    d.text((W - 200, H - 76), f"{index}/{total}", font=font(FONT_MONO, 28), fill=MUTED)
    d.text((80, H - 76), "202425220211 梁焯毅　·　真实运行输出", font=font(FONT_R, 26), fill=MUTED)
    out = BUILD / f"slide_{index:02d}.png"
    img.save(out)
    return out


def find_edge() -> str | None:
    for p in EDGE_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def render_web(scene: dict, index: int, total: int) -> Path:
    """用无头 Edge 打开看板的某个真实筛选状态并截图，再套上浏览器外框。"""
    edge = find_edge()
    shot = BUILD / f"shot_{index:02d}.png"
    path_part, _, query = scene["url"].partition("?")
    url = (ROOT / path_part).resolve().as_uri() + ("?" + query if query else "")
    if edge:
        subprocess.run([edge, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--window-size=1680,1050", f"--screenshot={shot}", url],
                       capture_output=True, timeout=120)
    if not edge or not shot.exists():
        raise RuntimeError("无头 Edge 截图失败，请检查 msedge.exe 是否可用")
    img, d = base_slide()
    d.text((80, 84), scene["kicker"], font=font(FONT_B, 34), fill=ACCENT)
    d.text((80, 130), scene["title"], font=font(FONT_B, 46), fill=FG)
    # 浏览器外框
    top, left = 220, 80
    box_w, box_h = W - 2 * left, H - top - 120
    d.rounded_rectangle([left, top, left + box_w, top + box_h], 14, fill=(28, 34, 42))
    d.rectangle([left, top, left + box_w, top + 52], fill=(38, 46, 56))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([left + 22 + i * 32, top + 18, left + 40 + i * 32, top + 36], fill=c)
    d.text((left + 130, top + 14), "file:///" + scene["url"], font=font(FONT_R, 24),
           fill=(170, 183, 197))
    page = Image.open(shot).convert("RGB")
    scale = min((box_w - 16) / page.width, (box_h - 64) / page.height)
    page = page.resize((int(page.width * scale), int(page.height * scale)), Image.LANCZOS)
    img.paste(page, (left + 8, top + 58))
    footer_page(d, index, total)
    out = BUILD / f"slide_{index:02d}.png"
    img.save(out)
    return out


# ------------------------------ 语音合成 ------------------------------- #
async def tts(text: str, mp3: Path, rate: str) -> None:
    for attempt in range(4):
        try:
            com = edge_tts.Communicate(text, VOICE, rate=rate)
            await com.save(str(mp3))
            if mp3.exists() and mp3.stat().st_size > 1000:
                return
        except Exception as exc:  # noqa: BLE001
            print(f"  tts retry {attempt + 1}: {exc}")
            await asyncio.sleep(1.5)
    raise RuntimeError(f"TTS failed: {text[:20]}")


def to_wav(mp3: Path, wav: Path) -> float:
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "48000",
                    "-ac", "1", str(wav)], check=True)
    with wave.open(str(wav), "rb") as f:
        return f.getnframes() / f.getframerate()


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def make(rate: str) -> tuple[float, list[dict]]:
    BUILD.mkdir(parents=True, exist_ok=True)
    timeline = []
    t = 0.0
    total = len(SCENES)
    term_lines = None
    for i, scene in enumerate(SCENES, 1):
        if scene["kind"] == "terminal":
            if term_lines is None:
                print("  真跑一遍 scripts/run_all.py 以抓取终端输出 …")
                term_lines = run_and_capture([sys.executable, "scripts/run_all.py"])
            slide = render_terminal(scene, i, total, term_lines)
        elif scene["kind"] == "web":
            slide = render_web(scene, i, total)
        else:
            slide = render_slide(scene, i, total)
        mp3 = BUILD / f"narr_{i:02d}.mp3"
        wav = BUILD / f"narr_{i:02d}.wav"
        asyncio.run(tts(scene["narration"], mp3, rate))
        dur = to_wav(mp3, wav)
        lead, tail = 0.45, 0.55
        timeline.append({"index": i, "slide": slide, "wav": wav, "dur": dur + lead + tail,
                         "lead": lead, "tail": tail, "start": t, "text": scene["narration"]})
        t += dur + lead + tail
    return t, timeline


def build_audio(timeline: list[dict], out_wav: Path) -> None:
    params = None
    with wave.open(str(out_wav), "wb") as out:
        for item in timeline:
            with wave.open(str(item["wav"]), "rb") as f:
                if params is None:
                    params = f.getparams()
                    out.setparams(params)
                out.writeframes(b"\x00" * int(item["lead"] * params.framerate) * params.sampwidth)
                out.writeframes(f.readframes(f.getnframes()))
                out.writeframes(b"\x00" * int(item["tail"] * params.framerate) * params.sampwidth)


def build_video(timeline: list[dict], audio: Path) -> None:
    pieces = []
    for item in timeline:
        clip = BUILD / f"clip_{item['index']:02d}.mp4"
        subprocess.run(
            [FF, "-y", "-loglevel", "error", "-loop", "1", "-i", str(item["slide"]),
             "-t", f"{item['dur']:.3f}", "-r", "30",
             "-vf", f"scale={W}:{H},format=yuv420p", "-c:v", "libx264", "-preset", "medium",
             "-crf", "20", str(clip)], check=True)
        pieces.append(clip)
    lst = BUILD / "concat.txt"
    lst.write_text("\n".join(f"file '{p.as_posix()}'" for p in pieces), encoding="utf-8")
    silent = BUILD / "video_only.mp4"
    subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(silent)], check=True)
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(audio),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
                    "-movflags", "+faststart", str(OUT_MP4)], check=True)


def write_srt(timeline: list[dict]) -> None:
    lines = []
    for n, item in enumerate(timeline, 1):
        start = item["start"] + item["lead"]
        end = item["start"] + item["dur"] - item["tail"]
        text = item["text"]
        if len(text) > 26:
            parts = re.split(r"(?<=[，；：。])", text)
            mid = len(parts) // 2
            text = "".join(parts[:mid]) + "\n" + "".join(parts[mid:])
        lines.append(f"{n}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n")
    OUT_SRT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rate = "+18%"
    total, timeline = make(rate)
    tries = 0
    while total > 58.5 and tries < 3:
        tries += 1
        rate = f"+{18 + 6 * tries}%"
        print(f"总时长 {total:.1f}s 偏长，提高语速到 {rate} 重来")
        shutil.rmtree(BUILD, ignore_errors=True)
        total, timeline = make(rate)
    audio = BUILD / "narration.wav"
    build_audio(timeline, audio)
    build_video(timeline, audio)
    write_srt(timeline)
    print(f"语速 {rate}，总时长 {total:.2f}s")
    print("视频:", OUT_MP4)
    print("字幕:", OUT_SRT)


if __name__ == "__main__":
    main()
