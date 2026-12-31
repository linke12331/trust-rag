"""生成 ≤60 秒的项目运行 DEMO 视频（1920×1080，AI 旁白 + 字幕 + 真实图表）。

流水线：
  1. 用 Pillow 把 6 个分镜画成 Slide PNG（深色主题，直接嵌入 figures/ 里的真实图）；
  2. 用 edge-tts 逐分镜合成中文旁白（zh-CN-XiaoxiaoNeural），解码为 wav 取精确时长；
  3. 拼接音轨，按每个分镜的时长把静态图编成片段，合并成 mp4；
  4. 写出 sidecar 字幕 srt；总时长超过 60 秒时自动提高语速重来一次。

用法（需联网与 pip install edge-tts imageio-ffmpeg）：
    python scripts/make_demo_video.py
输出：
    docs/202425220211_梁焯毅_DEMO.mp4
    docs/DEMO_字幕.srt
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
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
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

SCENES = [
    {
        "id": "s1",
        "kicker": "开场",
        "title": "系统什么时候不该作答？",
        "bullets": [
            "骨干系统 CSC-RAG：客家话低资源问答，幻觉率 0.00%，准确率 76.42%",
            "但 246 题里有 58 题答错，系统仍然“很自信”",
            "本文新增：证据路径搜索 · 置信度校准 · 五档决策与显式弃权",
        ],
        "figure": None,
        "cards": [
            ("作答误答率", "0.226 → 0.117", WARN),
            ("校准 ECE", "0.107 → 0.088", GOOD),
            ("证据信号 AUROC", "0.577 → 0.796", GOOD),
            ("风险-覆盖 AURC", "0.219 → 0.102", GOOD),
        ],
        "narration": "人工智能期末课程论文演示：我在小组 CSC-RAG 之上回答一个问题——系统什么时候不该作答。",
    },
    {
        "id": "s2",
        "kicker": "诊断",
        "title": "NLI 校验分，预测不了对错",
        "bullets": [
            "现状：神经 NLI 校验分与“答案是否正确”的 AUROC 只有 0.577 / 0.612",
            "平均置信 0.846 > 实际正确率 0.764 —— 系统性过度自信",
            "陈述级证据支撑度 AUROC 0.796：判别力来自证据与陈述的对齐",
        ],
        "figure": "fig1_signal_auroc.png",
        "narration": "先诊断：NLI 校验分预测答案对错，AUROC 只有 0.58；改成陈述级证据支撑度，AUROC 到 0.80。",
    },
    {
        "id": "s3",
        "kicker": "模块①",
        "title": "陈述级证据路径搜索（A* / MCTS）",
        "bullets": [
            "答案切为原子陈述 → 在证据句上用 A* 搜索 ≤2 跳支撑路径",
            "98.8% 的陈述拿到可复核证据链，18.9% 靠桥接跳提升支撑",
            "A* 14.7 次扩展 / 0.14 ms  vs  MCTS 167.4 次 / 0.56 ms（判别力相同）",
        ],
        "figure": "fig5_support_hist.png",
        "narration": "模块一用 A 星搜索两跳证据路径，和 MCTS 判别力相同，但只需 14.7 次扩展，MCTS 要 167 次。",
    },
    {
        "id": "s4",
        "kicker": "模块②",
        "title": "置信度校准：Tukey + Top-K 统计矩迁移",
        "bullets": [
            "Tukey 幂变换修刻度 → Top-K 矩迁移做标准化 → logistic 标定",
            "5 折交叉拟合（out-of-fold）：ECE 0.107 → 0.088，Brier 0.185 → 0.151",
            "log-loss 1.084 → 0.498，AUROC 0.577 → 0.764",
        ],
        "figure": "fig2_reliability.png",
        "narration": "模块二校准：Tukey 幂变换加 Top-K 矩迁移，ECE 从 0.107 降到 0.088，log-loss 从 1.08 降到 0.50。",
    },
    {
        "id": "s5",
        "kicker": "模块③",
        "title": "秩融合 + 五档决策码 + 显式弃权",
        "bullets": [
            "0.50·rank(证据支撑) + 0.30·rank(校准概率) + 0.20·rank(NLI 校验)",
            "CONFIRMED / SUPPORTED / UNCERTAIN_ONLY / CONFLICTING / ABSTAIN",
            "覆盖率 0.728 下误答率 0.226 → 0.117；4 例应暂缓全部不答",
        ],
        "figure": "fig3_risk_coverage.png",
        "narration": "模块三秩融合五档决策；覆盖率 73%，误答率从 22.6% 降到 11.7%，该暂缓的四例全部不答。",
    },
    {
        "id": "s6",
        "kicker": "结论",
        "title": "瓶颈已从“检索不到”转向“证据对齐 + 弃权”",
        "bullets": [
            "负结果也如实报告：多跳不比 1 跳更准；支撑度直接当概率刻度会校准失败",
            "复现：pip install -r requirements.txt && python scripts/run_all.py（约 1 秒）",
            "github.com/linke12331/trust-rag",
        ],
        "figure": "fig4_policies.png",
        "narration": "代码、数据、图表与论文都在 GitHub 仓库，一条命令复算全部结果。谢谢。",
    },
]


# ------------------------------ 绘图工具 ------------------------------- #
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


def render_slide(scene: dict, index: int, total: int) -> Path:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # 顶部条
    d.rectangle([0, 0, W, 8], fill=ACCENT)
    d.text((80, 60), "trust-rag · 低资源语言检索增强推理的可信性", font=font(FONT_B, 30), fill=MUTED)
    d.text((80, 110), scene["kicker"], font=font(FONT_B, 34), fill=ACCENT)

    title_f = font(FONT_B, 62)
    d.text((80, 165), scene["title"], font=title_f, fill=FG)

    has_fig = bool(scene.get("figure"))
    text_w = 900 if has_fig else 1720
    y = 300
    for b in scene.get("bullets", []):
        f = font(FONT_R, 34)
        for line in wrap(d, "· " + b, f, text_w):
            d.text((84, y), line, font=f, fill=(207, 224, 240))
            y += 52
        y += 14

    # 指标卡（第一屏）
    if scene.get("cards"):
        y += 20
        x = 84
        for name, val, color in scene["cards"]:
            cw, ch = 420, 150
            d.rounded_rectangle([x, y, x + cw, y + ch], 16, fill=CARD, outline=(36, 49, 63))
            d.text((x + 26, y + 22), name, font=font(FONT_R, 28), fill=MUTED)
            d.text((x + 26, y + 74), val, font=font(FONT_B, 44), fill=color)
            x += cw + 20
            if x > 84 + 3 * (420 + 20):
                x, y = 84, y + ch + 20

    # 右侧图
    if has_fig:
        path = FIG / scene["figure"]
        fig = Image.open(path).convert("RGB")
        box_w, box_h = 860, 700
        scale = min(box_w / fig.width, box_h / fig.height)
        fig = fig.resize((int(fig.width * scale), int(fig.height * scale)), Image.LANCZOS)
        px = W - 70 - fig.width
        py = 330 + (box_h - fig.height) // 2
        d.rounded_rectangle([px - 14, py - 14, px + fig.width + 14, py + fig.height + 14], 14,
                            fill=(255, 255, 255))
        img.paste(fig, (px, py))

    # 页脚
    d.line([(80, H - 96), (W - 80, H - 96)], fill=(36, 49, 63), width=2)
    d.text((80, H - 76), "202425220211 梁焯毅　·　github.com/linke12331/trust-rag",
           font=font(FONT_R, 26), fill=MUTED)
    d.text((W - 200, H - 76), f"{index}/{total}", font=font(FONT_MONO, 28), fill=MUTED)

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
    for i, scene in enumerate(SCENES, 1):
        slide = render_slide(scene, i, len(SCENES))
        mp3 = BUILD / f"narr_{i:02d}.mp3"
        wav = BUILD / f"narr_{i:02d}.wav"
        asyncio.run(tts(scene["narration"], mp3, rate))
        dur = to_wav(mp3, wav)
        lead, tail = 0.45, 0.55
        timeline.append(
            {"index": i, "slide": slide, "wav": wav, "dur": dur + lead + tail,
             "lead": lead, "tail": tail, "start": t, "text": scene["narration"]}
        )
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
        end = item["start"] + item["lead"] + item["dur"] - item["lead"] - item["tail"]
        text = item["text"]
        # 长句按标点断成两行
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
