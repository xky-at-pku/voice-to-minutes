#!/usr/bin/env python3
"""
transcribe_noisy.py — 噪声环境专用转录脚本
针对餐厅、工厂等嘈杂环境的录音，使用反幻觉参数减少 Whisper 的错误输出。

使用方法：
    python transcribe_noisy.py /path/to/noisy_recording.mp3 [输出目录]

关键参数说明：
    - condition_on_previous_text=False: 不依赖前文，防止错误传播
    - no_speech_threshold=0.6: 提高静音检测阈值
    - logprob_threshold=-1.0: 放宽对数概率阈值
    - compression_ratio_threshold=2.4: 降低重复文本检测阈值
    - initial_prompt: 引导模型关注有效对话

⚠️ 注意：即使使用这些参数，信噪比极低的录音仍可能产生大量幻觉。
         建议对结果进行严格人工审核。
"""

import subprocess, os, sys, wave, json
import numpy as np


def convert_to_wav(input_path, wav_path):
    """将音频转换为 16kHz 单声道 WAV"""
    cmd = [
        "/usr/bin/afconvert",
        "-f", "WAVE",
        "-d", "LEI16@16000",
        "-c", "1",
        input_path, wav_path
    ]
    print(f"转换中: {os.path.basename(input_path)} → WAV ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"afconvert 错误: {result.stderr}")
        return False
    return True


def load_wav(wav_path):
    """加载 WAV 为 numpy 数组"""
    with wave.open(wav_path, 'rb') as wf:
        raw_data = wf.readframes(wf.getnframes())
    return np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    if len(sys.argv) < 2:
        print("用法: python transcribe_noisy.py <音频文件> [输出目录]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(input_file)

    basename = os.path.splitext(os.path.basename(input_file))[0]
    wav_path = os.path.join(output_dir, f"{basename}_noisy.wav")
    txt_path = os.path.join(output_dir, f"{basename}_improved.txt")
    json_path = os.path.join(output_dir, f"{basename}_improved.json")

    # 转换格式
    if not os.path.exists(wav_path):
        if not convert_to_wav(input_file, wav_path):
            sys.exit(1)

    audio = load_wav(wav_path)
    print(f"音频时长: {len(audio)/16000:.1f} 秒")

    # 使用反幻觉参数转录
    import mlx_whisper

    print("转录中 (反幻觉模式) ...")
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        language="zh",
        verbose=True,
        # === 反幻觉参数 ===
        condition_on_previous_text=False,
        initial_prompt=(
            "这是一段真实的访谈录音，背景有嘈杂的环境噪音。"
            "请仔细转录有效的中文对话，忽略无意义的噪音。"
        ),
        no_speech_threshold=0.6,
        logprob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    )

    segments = result.get("segments", [])

    # 保存文本
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"# 转录文本 (噪声优化版): {os.path.basename(input_file)}\n\n")
        for seg in segments:
            s, e = seg["start"], seg["end"]
            f.write(f"[{int(s//60):02d}:{s%60:04.1f} - {int(e//60):02d}:{e%60:04.1f}] {seg['text'].strip()}\n")
        f.write(f"\n\n# 全文:\n{result['text']}\n")

    # 保存 JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"完成: {txt_path}")

    # 清理中间文件
    if os.path.exists(wav_path):
        os.remove(wav_path)


if __name__ == "__main__":
    main()
