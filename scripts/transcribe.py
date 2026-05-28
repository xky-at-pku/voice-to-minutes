#!/usr/bin/env python3
"""
transcribe.py — 标准语音转录脚本
将 MP3/M4A 格式的访谈录音转录为带时间戳的文本文件。

使用方法：
    python transcribe.py /path/to/recordings/ /path/to/output/

依赖：
    pip install mlx-whisper numpy

技术栈：
    - 音频转换: macOS afconvert (MP3/M4A → 16kHz 单声道 WAV)
    - 语音识别: mlx-whisper (Apple MLX 本地推理)
    - 模型: mlx-community/whisper-large-v3-turbo
"""

import subprocess, os, sys, wave, json, glob
import numpy as np


def convert_to_wav(input_path, wav_path):
    """将 MP3/M4A 转换为 16kHz 单声道 WAV"""
    cmd = [
        "/usr/bin/afconvert",
        "-f", "WAVE",
        "-d", "LEI16@16000",
        "-c", "1",
        input_path, wav_path
    ]
    print(f"  转换中: {os.path.basename(input_path)} → WAV ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  afconvert 错误: {result.stderr}")
        return False
    print(f"  转换完成. 大小: {os.path.getsize(wav_path)/1024/1024:.1f} MB")
    return True


def load_wav_as_numpy(wav_path):
    """加载 WAV 文件为 numpy 浮点数组"""
    with wave.open(wav_path, 'rb') as wf:
        n_frames = wf.getnframes()
        raw_data = wf.readframes(n_frames)
    audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
    print(f"  音频时长: {len(audio)/16000:.1f} 秒")
    return audio


def transcribe_audio(audio_np, output_txt, output_json, filename):
    """使用 mlx-whisper 转录音频"""
    import mlx_whisper

    print(f"  转录中 (mlx-whisper) ...")
    result = mlx_whisper.transcribe(
        audio_np,
        path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        language="zh",
        verbose=True
    )

    segments = result.get("segments", [])

    # 保存带时间戳的文本
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(f"# 转录文本: {filename}\n\n")
        for seg in segments:
            s, e = seg["start"], seg["end"]
            f.write(f"[{int(s//60):02d}:{s%60:04.1f} - {int(e//60):02d}:{e%60:04.1f}] {seg['text'].strip()}\n")
        f.write(f"\n\n# 全文:\n{result['text']}\n")

    # 保存完整 JSON (包含置信度等信息)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"  完成: {len(segments)} 个片段, {len(result['text'])} 字符")


def main():
    if len(sys.argv) < 2:
        print("用法: python transcribe.py <录音目录> [输出目录]")
        print("  录音目录: 包含 MP3/M4A 文件的目录")
        print("  输出目录: 转录结果输出目录 (默认: 录音目录/transcripts/)")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(input_dir, "transcripts")
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有音频文件
    audio_files = sorted(
        glob.glob(os.path.join(input_dir, "*.mp3")) +
        glob.glob(os.path.join(input_dir, "*.m4a"))
    )

    if not audio_files:
        print(f"未找到音频文件: {input_dir}")
        sys.exit(1)

    print(f"找到 {len(audio_files)} 个音频文件\n")

    for filepath in audio_files:
        filename = os.path.basename(filepath)
        basename = os.path.splitext(filename)[0]
        txt_path = os.path.join(output_dir, f"{basename}.txt")
        json_path = os.path.join(output_dir, f"{basename}.json")

        # 跳过已有转录结果
        if os.path.exists(txt_path) and os.path.getsize(txt_path) > 100:
            print(f"跳过 (已完成): {filename}")
            continue

        wav_path = os.path.join(output_dir, f"{basename}.wav")
        print(f"\n{'='*60}")
        print(f"处理: {filename}")
        print(f"{'='*60}")

        if not convert_to_wav(filepath, wav_path):
            continue

        try:
            audio = load_wav_as_numpy(wav_path)
            transcribe_audio(audio, txt_path, json_path, filename)
        except Exception as e:
            print(f"错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 清理中间 WAV 文件
            if os.path.exists(wav_path):
                os.remove(wav_path)

    print(f"\n全部完成! 输出目录: {output_dir}")


if __name__ == "__main__":
    main()
