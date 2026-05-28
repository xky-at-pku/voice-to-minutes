#!/usr/bin/env python3
"""
fix_doc.py — 访谈纪要后处理脚本
对 LLM 生成的访谈纪要进行批量文本替换，用于：
1. 去除 AI 味（总结性语言→原话引用）
2. 修正事实错误
3. 删除重复段落
4. 调整格式和语气

使用方法：
    python fix_doc.py <纪要文件.md>

替换规则：
    在 REPLACEMENTS 列表中添加 (原文, 替换为) 元组。
    脚本会按顺序依次执行替换。
"""

import sys


# =============================================
# 替换规则：(原文, 替换为)
# =============================================
REPLACEMENTS = [
    # 示例：去 AI 味 —— 将总结性语言还原为原话
    # (
    #     '受访人表示市场前景广阔',
    #     '受访人原话："这个市场太大了，做都做不完"'
    # ),
    #
    # 示例：修正事实错误
    # (
    #     '公司成立于2020年',
    #     '公司成立于2021年'
    # ),
    #
    # 示例：删除冗余修饰
    # (
    #     '他非常坚定且充满信心地表示',
    #     '他表示'
    # ),
]


def main():
    if len(sys.argv) < 2:
        print("用法: python fix_doc.py <纪要文件.md>")
        sys.exit(1)

    filepath = sys.argv[1]

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    changes = 0
    for old, new in REPLACEMENTS:
        if old in content:
            content = content.replace(old, new)
            changes += 1
            print(f"  ✓ 替换: {old[:40]}... → {new[:40]}...")
        else:
            print(f"  ✗ 未找到: {old[:50]}...")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n完成: {changes}/{len(REPLACEMENTS)} 处替换")


if __name__ == "__main__":
    main()
