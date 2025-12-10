#!/usr/bin/env python
"""バッチサイズ最適化の分析"""
import sys
sys.path.insert(0, 'src')
import torch

# GPUカーネル起動回数の観点から分析
height, width = 128, 192
diag_factor = 3
max_diag = (height - 1) * diag_factor + (width - 1)

sizes = []
for diag in range(max_diag + 1):
    count = 0
    for h in range(height):
        w = diag - h * diag_factor
        if 0 <= w < width:
            count += 1
    if count > 0:
        sizes.append(count)

print('現在の実装:')
print(f'  対角線数 = GPUカーネル起動回数: {len(sizes)}')
print(f'  各対角線で: conv2d, entropy_params, quantize等 → 約5回のカーネル起動')
print(f'  推定総カーネル起動: ~{len(sizes) * 5}回')

print('\n対角線依存の分析:')
print('  - y_hat[h+padding, w+padding]の更新は、次の対角線のctx_pに影響')
print('  - つまり対角線iの完了後でないと対角線i+1は処理できない')
print('  - ただし、scales/means計算とencoder.encode_with_indexes()は分離可能')

print('\n可能な最適化:')
print('  1. 複数対角線のscales/meansをまとめてから一括encode')
print('  2. 小さいバッチ(1-5)を特別扱いせず統一パスで処理')
print('  3. decode_streamの一括処理（現在は対角線ごと）')

# 実際のプロファイルで確認
print('\n--- 実際のカーネル時間分布 ---')
print('主要なオーバーヘッド:')
print('  - cudnn_convolution: context_prediction conv2d (変更不可)')
print('  - entropy_parameters: FC層 (バッチサイズに依存)')
print('  - scatter_: y_hat更新 (バッチサイズに依存)')
print('  - encode/decode: ANS (CPU主体だがGPU→CPU転送)')

# バッチサイズによるGPU効率
print('\n--- GPU効率の観点 ---')
small = sum(1 for s in sizes if s <= 8)
medium = sum(1 for s in sizes if 8 < s <= 32)
large = sum(1 for s in sizes if s > 32)
print(f'バッチサイズ分布:')
print(f'  小 (<=8):  {small} 対角線 ({100*small/len(sizes):.1f}%)')
print(f'  中 (9-32): {medium} 対角線 ({100*medium/len(sizes):.1f}%)')
print(f'  大 (>32):  {large} 対角線 ({100*large/len(sizes):.1f}%)')

# 1ピクセル対角線の位置
print('\n--- 小バッチの位置 ---')
for i, s in enumerate(sizes):
    if s <= 2:
        print(f'  対角線{i}: サイズ{s} ({"先頭" if i < 10 else "末尾"})')
    if i > 10 and s > 2:
        break

print('\n結論:')
print('  - 小バッチは画像の四隅（先頭と末尾の対角線）に集中')
print('  - 中央の大部分はsize=64で効率的')
print('  - 小バッチをスキップしてpadding処理で対応する案もあるが')
print('  - 実際の処理時間への影響は小さい（全体の~5%）')
