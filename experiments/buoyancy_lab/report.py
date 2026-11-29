"""Create a portable SVG report from CSVs, using only Python's standard library."""
# 文件职责：读取已保存CSV并生成SVG图，不启动仿真，可在本机运行。
# SVG 是用文本描述线条和文字的图像格式，浏览器即可打开。
# 本文件可暂时跳过：它负责展示数据，不是 Isaac Lab 的核心。
import csv
import html
from pathlib import Path

# 四组曲线的颜色，与实验方块颜色大致一致。
COLORS = {'sink': '#367bd6', 'rise': '#df7b22', 'drag': '#24975a', 'balance': '#a054be'}


# 输入结果文件夹，返回生成的 comparison.svg 路径。
def make_report(folder):
    folder = Path(folder)
    # ===== 1. 读取数据 =====
    # series 用实验名索引多行记录；CSV中的字符串被转换成数字。
    series = {}
    for path in sorted(folder.glob('*.csv')):
        if path.stem in COLORS:
            with path.open() as stream:
                series[path.stem] = [dict((k, float(v)) for k, v in row.items())
                                    for row in csv.DictReader(stream)]
    # 没有数据时明确报错，不能生成一张看似有效的空图。
    if not series or any(not rows for rows in series.values()):
        raise ValueError('No complete CSV data found')
    # ===== 2. 定义画布和标题 =====
    # 这些尺寸是图像像素，不是机器人世界里的米。
    width, height = 1000, 740
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#f8fafc"/>',
           '<g font-family="sans-serif" fill="#172033">',
           '<text x="60" y="34" font-size="22">Buoyancy block: simulation vs analytical solution</text>',
           '<text x="60" y="59" font-size="14">Solid: Isaac Sim | Dashed: continuous analytical solution | +Z upward</text>']
    # 给每个实验画一项图例；html.escape 防止文本破坏SVG标签。
    for index, name in enumerate(series):
        x = 65 + index * 220
        svg.append(f'<text x="{x}" y="86" font-size="15" fill="{COLORS[name]}">{html.escape(name)}</text>')
    # ===== 3. 两张子图：上面高度，下面速度 =====
    # field 是仿真列，reference 是解析预测列，label 是轴标题。
    for panel, (field, reference, label) in enumerate([
        ('z_m', 'expected_z_m', 'Height z (m)'),
        ('vz_m_s', 'expected_vz_m_s', 'Vertical velocity (m/s)'),
    ]):
        left, top, plot_w, plot_h = 90, 130 + panel * 300, 850, 220
        # 同时考虑仿真和预测的数值，自动确定纵轴范围，并留边距。
        vals = [row[key] for rows in series.values() for row in rows for key in (field, reference)]
        low, high = min(vals), max(vals)
        pad = max((high - low) * .1, .05)
        low, high = low - pad, high + pad
        end_t = max(rows[-1]['time_s'] for rows in series.values()) or 1.0
        # 将真实时间/物理量映射到图上的像素坐标；SVG的Y轴向下，需翻转。
        def point(t, y):
            return left + plot_w * t / end_t, top + plot_h * (high - y) / (high - low)
        svg.append(f'<text x="{left}" y="{top-17}" font-size="16">{label}</text>')
        # 绘制网格线和刻度，每个轴分成五段。
        for tick in range(6):
            yval = low + (high - low) * tick / 5
            _, y = point(0, yval)
            x, _ = point(end_t * tick / 5, low)
            svg.extend([
                f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#dce2eb"/>',
                f'<text x="{left-9}" y="{y+4}" text-anchor="end" font-size="12">{yval:.2f}</text>',
                f'<text x="{x}" y="{top+plot_h+20}" text-anchor="middle" font-size="12">{end_t*tick/5:.2f}</text>',
            ])
        svg.append(f'<text x="{left+plot_w}" y="{top+plot_h+42}" text-anchor="end" font-size="13">Time (s)</text>')
        # ===== 4. 将数据点连成曲线 =====
        for name, rows in series.items():
            # 数据很多时抽样显示以控制文件大小；完整数值仍保存在CSV。
            stride = max(1, len(rows) // 1000)
            sampled = rows[::stride]
            if sampled[-1] is not rows[-1]:
                sampled = sampled + [rows[-1]]
            # 实线画实际仿真，虚线画解析预测；二者用同一种颜色。
            for key, dash in [(field, ''), (reference, ' stroke-dasharray="6 5"')]:
                points = ' '.join('%.2f,%.2f' % point(row['time_s'], row[key]) for row in sampled)
                svg.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[name]}" stroke-width="2"{dash}/>')
    svg.append('</g></svg>')
    # ===== 5. 将SVG文本写入磁盘 =====
    output = folder / 'comparison.svg'
    output.write_text('\n'.join(svg), encoding='utf-8')
    return output


# 只有直接运行本文件时执行这里；被主脚本import时不执行。
# 用法：python report.py 某个结果文件夹，可在不装Isaac Lab的本机重新画图。
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    print(make_report(parser.parse_args().folder))
