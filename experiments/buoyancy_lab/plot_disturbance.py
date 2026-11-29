"""读取扰动实验的 CSV，生成不依赖绘图库的 SVG 对照图。"""
import csv
from pathlib import Path

COLORS = {'feedforward': '#a054be', 'feedback_pd': '#24975a'}
LABELS = {'feedforward': 'Constant balance force', 'feedback_pd': 'Balance + PD feedback'}


def make_plot(folder, target_z):
    folder = Path(folder)
    # 两个 CSV 文件由 run_disturbance.py 在模拟结束后写出。
    data = {}
    for name in COLORS:
        with (folder / f'{name}.csv').open(newline='') as stream:
            data[name] = [{key: float(value) for key, value in row.items()}
                          for row in csv.DictReader(stream)]
        if not data[name]:
            raise ValueError(f'{name}.csv 没有数据')

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="800" viewBox="0 0 1000 800">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<g font-family="sans-serif" fill="#172033">',
        '<text x="72" y="35" font-size="23">Disturbance recovery: constant balance vs PD</text>',
        '<text x="72" y="60" font-size="14">Both blocks receive the same upward force pulse. World +Z is upward.</text>',
        f'<text x="72" y="86" font-size="15" fill="{COLORS["feedforward"]}">{LABELS["feedforward"]}</text>',
        f'<text x="380" y="86" font-size="15" fill="{COLORS["feedback_pd"]}">{LABELS["feedback_pd"]}</text>',
    ]
    end_t = max(rows[-1]['time_s'] for rows in data.values())
    for panel, (key, label) in enumerate((
        ('z_m', 'Height z (m)'),
        ('vz_m_s', 'Vertical speed (m/s)'),
        ('control_correction_N', 'PD correction force (N)'),
    )):
        left, top, w, h = 90, 125 + panel * 225, 850, 150
        values = [row[key] for rows in data.values() for row in rows]
        values.extend([target_z] if key == 'z_m' else [0])
        low, high = min(values), max(values)
        pad = max((high - low) * .12, .025)
        low, high = low - pad, high + pad
        def xy(t, value):
            return left + w * t / end_t, top + h * (high - value) / (high - low)
        parts.append(f'<text x="{left}" y="{top-15}" font-size="16">{label}</text>')
        for tick in range(5):
            x = left + w * tick / 4
            value = low + (high - low) * tick / 4
            y = top + h * (1 - tick / 4)
            parts.extend((
                f'<line x1="{left}" y1="{y}" x2="{left+w}" y2="{y}" stroke="#dae2eb"/>',
                f'<text x="{left-8}" y="{y+4}" font-size="12" text-anchor="end">{value:.2f}</text>',
                f'<text x="{x}" y="{top+h+19}" font-size="12" text-anchor="middle">{end_t*tick/4:.1f}</text>',
            ))
        if key == 'z_m':
            _, y = xy(0, target_z)
            parts.append(f'<line x1="{left}" y1="{y}" x2="{left+w}" y2="{y}" stroke="#888" stroke-dasharray="5 5"/>')
        for name, rows in data.items():
            stride = max(1, len(rows) // 1200)
            sampled = rows[::stride]
            if sampled[-1] is not rows[-1]:
                sampled.append(rows[-1])
            points = ' '.join('%.2f,%.2f' % xy(row['time_s'], row[key]) for row in sampled)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[name]}" stroke-width="2.5"/>')
        parts.append(f'<text x="{left+w}" y="{top+h+40}" font-size="13" text-anchor="end">Time (s)</text>')
    parts.append('</g></svg>')
    path = folder / 'disturbance_comparison.svg'
    path.write_text('\n'.join(parts), encoding='utf-8')
    return path
