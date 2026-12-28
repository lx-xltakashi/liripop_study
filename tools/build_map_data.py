"""都道府県の地図データ (../social/prefectures/map-data.js) を作る。

  curl -O https://raw.githubusercontent.com/dataofjapan/land/master/japan.topojson
  python3 tools/build_map_data.py japan.topojson social/prefectures/map-data.js

出典: 地球地図日本 (国土地理院)。座標は約0.1km単位のメルカトル図法。
"""
import json
import math
import sys

TOLERANCE = 2.5   # これより細かい海岸線の凹凸は省く
MIN_AREA = 200    # これより小さい島は省く (約2平方km)
OKINAWA_CENTER = (3600, 6500)  # 地図の左上に置く沖縄県の別枠の中心
OKINAWA_SCALE = 2.2            # 小さくて見えにくいので拡大する


def project(lon, lat):
    y = math.degrees(math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)))
    return (lon - 128) * 900, (52 - y) * 900


def simplify(pts):
    """Douglas-Peucker。県境は共有しているので、線ごとに処理すれば隙間ができない。"""
    if len(pts) < 3:
        return pts
    (ax, ay), (bx, by) = pts[0], pts[-1]
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    far, at = 0, 0
    for i, (x, y) in enumerate(pts[1:-1], 1):
        d = abs((x - ax) * dy - (y - ay) * dx) / length if length else math.hypot(x - ax, y - ay)
        if d > far:
            far, at = d, i
    if far <= TOLERANCE:
        return [pts[0], pts[-1]]
    return simplify(pts[:at + 1])[:-1] + simplify(pts[at:])


def area(ring):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1]))) / 2


def to_path(rings):
    out = []
    for ring in rings:
        pts = [(round(x), round(y)) for x, y in ring]
        text, prev = f'M{pts[0][0]} {pts[0][1]}l', pts[0]
        steps = []
        for p in pts[1:]:
            if p != prev:
                steps.append(f'{p[0] - prev[0]} {p[1] - prev[1]}')
                prev = p
        out.append(text + ' '.join(steps).replace(' -', '-') + 'z')
    return ''.join(out)


def main(src, dst):
    topo = json.load(open(src))
    (sx, sy), (tx, ty) = topo['transform']['scale'], topo['transform']['translate']
    arcs = []
    for arc in topo['arcs']:
        x = y = 0
        pts = []
        for dx, dy in arc:
            x, y = x + dx, y + dy
            pts.append(project(x * sx + tx, y * sy + ty))
        arcs.append(simplify(pts))

    maps, shapes = {}, {}
    for geo in sorted(topo['objects']['japan']['geometries'], key=lambda g: g['properties']['id']):
        name = geo['properties']['nam_ja']
        polygons = geo['arcs'] if geo['type'] == 'MultiPolygon' else [geo['arcs']]
        rings = []
        for polygon in polygons:
            for indexes in polygon:
                ring = []
                for i in indexes:
                    ring += (arcs[i] if i >= 0 else arcs[~i][::-1])[:-1]
                if len(ring) >= 3 and area(ring) >= MIN_AREA:
                    rings.append(ring)

        rings.sort(key=area, reverse=True)  # 本土を先頭にする

        def within(lon0, lon1, lat0, lat1):
            x0, y1 = project(lon0, lat0)
            x1, y0 = project(lon1, lat1)
            return [r for r in rings if x0 < r[0][0] < x1 and y0 < r[0][1] < y1]

        if name == '沖縄県':
            rings = within(126.6, 128.4, 26, 28)   # 沖縄本島の周辺
            shapes[name] = to_path(rings)
            xs, ys = zip(*(p for r in rings for p in r))
            mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            cx, cy = OKINAWA_CENTER
            rings = [[(cx + (x - mx) * OKINAWA_SCALE, cy + (y - my) * OKINAWA_SCALE) for x, y in r] for r in rings]
        elif name in ('東京都', '鹿児島県'):   # 遠くの離島は省く
            rings = within(128, 141, 30, 40)
            if name == '東京都':
                shapes[name] = to_path(within(138, 141, 35, 37))
        maps[name] = to_path(rings)

    with open(dst, 'w') as f:
        f.write('// tools/build_map_data.py が生成した地図データ。直接編集しないこと。\n'
                '// 出典: 地球地図日本 (国土地理院) を加工\n')
        f.write('window.JAPAN_MAP = ' + json.dumps({'map': maps, 'shape': shapes}, ensure_ascii=False, indent=0) + ';\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
