"""世界の国の地図データ (../social/countries/map-data.js) を作る。

  curl -O https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries_jpn.geojson
  python3 tools/build_world_map_data.py ne_10m_admin_0_countries_jpn.geojson social/countries/country-data.js social/countries/map-data.js

出典: Natural Earth (パブリックドメイン)。国境が日本の立場に沿った版を使う。
"""
import json
import math
import re
import sys

LEFT = -28            # 日本を中央寄りに置くため、大西洋の西経28度を地図の左右の端にする
UNIT = 100            # 地図の1度あたりの座標の大きさ
MAP_TOLERANCE = 6     # 地図で、これより細かい海岸線や国境の凹凸は省く
MAP_MIN_AREA = 60     # 地図で、これより小さい島は省く
FOCUS_REACH = 800     # 地図を拡大するとき、本土からこの距離までの島を国の範囲に含める
SHAPE_SIZE = 1000     # 国の形の、長いほうの辺の大きさ
SHAPE_TOLERANCE = 1.6
SHAPE_MIN_AREA = 12
SHAPE_REACH = 0.6     # 本土からこの割合 (本土の大きさ比) より離れた島や海外領土は、国の形に含めない

CODES = {'XKX': 'KOS', 'SSD': 'SDS'}  # 国クイズの国コード → Natural Earth のコード

# 形に含める範囲 [西, 南, 東, 北]。島が離れていて自動では決めにくい国だけ指定する (東経は180を超えてよい)
SHAPE_BOUNDS = {
    'USA': [-126, 24, -66, 50],      # アラスカ・ハワイを除く
    'NOR': [3, 57, 32, 72],
    'ECU': [-82, -6, -75, 2],
    'CHL': [-77, -57, -66, -17],
    'JPN': [128, 30, 150, 46],
    'NZL': [165, -48, 179.5, -34],
    'PRT': [-10, 36, -6, 43],
    'ESP': [-10, 35.8, 5, 44],
    'SYC': [55.2, -4.9, 56.1, -4.1],
    'PLW': [134.2, 6.8, 134.9, 8.3],
}
# 島々の広がり全体を形として見せる国
ARCHIPELAGOS = {'IDN', 'PHL', 'SLB', 'VUT', 'FJI', 'TON', 'CPV', 'BHS', 'COM', 'STP', 'ATG', 'KNA', 'VCT', 'TTO', 'MYS',
                'WSM', 'GRD', 'DNK', 'MLT'}
# 小さな環礁が散らばり、点にしか見えない国。形のクイズには出さない
NO_SHAPE = {'MDV', 'KIR', 'MHL', 'FSM', 'TUV', 'COK'}


def map_xy(lon, lat):
    """ミラー図法。高緯度が広がりすぎず、見なれた形になる。"""
    y = 1.25 * math.log(math.tan(math.pi / 4 + 0.4 * math.radians(lat)))
    return (lon - LEFT) * UNIT, -math.degrees(y) * UNIT


def simplify(pts, tolerance):
    """Douglas-Peucker。"""
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        s, e = stack.pop()
        (ax, ay), (bx, by) = pts[s], pts[e]
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        far, at = tolerance, 0
        for i in range(s + 1, e):
            x, y = pts[i]
            d = abs((x - ax) * dy - (y - ay) * dx) / length if length else math.hypot(x - ax, y - ay)
            if d > far:
                far, at = d, i
        if at:
            keep[at] = True
            stack += [(s, at), (at, e)]
    return [p for p, k in zip(pts, keep) if k]


def area(ring):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1]))) / 2


def bounds(ring):
    xs, ys = zip(*ring)
    return min(xs), min(ys), max(xs), max(ys)


def within(box, limit):
    return box[0] >= limit[0] and box[1] >= limit[1] and box[2] <= limit[2] and box[3] <= limit[3]


def clip(ring, edge, keep_right):
    """経度 edge の線で切り、片側だけを残す (Sutherland-Hodgman)。"""
    out = []
    inside = (lambda p: p[0] >= edge) if keep_right else (lambda p: p[0] <= edge)
    for a, b in zip(ring[-1:] + ring[:-1], ring):
        if inside(a) != inside(b):
            t = (edge - a[0]) / (b[0] - a[0])
            out.append((edge, a[1] + t * (b[1] - a[1])))
        if inside(b):
            out.append(b)
    return out


def split_at_edge(ring):
    """地図の左右の端をまたぐ陸地を分ける。左側に来る部分は360度足して右端へ送る。"""
    west, _, east, _ = bounds(ring)
    if west >= LEFT:
        return [ring]
    if east <= LEFT:
        return [[(x + 360, y) for x, y in ring]]
    return [clip(ring, LEFT, True), [(x + 360, y) for x, y in clip(ring, LEFT, False)]]


def chains(rings):
    """隣どうしの国が共有する国境を同じ線として間引けるよう、分かれ目の点を集める。

    国ごとに間引く点が変わると国境に隙間ができるので、つながり方が変わる点は必ず残す。
    """
    around = {}
    for ring in rings:
        for a, p, b in zip(ring[-1:] + ring[:-1], ring, ring[1:] + ring[:1]):
            around.setdefault(p, set()).update((a, b))
    return {p for p, near in around.items() if len(near) > 2}


def simplify_ring(ring, tolerance, nodes=frozenset()):
    cuts = [i for i, p in enumerate(ring) if p in nodes]
    if len(cuts) < 2:
        # 分かれ目がない島は、いちばん離れた2点で分ける。始点は、共有する輪 (レソトなど) でも同じになるように選ぶ
        a = cuts[0] if cuts else ring.index(min(ring))
        b = max(range(len(ring)), key=lambda i: (math.dist(ring[a], ring[i]), ring[i]))
        cuts = sorted({a, b})
    ring = ring[cuts[0]:] + ring[:cuts[0]]
    cuts = [c - cuts[0] for c in cuts] + [len(ring)]
    ring = ring + ring[:1]
    out = []
    for s, e in zip(cuts, cuts[1:]):
        part = ring[s:e + 1]
        # 向きが逆の隣国と同じ結果になるよう、そろえてから間引く
        flip = part[0] > part[-1]
        part = simplify(part[::-1] if flip else part, tolerance)
        out += (part[::-1] if flip else part)[:-1]
    return out


def to_path(rings):
    out = []
    for ring in rings:
        pts = [(round(x), round(y)) for x, y in ring]
        steps, prev = [], pts[0]
        for p in pts[1:]:
            if p != prev:
                steps.append(f'{p[0] - prev[0]} {p[1] - prev[1]}')
                prev = p
        out.append(f'M{pts[0][0]} {pts[0][1]}l' + (' '.join(steps) or '0 0').replace(' -', '-') + 'z')
    return ''.join(out)


def make_shape(code, rings):
    """国の形。国の中心を基準にした正積図法で描き、大きさをそろえる。"""
    biggest = max(rings, key=area)
    center = sum(bounds(biggest)[::2]) / 2
    # 日付変更線をまたぐ国 (ロシア、フィジーなど) を1つにつなげる
    turns = [round((center - bounds(r)[0]) / 360) * 360 for r in rings]
    rings = [[(x + turn, y) for x, y in r] for r, turn in zip(rings, turns)]
    if code in SHAPE_BOUNDS:
        rings = [r for r in rings if within(bounds(r), SHAPE_BOUNDS[code])]
    elif code not in ARCHIPELAGOS:
        w, s, e, n = bounds(max(rings, key=area))
        reach = max(e - w, n - s) * SHAPE_REACH
        rings = [r for r in rings if within(bounds(r), (w - reach, s - reach, e + reach, n + reach))]

    boxes = [bounds(r) for r in rings]
    lon0 = math.radians((min(b[0] for b in boxes) + max(b[2] for b in boxes)) / 2)
    lat0 = math.radians((min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2)

    def project(lon, lat):  # ランベルト正積方位図法
        lon, lat = math.radians(lon) - lon0, math.radians(lat)
        c = math.sin(lat0) * math.sin(lat) + math.cos(lat0) * math.cos(lat) * math.cos(lon)
        k = math.sqrt(2 / (1 + c))
        return (k * math.cos(lat) * math.sin(lon),
                -k * (math.cos(lat0) * math.sin(lat) - math.sin(lat0) * math.cos(lat) * math.cos(lon)))

    rings = [[project(*p) for p in r] for r in rings]
    boxes = [bounds(r) for r in rings]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    scale = SHAPE_SIZE / max(max(b[2] for b in boxes) - x0, max(b[3] for b in boxes) - y0)
    rings = sorted(([((x - x0) * scale, (y - y0) * scale) for x, y in r] for r in rings), key=area, reverse=True)
    # 小さな島だけの国は、省くと何も残らないので残す
    limit = 0 if code in ARCHIPELAGOS else SHAPE_MIN_AREA
    rings = [r for i, r in enumerate(rings) if i == 0 or area(r) >= limit]
    return to_path(simplify_ring(r, SHAPE_TOLERANCE) for r in rings)


def make_focus(parts):
    """遠くの島や海外領土を除いた国の範囲 [x, y, 幅, 高さ]。parts は大きい順。"""
    w, n, e, s = bounds(parts[0])
    limit = (w - FOCUS_REACH, n - FOCUS_REACH, e + FOCUS_REACH, s + FOCUS_REACH)
    boxes = [b for b in map(bounds, parts) if within(b, limit)]
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    return [round(v, 1) for v in (x, y, max(b[2] for b in boxes) - x, max(b[3] for b in boxes) - y)]


def main(src, country_data, dst):
    codes = re.findall(r"^\s+\['([A-Z]{3})'", open(country_data).read(), re.M)
    countries = {}
    for feature in json.load(open(src))['features']:
        geo = feature['geometry']
        polygons = geo['coordinates'] if geo['type'] == 'MultiPolygon' else [geo['coordinates']]
        code = feature['properties']['ADM0_A3']
        # 輪の最後の点は最初の点と同じなので除く
        countries.setdefault(code, []).extend([tuple(p[:2]) for p in ring[:-1]] for polygon in polygons for ring in polygon)
    del countries['ATA']  # 南極大陸

    quiz = {CODES.get(code, code): code for code in codes}
    nodes = chains(ring for rings in countries.values() for ring in rings)
    nodes = {map_xy(*p) for p in nodes} | {map_xy(x + 360, y) for x, y in nodes}

    maps, shapes, focus, others = {}, {}, {}, []
    for ne_code, rings in countries.items():
        code = quiz.get(ne_code)
        parts = [[map_xy(*p) for p in part] for ring in rings for part in split_at_edge(ring) if len(part) >= 3]
        parts.sort(key=area, reverse=True)  # 本土を先頭にする
        # 小さな島国は、省くと地図から消えるので、国の大きさに合わせて残す
        limit = min(MAP_MIN_AREA, area(parts[0]) * 0.05) if code else MAP_MIN_AREA
        big = [p for p in parts if area(p) >= limit]
        lines = []
        for part in big:
            line = simplify_ring(part, MAP_TOLERANCE, nodes)
            lines.append(line if len(line) >= 3 and area(line) else part)
        if code:
            maps[code] = to_path(lines)
            focus[code] = make_focus(big)
            if code not in NO_SHAPE:
                shapes[code] = make_shape(code, rings)
        else:
            others += lines

    missing = set(codes) - set(maps)
    if missing:
        sys.exit(f'地図データにない国: {missing}')
    data = {'map': {c: maps[c] for c in codes}, 'others': to_path(others), 'focus': focus, 'shape': {c: shapes[c] for c in codes if c in shapes}}
    with open(dst, 'w') as f:
        f.write('// tools/build_world_map_data.py が生成した地図データ。直接編集しないこと。\n'
                '// 出典: Natural Earth を加工。others はクイズに出さない地域\n')
        f.write('window.WORLD_MAP = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
