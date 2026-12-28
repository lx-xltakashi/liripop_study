// 単位の問題のひな形。出題のたびに makeUnitQuestion が数字を変えて問題を作る。
// ひな形は、次の形の問題を返す関数
// q: 問題文（□ が答え）、a: 答えの数、unit: 答えの単位、hint: ヒント、note: 解説
// wrong: 選択式の間違いの選択肢の候補。3つに足りない分は、答えの桁をずらした数でおぎなう
(() => {
  const rand = (min, max) => min + Math.floor(Math.random() * (max - min + 1));
  const pick = items => items[rand(0, items.length - 1)];
  const gcd = (a, b) => b ? gcd(b, a % b) : a;
  // 小数の計算で出る誤差（0.1 + 0.2 = 0.30000000000000004 など）を取りのぞく
  const tidy = n => Number(n.toPrecision(12));
  // 5けた以上の数は、読みやすいように3けたごとに区切る
  const fmt = n => tidy(n).toLocaleString('ja-JP', { maximumFractionDigits: 10, useGrouping: n >= 10000 });

  // かけ算・わり算1回でできる換算。places: もとの数の小数点以下のけた数の候補（マイナスは10倍、100倍…）
  const convert = (from, to, op, rate, places, hint, subject = '') => () => {
    const v = tidy(rand(2, 999) * 10 ** -pick(places));
    const a = tidy(op === '×' ? v * rate : v / rate);
    return {
      q: subject ? `${subject} ${fmt(v)} ${from} の重さ = □ ${to}` : `${fmt(v)} ${from} = □ ${to}`,
      a, unit: to, hint, note: `${fmt(v)} ${op} ${fmt(rate)} = ${fmt(a)}`,
    };
  };

  // 分野ごとのひな形。並び順の番号（0から）を、index.html の出題範囲と保存データで使う
  // 正解率を「分野/分野の中での番号」で記録するので、ひな形を増やすときは各分野の最後に追加する
  const GROUP_NAMES = ['長さ', '重さ', '面積', '体積', '時間', '速さ', '縮尺', '割合', '密度'];
  const GROUPS = [
    // ── 長さ ──
    [
      convert('km', 'm', '×', 1000, [1, 2, 3], '1 km = 1000 m'),
      convert('km', 'cm', '×', 100000, [3, 4], '1 km = 1000 m、1 m = 100 cm'),
      convert('m', 'km', '÷', 1000, [0, -1], '1 km = 1000 m'),
      convert('m', 'mm', '×', 1000, [1, 2], '1 m = 1000 mm'),
      convert('mm', 'm', '÷', 1000, [0, -1, -2], '1 m = 1000 mm'),
      convert('cm', 'km', '÷', 100000, [-1, -2], '1 km = 100,000 cm'),
      () => {
        const x = rand(1, 29) / 10, y = rand(11, 99), z = rand(2, 9);
        const a = tidy(x * 1000 + y + z);
        return { q: `${fmt(x)} km + ${y} m + ${z * 100} cm = □ m`, a, unit: 'm', hint: 'すべて m にそろえる',
          note: `${fmt(x * 1000)} + ${y} + ${z} = ${fmt(a)}`,
          wrong: [x * 100 + y + z, x * 1000 + y + z * 10, x * 1000 + y + z * 100] };
      },
    ],
    // ── 重さ ──
    [
      convert('t', 'kg', '×', 1000, [1, 2, 3], '1 t = 1000 kg'),
      convert('t', 'g', '×', 1000000, [4, 5], '1 t = 1000 kg、1 kg = 1000 g'),
      convert('kg', 't', '÷', 1000, [0, -1], '1 t = 1000 kg'),
      convert('g', 'kg', '÷', 1000, [0, -1], '1 kg = 1000 g'),
      convert('g', 'mg', '×', 1000, [1, 2], '1 g = 1000 mg'),
      convert('mg', 'kg', '÷', 1000000, [-2, -3], '1 g = 1000 mg、1 kg = 1000 g'),
      () => {
        const x = rand(1, 9), y = rand(1, 19) * 5;
        const a = tidy(x * 10 - y / 10);
        return { q: `${fmt(x / 100)} t − ${y * 100} g = □ kg`, a, unit: 'kg', hint: 'すべて kg にそろえる',
          note: `${x * 10} − ${fmt(y / 10)} = ${fmt(a)}`,
          wrong: [x * 100 - y / 10, x * 10 - y / 100, x * 10 + y / 10] };
      },
    ],
    // ── 面積 ──
    [
      convert('m²', 'cm²', '×', 10000, [2, 3], '1 m² は、1辺が 100 cm の正方形の面積'),
      convert('cm²', 'm²', '÷', 10000, [-1, -2], '1 m² は、1辺が 100 cm の正方形の面積'),
      convert('cm²', 'mm²', '×', 100, [1, 2], '1 cm² は、1辺が 10 mm の正方形の面積'),
      convert('mm²', 'cm²', '÷', 100, [0, -1], '1 cm² は、1辺が 10 mm の正方形の面積'),
      convert('a', 'm²', '×', 100, [0, 1, 2], '1 a は、1辺が 10 m の正方形の面積'),
      convert('m²', 'a', '÷', 100, [0, -1], '1 a は、1辺が 10 m の正方形の面積'),
      convert('ha', 'm²', '×', 10000, [1, 2, 3], '1 ha は、1辺が 100 m の正方形の面積'),
      convert('ha', 'a', '×', 100, [1, 2], 'h（ヘクト）は「100倍」という意味'),
      convert('km²', 'ha', '×', 100, [1, 2], '1 km² = 1,000,000 m²、1 ha = 10,000 m²'),
      convert('km²', 'a', '×', 10000, [2, 3], '1 km² = 100 ha、1 ha = 100 a'),
      convert('km²', 'm²', '×', 1000000, [3, 4], '1 km² は、1辺が 1000 m の正方形の面積'),
      convert('m²', 'km²', '÷', 1000000, [-2, -3], '1 km² は、1辺が 1000 m の正方形の面積'),
      () => {
        const x = rand(1, 19), y = rand(2, 19);
        const a = x * 100 + y * 100;
        return { q: `${fmt(x / 100)} ha + ${y} a = □ m²`, a, unit: 'm²', hint: '1 ha = 10,000 m²、1 a = 100 m²',
          note: `${x * 100} + ${y * 100} = ${fmt(a)}`, wrong: [x * 100 + y * 10, x * 10 + y * 100, x * 1000 + y * 100] };
      },
      () => {
        const x = rand(1, 9), y = rand(1, x * 10 - 1);
        const a = (x * 10 - y) * 100;
        return { q: `${fmt(x / 10)} km² − ${y} ha = □ a`, a, unit: 'a', hint: '1 km² = 100 ha、1 ha = 100 a',
          note: `${x * 10} ha − ${y} ha = ${x * 10 - y} ha = ${fmt(a)} a` };
      },
      () => {
        const x = rand(2, 19) * 50, y = rand(2, 19) * 50;
        const a = tidy(x * y / 10000);
        return { q: `たて ${x} m、横 ${y} m の長方形の土地の面積 = □ ha`, a, unit: 'ha', hint: '1 ha = 10,000 m²',
          note: `${x} × ${y} = ${fmt(x * y)} m² = ${fmt(a)} ha` };
      },
    ],
    // ── 体積・容積 ──
    [
      convert('L', 'cm³', '×', 1000, [1, 2, 3], '1 L は、1辺が 10 cm の立方体の体積'),
      convert('L', 'dL', '×', 10, [1, 2], 'd（デシ）は「10分の1」という意味'),
      convert('dL', 'mL', '×', 100, [1, 2], '1 L = 10 dL = 1000 mL'),
      convert('cm³', 'dL', '÷', 100, [0, -1], '1 L = 10 dL = 1000 cm³'),
      convert('m³', 'L', '×', 1000, [2, 3], '1 m³ = 1,000,000 cm³、1 L = 1000 cm³'),
      convert('L', 'm³', '÷', 1000, [0, -1], '1 m³ = 1,000,000 cm³、1 L = 1000 cm³'),
      convert('m³', 'cm³', '×', 1000000, [4, 5], '1 m³ は、1辺が 100 cm の立方体の体積'),
      convert('m³', 'dL', '×', 10000, [3, 4], '1 m³ = 1000 L、1 L = 10 dL'),
      convert('mL', 'm³', '÷', 1000000, [-2, -3], '1 m³ = 1000 L、1 L = 1000 mL'),
      convert('kL', 'm³', '×', 1, [1, 2], '1 kL = 1000 L。1 m³ は何 L？'),
      () => {
        const x = rand(1, 29), y = rand(2, 9), z = rand(1, 9) * 10;
        const a = x * 100 + y * 100 + z;
        return { q: `${fmt(x / 10)} L + ${y} dL + ${z} cm³ = □ mL`, a, unit: 'mL',
          hint: '1 L = 1000 mL、1 dL = 100 mL、1 cm³ = 1 mL', note: `${x * 100} + ${y * 100} + ${z} = ${fmt(a)}`,
          wrong: [x * 100 + y * 10 + z, x * 100 + y * 100 + z * 10, x * 10 + y * 100 + z] };
      },
      () => {
        const x = rand(1, 9), y = rand(1, x * 10 - 1);
        const a = (x * 10 - y) * 10;
        return { q: `${fmt(x / 100)} m³ − ${y} L = □ dL`, a, unit: 'dL', hint: '1 m³ = 1000 L、1 L = 10 dL',
          note: `${x * 10} L − ${y} L = ${x * 10 - y} L = ${a} dL` };
      },
      convert('cm³', 'kg', '÷', 1000, [0, -1], '水 1 cm³ の重さは 1 g', '水'),
      convert('m³', 'kg', '×', 1000, [2, 3], '水 1 L の重さは 1 kg。1 m³ = 1000 L', '水'),
      convert('dL', 'g', '×', 100, [1, 2], '水 1 cm³ の重さは 1 g。1 dL = 100 cm³', '水'),
    ],
    // ── 時間 ──
    [
      () => {
        const x = rand(1, 39) / 20, a = tidy(x * 1440);
        return { q: `${fmt(x)} 日 = □ 分`, a, unit: '分', hint: '1日 = 24時間、1時間 = 60分',
          note: `24 × 60 × ${fmt(x)} = ${fmt(a)}`, wrong: [x * 24, x * 600, x * 1000, x * 3600] };
      },
      () => {
        const x = rand(3, 79) / 20, a = tidy(x * 60);
        return { q: `${fmt(x)} 時間 = □ 分`, a, unit: '分', hint: '1時間 = 60分',
          note: `${fmt(x)} × 60 = ${fmt(a)}`, wrong: [x * 100, Math.floor(x) * 60 + (x % 1) * 100, x * 50, x * 24] };
      },
      () => {
        const h = rand(1, 5), m = rand(1, 19) * 3, a = tidy(h + m / 60);
        return { q: `${h} 時間 ${m} 分 = □ 時間`, a, unit: '時間', hint: `${m}分は、60分の何倍？`,
          note: `${m} ÷ 60 = ${fmt(m / 60)} → ${fmt(a)}時間`, wrong: [h + m / 100, h + m / 50, h + m / 10, h + m / 30] };
      },
      () => {
        const a = rand(3, 79) / 20, s = tidy(a * 3600);
        return { q: `${fmt(s)} 秒 = □ 時間`, a, unit: '時間', hint: '1時間 = 60分、1分 = 60秒',
          note: `${fmt(s)} ÷ 3600 = ${fmt(a)}`, wrong: [s / 1000, s / 600, s / 60, s / 2400] };
      },
      () => {
        const h = rand(1, 4), m = rand(2, 58), s = rand(1, 11) * 5, a = h * 3600 + m * 60 + s;
        return { q: `${h} 時間 ${m} 分 ${s} 秒 = □ 秒`, a, unit: '秒', hint: '1時間 = 3600秒、1分 = 60秒',
          note: `${h * 3600} + ${m * 60} + ${s} = ${fmt(a)}`,
          wrong: [h * 600 + m * 60 + s, h * 3600 + m * 100 + s, h * 60 + m * 60 + s, h * 1000 + m * 60 + s] };
      },
      () => {
        const d = pick([3, 4, 5, 6, 8, 12, 15, 20]);
        let n;
        do n = rand(1, d * 2 - 1); while (gcd(n, d) !== 1);
        const a = tidy(60 * n / d);
        return { q: `${n}/${d} 時間 = □ 分`, a, unit: '分', hint: '1時間 = 60分',
          note: `60 × ${n}/${d} = ${fmt(a)}`, wrong: [100 * n / d, 24 * n / d, 50 * n / d, a + 5, a + 10] };
      },
    ],
    // ── 速さ・1分あたりの量 ──
    [
      () => {
        const v = rand(2, 80) / 2, a = tidy(v * 3.6);
        return { q: `秒速 ${fmt(v)} m = 時速 □ km`, a, unit: 'km', hint: '1時間 = 3600秒、1 km = 1000 m',
          note: `${fmt(v)} × 3600 = ${fmt(v * 3600)} m = ${fmt(a)} km`, wrong: [v * 0.06, v * 6, v * 0.6, v * 36] };
      },
      () => {
        const a = rand(4, 80) / 2, v = tidy(a * 3.6);
        return { q: `時速 ${fmt(v)} km = 秒速 □ m`, a, unit: 'm', hint: '1 km = 1000 m、1時間 = 3600秒',
          note: `${fmt(v * 1000)} ÷ 3600 = ${fmt(a)}`, wrong: [a * 60, a * 0.6, a * 6, a * 10] };
      },
      () => {
        const v = rand(8, 80) * 5, a = tidy(v * 0.06);
        return { q: `分速 ${v} m = 時速 □ km`, a, unit: 'km', hint: '1時間 = 60分、1 km = 1000 m',
          note: `${v} × 60 = ${fmt(v * 60)} m = ${fmt(a)} km`, wrong: [v * 0.6, v * 0.1, v * 0.006, v * 0.36] };
      },
      () => {
        const v = rand(1, 40) * 3, a = v * 50 / 3;
        return { q: `時速 ${v} km = 分速 □ m`, a, unit: 'm', hint: '1 km = 1000 m、1時間 = 60分',
          note: `${fmt(v * 1000)} ÷ 60 = ${fmt(a)}`, wrong: [a / 10, a * 6, v * 60, v * 10] };
      },
      () => {
        const a = rand(5, 60), v = tidy(a * 0.06);
        return { q: `分速 ${fmt(v)} km = 秒速 □ m`, a, unit: 'm', hint: '1 km = 1000 m、1分 = 60秒',
          note: `${fmt(v * 1000)} ÷ 60 = ${a}`, wrong: [a * 10, a / 10, v * 60, v * 10] };
      },
      () => {
        const v = rand(11, 150) / 10, a = tidy(v * 60);
        return { q: `秒速 ${fmt(v)} m = 分速 □ m`, a, unit: 'm', hint: '1分 = 60秒',
          note: `${fmt(v)} × 60 = ${fmt(a)}`, wrong: [v * 6, v * 100, v * 3.6, v * 600] };
      },
      () => {
        const a = rand(3, 80) * 5, v = tidy(a * 0.06);
        return { q: `毎分 ${fmt(v)} L = 毎秒 □ cm³`, a, unit: 'cm³', hint: '1 L = 1000 cm³、1分 = 60秒',
          note: `${fmt(v * 1000)} ÷ 60 = ${a}`, wrong: [a / 10, a * 10, v * 60, a * 6] };
      },
      () => {
        const v = rand(2, 80) * 5, a = tidy(v * 0.06);
        return { q: `毎秒 ${v} mL = 毎分 □ L`, a, unit: 'L', hint: '1分 = 60秒、1 L = 1000 mL',
          note: `${v} × 60 = ${fmt(v * 60)} mL = ${fmt(a)} L`, wrong: [a * 10, a / 10, v / 10, a * 60] };
      },
    ],
    // ── 地図の縮尺 ──
    [
      () => {
        const s = pick([10000, 20000, 25000, 50000]), c = rand(3, 40) / 2, a = tidy(c * s / 100000);
        return { q: `縮尺 1/${fmt(s)} の地図で ${fmt(c)} cm の長さは、実際には □ km`, a, unit: 'km',
          hint: `実際の長さは ${fmt(s)}倍。1 km = 100,000 cm`, note: `${fmt(c)} × ${fmt(s)} = ${fmt(c * s)} cm = ${fmt(a)} km` };
      },
      () => {
        const s = pick([10000, 20000, 25000, 50000]), a = rand(3, 40) / 2, km = tidy(a * s / 100000);
        return { q: `実際の ${fmt(km)} km は、縮尺 1/${fmt(s)} の地図では □ cm`, a, unit: 'cm',
          hint: '1 km = 100,000 cm', note: `${fmt(km * 100000)} ÷ ${fmt(s)} = ${fmt(a)}` };
      },
      () => {
        const s = pick([10000, 20000, 25000, 50000]), c = rand(2, 30), k = s / 100000, a = tidy(c * k * k);
        return { q: `縮尺 1/${fmt(s)} の地図で ${c} cm² の土地は、実際には □ km²`, a, unit: 'km²',
          hint: `地図の 1 cm は実際の ${fmt(k)} km。面積は ${fmt(k)} × ${fmt(k)} で考える`,
          note: `1 cm² → ${fmt(k * k)} km² なので、${fmt(k * k)} × ${c} = ${fmt(a)}`, wrong: [c * k] };
      },
    ],
    // ── 割合 ──
    [
      () => {
        const a = rand(11, 999) / 10;
        return { q: `${fmt(a / 100)} を百分率で表すと □ %`, a, unit: '%', hint: '1 = 100 %',
          note: `${fmt(a / 100)} × 100 = ${fmt(a)}` };
      },
      () => {
        const v = rand(11, 1999) / 10, a = tidy(v / 100);
        return { q: `${fmt(v)} % を小数で表すと □`, a, unit: '', hint: '1 % = 0.01', note: `${fmt(v)} ÷ 100 = ${fmt(a)}` };
      },
      () => {
        const x = rand(1, 9), y = rand(1, 9), a = x * 10 + y;
        return { q: `${x} 割 ${y} 分 = □ %`, a, unit: '%', hint: '1割 = 10 %、1分 = 1 %', note: `${x * 10} + ${y} = ${a}`,
          wrong: [a / 10, a * 10, x + y, y * 10 + x, x * 10 + y / 10] };
      },
      () => {
        const x = rand(1, 9), y = rand(1, 9), z = rand(1, 9), a = tidy(x / 10 + y / 100 + z / 1000);
        return { q: `${x} 割 ${y} 分 ${z} 厘 を小数で表すと □`, a, unit: '', hint: '1割 = 0.1、1分 = 0.01、1厘 = 0.001',
          note: `${x / 10} + ${y / 100} + ${z / 1000} = ${fmt(a)}` };
      },
      () => {
        const d = pick([4, 5, 8, 16, 20, 25, 40]);
        let n;
        do n = rand(1, d - 1); while (gcd(n, d) !== 1);
        const a = tidy(100 * n / d);
        return { q: `${n}/${d} を百分率で表すと □ %`, a, unit: '%', hint: '分数を小数になおして、100倍する',
          note: `${n} ÷ ${d} = ${fmt(n / d)} → ${fmt(a)} %`, wrong: [a / 10, 100 - a, 60 * n / d, a / 100, a * 10] };
      },
      () => {
        const base = rand(3, 50) * 100, p = rand(1, 19) * 5, a = base * p / 100;
        return { q: `${fmt(base)} 円の ${p} % = □ 円`, a, unit: '円', hint: `${p} % = ${fmt(p / 100)}`,
          note: `${fmt(base)} × ${fmt(p / 100)} = ${fmt(a)}`, wrong: [base - a, a * 10, base - p, base + a] };
      },
      () => {
        const base = rand(3, 60) / 10, p = rand(1, 9), a = tidy(base * p * 100);
        return { q: `${fmt(base)} kg の ${p} 割 = □ g`, a, unit: 'g', hint: `1 kg = 1000 g、${p}割 = ${p / 10}`,
          note: `${fmt(base * 1000)} × ${p / 10} = ${fmt(a)}`, wrong: [a / 10, a * 10, base * 1000 - a, a / 100] };
      },
      () => {
        const base = rand(6, 50) * 100, a = rand(2, 95), x = base * a / 100;
        return { q: `${fmt(x)} g は、${fmt(base / 1000)} kg の □ %`, a, unit: '%', hint: '単位を g にそろえて、もとにする量でわる',
          note: `${fmt(x)} ÷ ${fmt(base)} = ${fmt(a / 100)} → ${a} %`, wrong: [a / 10, 100 - a, a * 10, a / 100] };
      },
      () => {
        const base = rand(3, 40) * 200, p = rand(1, 15) * 5, a = base * (100 - p) / 100;
        const rate = [Math.floor(p / 10) && `${Math.floor(p / 10)} 割`, p % 10 && '5 分'].filter(Boolean).join(' ');
        return { q: `定価 ${fmt(base)} 円の ${rate}引き = □ 円`, a, unit: '円', hint: `${rate}引きは、定価の ${fmt(1 - p / 100)}倍`,
          note: `${fmt(base)} × (1 − ${fmt(p / 100)}) = ${fmt(a)}`, wrong: [base - a, base + base * p / 100, base - p, base * (1 - p / 1000)] };
      },
      () => {
        const a = rand(2, 40) * 100, p = rand(1, 19) * 5, x = a * p / 100;
        return { q: `□ 円の ${p} % は ${fmt(x)} 円`, a, unit: '円', hint: `□ × ${fmt(p / 100)} = ${fmt(x)}`,
          note: `${fmt(x)} ÷ ${fmt(p / 100)} = ${fmt(a)}`, wrong: [a * 10, a + x, a * 2, a + 100] };
      },
      () => {
        const c = rand(2, 25), w = rand(2, 20) * 50, a = c * w / 100;
        return { q: `${c} % の食塩水 ${fmt(w)} g にとけている食塩 = □ g`, a, unit: 'g', hint: `食塩水の重さの ${fmt(c / 100)}倍`,
          note: `${fmt(w)} × ${fmt(c / 100)} = ${fmt(a)}`, wrong: [a * 10, a / 10, w - a] };
      },
    ],
    // ── 密度・人口密度 ──
    [
      () => {
        const a = rand(5, 200) / 10, v = rand(2, 40) * 5, w = tidy(a * v);
        return { q: `体積 ${v} cm³、重さ ${fmt(w)} g の物の密度 = □ g/cm³`, a, unit: 'g/cm³', hint: '密度は、1 cm³ あたりの重さ',
          note: `${fmt(w)} ÷ ${v} = ${fmt(a)}` };
      },
      () => {
        const d = rand(5, 200) / 10, v = rand(2, 40) * 50, a = tidy(d * v / 1000);
        return { q: `密度 ${fmt(d)} g/cm³ の物 ${fmt(v)} cm³ の重さ = □ kg`, a, unit: 'kg', hint: '重さ = 密度 × 体積。1 kg = 1000 g',
          note: `${fmt(d)} × ${fmt(v)} = ${fmt(d * v)} g = ${fmt(a)} kg` };
      },
      () => {
        const d = rand(5, 200) / 10, a = rand(2, 40) * 5, w = tidy(d * a);
        return { q: `密度 ${fmt(d)} g/cm³ の物 ${fmt(w)} g の体積 = □ cm³`, a, unit: 'cm³', hint: '体積 = 重さ ÷ 密度',
          note: `${fmt(w)} ÷ ${fmt(d)} = ${a}`, wrong: [a * 10, a / 10, a * 2, a / 2] };
      },
      () => {
        const d = rand(15, 35) / 10, v = rand(2, 60) / 10, a = tidy(d * v);
        return { q: `密度 ${fmt(d)} g/cm³ の石 ${fmt(v)} m³ の重さ = □ t`, a, unit: 't', hint: '1 m³ = 1,000,000 cm³、1 t = 1,000,000 g',
          note: `1 g/cm³ = 1 t/m³ なので、${fmt(d)} × ${fmt(v)} = ${fmt(a)}` };
      },
      convert('g/cm³', 'kg/m³', '×', 1000, [1, 2], '1 m³ = 1,000,000 cm³、1 kg = 1000 g'),
      convert('kg/m³', 'g/cm³', '÷', 1000, [0, -1], '1 m³ = 1,000,000 cm³、1 kg = 1000 g'),
      () => {
        const a = rand(2, 120) * 50, area = rand(2, 150), p = a * area;
        return { q: `面積 ${area} km²、人口 ${fmt(p)} 人の市の人口密度 = □ 人/km²`, a, unit: '人/km²', hint: '人口密度は、1 km² あたりの人数',
          note: `${fmt(p)} ÷ ${area} = ${fmt(a)}`, wrong: [a * 10, a / 10, a * 2, a / 2] };
      },
      () => {
        const d = rand(2, 120) * 50, area = rand(2, 150), a = d * area;
        return { q: `人口密度 ${fmt(d)} 人/km²、面積 ${area} km² の市の人口 = □ 人`, a, unit: '人', hint: '人口 = 人口密度 × 面積',
          note: `${fmt(d)} × ${area} = ${fmt(a)}`, wrong: [a * 10, a / 10, a * 2, a / 2] };
      },
      () => {
        const d = rand(2, 120) * 50, a = rand(2, 150), p = d * a;
        return { q: `人口密度 ${fmt(d)} 人/km²、人口 ${fmt(p)} 人の市の面積 = □ km²`, a, unit: 'km²', hint: '面積 = 人口 ÷ 人口密度',
          note: `${fmt(p)} ÷ ${fmt(d)} = ${a}`, wrong: [a * 10, a / 10, a * 2, a / 2] };
      },
      () => {
        const a = rand(5, 150) * 20, ha = rand(3, 60) * 50, p = a * ha / 100;
        return { q: `面積 ${fmt(ha)} ha、人口 ${fmt(p)} 人の町の人口密度 = □ 人/km²`, a, unit: '人/km²', hint: '1 km² = 100 ha。面積を km² になおす',
          note: `${fmt(ha)} ha = ${fmt(ha / 100)} km²、${fmt(p)} ÷ ${fmt(ha / 100)} = ${fmt(a)}`, wrong: [a * 10, a / 10, a / 100, a * 100] };
      },
      () => {
        const a = rand(2, 60) * 100, area = rand(4, 60) * 5, p = tidy(a * area / 10000);
        return { q: `面積 ${area} km²、人口 ${fmt(p)} 万人の市の人口密度 = □ 人/km²`, a, unit: '人/km²', hint: '1万人 = 10,000人',
          note: `${fmt(p * 10000)} ÷ ${area} = ${fmt(a)}`, wrong: [a * 10, a / 10, a * 2, a / 2] };
      },
    ],
  ];
  const TEMPLATES = GROUPS.flat();

  function shuffle(items) {
    const arr = [...items];
    for (let i = arr.length - 1; i > 0; i--) {
      const j = rand(0, i);
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  // 正解と重ならず、小数点以下が長すぎない選択肢を3つ選ぶ
  function chooseWrong(a, candidates = []) {
    const usable = candidates.map(tidy).filter(n => n > 0 && tidy(n * 10000) % 1 === 0);
    const shifted = [0.001, 0.01, 0.1, 10, 100, 1000].map(f => tidy(a * f));
    return [...new Set([...shuffle(usable), ...shuffle(shifted)])].filter(n => n !== a).slice(0, 3);
  }

  // 選んだ分野がどれも出るように、各分野から順番に1つずつ選ぶ。ひな形の番号の配列を返す
  // groupIds が空なら全分野。ひな形を使い切ったら、同じひな形をもう一度使う（数字は変わる）
  window.pickUnitTemplates = (count, groupIds) => {
    const targets = groupIds.length ? groupIds.map(id => GROUPS[id]) : GROUPS;
    const groups = shuffle(targets).map(shuffle);
    const picked = Array.from({ length: count }, (_, i) => {
      const group = groups[i % groups.length];
      return group[Math.floor(i / groups.length) % group.length];
    });
    return shuffle(picked).map(template => TEMPLATES.indexOf(template));
  };

  // 正解率の記録に使う名前（例: 長さ/0）
  window.unitTemplateId = template => {
    const group = GROUPS.findIndex(g => g.includes(TEMPLATES[template]));
    return `${GROUP_NAMES[group]}/${GROUPS[group].indexOf(TEMPLATES[template])}`;
  };

  window.UNIT_TEMPLATE_COUNT = TEMPLATES.length;
  window.shuffle = shuffle;
  window.formatNumber = fmt;
  // template: ひな形の番号（復習で、同じ種類の問題を数字を変えて出すために使う）
  window.makeUnitQuestion = template => {
    const question = TEMPLATES[template]();
    return { ...question, template, wrong: chooseWrong(question.a, question.wrong) };
  };
})();
