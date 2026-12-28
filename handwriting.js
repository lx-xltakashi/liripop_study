// 手書き文字の描画と画像認識（都道府県・漢字クイズ共通）
// 書いた字を 64x64 の画像にし、線の向きの分布 (8方向 x 8x8マス) から文字を分類する。
// 計算は tools/train_kanji_model.c と一致させること。
// ink = [線, …]、線 = [[x, y], …]（座標は 0〜1）
window.Handwriting = (() => {
  const IMG = 64;

  function drawInk(canvas, ink, lineWidth) {
    const ctx = canvas.getContext('2d');
    const size = canvas.width;
    ctx.clearRect(0, 0, size, size);
    ctx.lineWidth = lineWidth * size;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.strokeStyle = '#17324d';
    ink.forEach(line => {
      ctx.beginPath();
      ctx.moveTo(line[0][0] * size, line[0][1] * size);
      line.forEach(([x, y]) => ctx.lineTo(x * size, y * size));
      ctx.stroke();
    });
  }

  function loadModel(m) {
    const bytes = text => Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer;
    const floats = text => new Float32Array(bytes(text));
    return {
      chars: [...m.chars], hidden: m.hidden,
      w1: new Int8Array(bytes(m.w1)), s1: floats(m.w1Scale), b1: floats(m.b1),
      w2: new Int8Array(bytes(m.w2)), s2: floats(m.w2Scale), b2: floats(m.b2),
    };
  }

  // 位置と大きさをそろえて画像にする
  function renderInk(ink) {
    const points = ink.flat().map(([x, y]) => [x * 96, y * 96]);
    const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const w = Math.max(x1 - x0, 1), h = Math.max(y1 - y0, 1), long = Math.max(w, h);
    const kx = 56 * Math.sqrt(w / long) / w, ky = 56 * Math.sqrt(h / long) / h;
    const fit = ([x, y]) => [
      ((x * 96 - (x0 + x1) / 2) * kx + IMG / 2) / IMG,
      ((y * 96 - (y0 + y1) / 2) * ky + IMG / 2) / IMG,
    ];
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = IMG;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    drawInk(canvas, ink.map(line => line.map(fit)), 3 / IMG);
    const rgba = ctx.getImageData(0, 0, IMG, IMG).data;
    return Float32Array.from({ length: IMG * IMG }, (_, i) => rgba[i * 4 + 3] / 255);
  }

  function extractFeatures(im) {
    const N = IMG, blur = new Float32Array(N * N), out = new Float32Array(512);
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x;
      blur[i] = (4 * im[i] + 2 * (im[i - 1] + im[i + 1] + im[i - N] + im[i + N])
        + im[i - N - 1] + im[i - N + 1] + im[i + N - 1] + im[i + N + 1]) / 16;
    }
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x, b = blur;
      const gx = b[i - N + 1] + 2 * b[i + 1] + b[i + N + 1] - b[i - N - 1] - 2 * b[i - 1] - b[i + N - 1];
      const gy = b[i + N - 1] + 2 * b[i + N] + b[i + N + 1] - b[i - N - 1] - 2 * b[i - N] - b[i - N + 1];
      const mag = Math.hypot(gx, gy);
      if (mag < 1e-4) continue;
      let angle = Math.atan2(gy, gx) * 4 / Math.PI;
      if (angle < 0) angle += 8;
      const d = Math.floor(angle), fd = angle - d;
      const cx = (x + 0.5) / 8 - 0.5, cy = (y + 0.5) / 8 - 0.5;
      const ix = Math.floor(cx), iy = Math.floor(cy);
      for (let j = 0; j < 2; j++) for (let k = 0; k < 2; k++) {
        const X = ix + k, Y = iy + j;
        if (X < 0 || Y < 0 || X > 7 || Y > 7) continue;
        const weight = mag * (k ? cx - ix : 1 - cx + ix) * (j ? cy - iy : 1 - cy + iy);
        const cell = (Y * 8 + X) * 8;
        out[cell + d % 8] += weight * (1 - fd);
        out[cell + (d + 1) % 8] += weight * fd;
      }
    }
    const scale = 16 / Math.sqrt(out.reduce((sum, v) => sum + v, 0) + 1e-6);
    return out.map(v => Math.sqrt(v) * scale);
  }

  function dense(input, weights, scales, biases) {
    const n = input.length;
    return biases.map((bias, row) => {
      let sum = 0;
      for (let i = 0, w = row * n; i < n; i++, w++) sum += weights[w] * input[i];
      return sum * scales[row] + bias;
    });
  }

  // modelData: kanji-model.js のデータ
  // gap: 1位とのスコア差がこれ以内なら、書けていると判定する
  // similar: 似た字の組（'埼崎 大犬'）。似た字に similarGap より大きく負けていたら、別の字とみなす
  function createRecognizer(modelData, { gap, similar, similarGap }) {
    let model = null;
    const pairs = similar.split(' ');

    function recognize(ink) {
      model ||= loadModel(modelData);
      const hidden = dense(extractFeatures(renderInk(ink)), model.w1, model.s1, model.b1).map(v => Math.max(0, v));
      const scores = dense(hidden, model.w2, model.s2, model.b2);
      const max = scores.reduce((a, b) => Math.max(a, b));
      return { scores, max, best: model.chars[scores.indexOf(max)] };
    }

    function matches(result, ch) {
      const scoreOf = c => result.scores[model.chars.indexOf(c)];
      const score = scoreOf(ch);
      return result.max - score <= gap && pairs.every(pair =>
        !pair.includes(ch) || scoreOf(pair.replace(ch, '')) - score <= similarGap);
    }

    return { recognize, matches };
  }

  return { drawInk, createRecognizer };
})();
