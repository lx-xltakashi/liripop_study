// 手書き漢字認識モデル (../social/prefectures/kanji-model.js) を作る学習プログラム (macOS 専用)
//
//   clang -O3 -ffast-math -DACCELERATE_NEW_LAPACK train_kanji_model.c -o /tmp/train \
//     -framework Accelerate -framework CoreText -framework CoreGraphics -framework CoreFoundation
//   EPOCHS=4 /tmp/train eval             手書き風書体を学習から外して精度を測る (約40秒)
//   /tmp/train final ../social/prefectures/kanji-model.js   全書体で学習して書き出す
//
// 対象の字をしぼったモデル (../japanese/kanji/kanji-model.js) は、CHARS に字を並べて作る。
//   export CHARS=$(perl -CSD -ne 'print $1 if /^\s*`?(\p{Han}):/' ../japanese/kanji/kanji-data.js)
//   /tmp/train eval                      判定基準ごとの精度と、まちがえやすい字の組を表示する
//   /tmp/train final ../japanese/kanji/kanji-model.js
//
// 字形を細線化して線の骨格にし、画に分けて手書きのように崩してから 64x64 の画像にする。
// 画像から方向別の勾配特徴 (8方向 x 8x8) を取り、2層のニューラルネットで分類する。
// features() は handwriting.js の extractFeatures() と同じ計算でなければならない。
#include <Accelerate/Accelerate.h>
#include <CoreText/CoreText.h>
#include <dispatch/dispatch.h>
#include <glob.h>

#define G 96            // 字形を描く画像の一辺
#define N 64            // 認識に使う画像の一辺
#define FEAT 512
#ifndef HID
#define HID 320
#endif
#define BATCH 256
#define MAXF 90

typedef struct { int n, m; float *p; uint16_t *e; uint16_t *c; int nc; uint8_t *st; int ns; float *sc; int16_t *end; } Glyph;

static UniChar chars[5000]; static int C;
static CTFontRef fonts[MAXF]; static int held[MAXF], F;
static Glyph *glyphs;   // [font][char]

static float rnd(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return (*s >> 8) / 16777216.0f; }
static float rs(uint32_t *s, float a) { return (rnd(s) * 2 - 1) * a; }
static float gauss(uint32_t *s) { return sqrtf(-2 * logf(rnd(s) + 1e-7f)) * cosf(6.2831853f * rnd(s)); }

static void loadFonts(void) {
  const char *pats[] = {"/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/*.[ot]t[cf]",
                        "/System/Library/Fonts/*.ttc", "/System/Library/Fonts/Supplemental/Songti.ttc"};
  CFMutableSetRef seen = CFSetCreateMutable(0, 0, &kCFTypeSetCallBacks);
  UniChar need[] = {0x770C, 0x5E83, 0x6804, 0x6CA2};   // 県広栃沢: 日本の字体を持つ書体だけ使う
  for (int k = 0; k < 3; k++) {
    glob_t g; if (glob(pats[k], 0, 0, &g)) continue;
    for (size_t i = 0; i < g.gl_pathc; i++) {
      CFURLRef u = CFURLCreateFromFileSystemRepresentation(0, (const UInt8 *)g.gl_pathv[i], strlen(g.gl_pathv[i]), 0);
      CFArrayRef ds = CTFontManagerCreateFontDescriptorsFromURL(u); if (!ds) continue;
      int taken = 0;
      for (int d = 0; d < CFArrayGetCount(ds) && taken < 2 && F < MAXF; d++) {
        CTFontRef f = CTFontCreateWithFontDescriptor(CFArrayGetValueAtIndex(ds, d), G * 0.88, 0);
        CFStringRef name = CTFontCopyPostScriptName(f); char nm[200]; CFStringGetCString(name, nm, 200, kCFStringEncodingUTF8);
        CGGlyph gl[4];
        int hand = strstr(nm, "Hannotate") || strstr(nm, "HanziPen") || strstr(nm, "Klee");
        int ok = CTFontGetGlyphsForCharacters(f, need, gl, 4) || (hand && CTFontGetGlyphsForCharacters(f, need + 1, gl, 1));
        if (!ok || CFSetContainsValue(seen, name) || nm[0] == '.' || strstr(nm, "Heavy") || strstr(nm, "Black") || strstr(nm, "W8") || strstr(nm, "W9")) continue;
        CFSetAddValue(seen, name); held[F] = hand; fonts[F++] = f; taken++;
        fprintf(stderr, "%s%s ", nm, hand ? "(*)" : "");
      }
    }
  }
  fprintf(stderr, "\n%d fonts\n", F);
}

static void thin(uint8_t *a) {  // Zhang-Suen
  uint8_t del[G * G]; int ch = 1;
  while (ch) { ch = 0;
    for (int st = 0; st < 2; st++) { memset(del, 0, sizeof del);
      for (int y = 1; y < G - 1; y++) for (int x = 1; x < G - 1; x++) { uint8_t *q = a + y * G + x; if (!*q) continue;
        int p[8] = {q[-G], q[-G + 1], q[1], q[G + 1], q[G], q[G - 1], q[-1], q[-G - 1]}, b = 0, t = 0;
        for (int i = 0; i < 8; i++) { b += p[i]; t += !p[i] && p[(i + 1) & 7]; }
        if (b < 2 || b > 6 || t != 1) continue;
        if (st == 0 ? (p[0] && p[2] && p[4]) || (p[2] && p[4] && p[6]) : (p[0] && p[2] && p[6]) || (p[0] && p[4] && p[6])) continue;
        del[y * G + x] = 1; }
      for (int i = 0; i < G * G; i++) if (del[i]) { a[i] = 0; ch = 1; } } }
}

#define MAXS 64
// 細線化した骨格を、交差点ではまっすぐ続く線どうしをつないで「画」に分ける
static void splitStrokes(Glyph *g) {
  int n = g->n, m = g->m; int (*nb)[8] = malloc(n * sizeof *nb), *deg = calloc(n, 4), *u = malloc(m * 4);
  for (int i = 0; i < m; i++) { u[i] = i; for (int s = 0; s < 2; s++) { int a = g->e[2 * i + s]; if (deg[a] < 8) nb[a][deg[a]++] = i; } }
#define OTHER(i, a) (g->e[2 * (i)] == (a) ? g->e[2 * (i) + 1] : g->e[2 * (i)])
#define ROOT(i) ({ int r_ = (i); while (u[r_] != r_) r_ = u[r_]; r_; })
  for (int a = 0; a < n; a++) {
    if (deg[a] == 2) { int p = ROOT(nb[a][0]), q = ROOT(nb[a][1]); u[p] = q; continue; }
    if (deg[a] < 3) continue;
    float dir[8][2];
    for (int j = 0; j < deg[a]; j++) { int ed = nb[a][j], at = OTHER(ed, a);
      for (int k = 0; k < 7; k++) {   // 線に沿って進み、向きを求める (交差点では最もまっすぐな方へ)
        float bx = g->p[2 * at] - g->p[2 * a], by = g->p[2 * at + 1] - g->p[2 * a + 1], best = 0.3f; int go = -1;
        for (int l = 0; l < deg[at]; l++) { int e2 = nb[at][l]; if (e2 == ed) continue; int z = OTHER(e2, at); float dx = g->p[2 * z] - g->p[2 * at], dy = g->p[2 * z + 1] - g->p[2 * at + 1];
          float d = (dx * bx + dy * by) / (hypotf(dx, dy) * hypotf(bx, by) + 1e-6f); if (d > best) best = d, go = e2; }
        if (go < 0) break; ed = go; at = OTHER(go, at); }
      float dx = g->p[2 * at] - g->p[2 * a], dy = g->p[2 * at + 1] - g->p[2 * a + 1], l = hypotf(dx, dy) + 1e-6f; dir[j][0] = dx / l; dir[j][1] = dy / l; }
    int used = 0;
    for (;;) { float best = -0.75f; int bi = -1, bj = -1;
      for (int i = 0; i < deg[a]; i++) for (int j = i + 1; j < deg[a]; j++) if (!(used >> i & 1) && !(used >> j & 1)) { float d = dir[i][0] * dir[j][0] + dir[i][1] * dir[j][1]; if (d < best) best = d, bi = i, bj = j; }
      if (bi < 0) break; used |= 1 << bi | 1 << bj; int p = ROOT(nb[a][bi]), q = ROOT(nb[a][bj]); u[p] = q; } }
  int *id = malloc(m * 4), ns = 0; for (int i = 0; i < m; i++) id[i] = -1;
  g->st = malloc(m); g->sc = calloc(MAXS * 2, 4); g->end = malloc(MAXS * 4); int cnt[MAXS] = {0}; for (int i = 0; i < MAXS * 2; i++) g->end[i] = -1;
  for (int i = 0; i < m; i++) { int q = ROOT(i); if (id[q] < 0) id[q] = ns < MAXS - 1 ? ns++ : MAXS - 1; g->st[i] = id[q]; }
  g->ns = ns < MAXS - 1 ? ns : MAXS;
  for (int i = 0; i < m; i++) { int k = g->st[i]; cnt[k]++; g->sc[2 * k] += g->p[2 * g->e[2 * i]]; g->sc[2 * k + 1] += g->p[2 * g->e[2 * i] + 1];
  }
  for (int k = 0; k < g->ns; k++) if (cnt[k]) { g->sc[2 * k] /= cnt[k]; g->sc[2 * k + 1] /= cnt[k]; }
  for (int a = 0; a < n; a++) for (int j = 0; j < deg[a]; j++) { int k = g->st[nb[a][j]], same = 0; for (int l = 0; l < deg[a]; l++) same += g->st[nb[a][l]] == k;
    if (same == 1) { if (g->end[2 * k] < 0) g->end[2 * k] = a; else g->end[2 * k + 1] = a; } }
  free(nb); free(deg); free(u); free(id);
}

static void makeGlyph(CTFontRef f, UniChar ch, Glyph *o) {
  memset(o, 0, sizeof *o); CGGlyph g; if (!CTFontGetGlyphsForCharacters(f, &ch, &g, 1) || !g) return;
  static __thread uint8_t px[G * G]; memset(px, 0, sizeof px);
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
  CGContextRef cx = CGBitmapContextCreate(px, G, G, 8, G, cs, kCGImageAlphaNone);
  CGContextSetGrayFillColor(cx, 1, 1);
  CGRect b = CTFontGetBoundingRectsForGlyphs(f, kCTFontOrientationDefault, &g, 0, 1);
  CGPoint at = {G / 2.0 - CGRectGetMidX(b), G / 2.0 - CGRectGetMidY(b)};
  CTFontDrawGlyphs(f, &g, &at, 1, cx); CGContextRelease(cx); CGColorSpaceRelease(cs);
  for (int i = 0; i < G * G; i++) px[i] = px[i] > 110;
  for (int i = 0; i < G; i++) px[i] = px[(G - 1) * G + i] = px[i * G] = px[i * G + G - 1] = 0;
  thin(px);
  static __thread int id[G * G]; int n = 0;
  for (int i = 0; i < G * G; i++) id[i] = px[i] ? n++ : -1;
  if (n < 5) return;
  float *p = malloc(n * 8), *t = malloc(n * 8); uint16_t *e = malloc(n * 16), *c = malloc(n * 2); int m = 0;
  for (int i = 0; i < G * G; i++) if (id[i] >= 0) { int k = id[i]; p[2 * k] = i % G; p[2 * k + 1] = i / G; c[k] = k;
    int d[4] = {1, G, G + 1, G - 1};
    for (int j = 0; j < 4; j++) { int q = i + d[j]; if (id[q] < 0) continue;
      if (j == 2 && (id[i + 1] >= 0 || id[i + G] >= 0)) continue;
      if (j == 3 && (id[i - 1] >= 0 || id[i + G] >= 0)) continue;
      e[2 * m] = k; e[2 * m + 1] = id[q]; m++; } }
  int *deg = calloc(n, 4); for (int i = 0; i < 2 * m; i++) deg[e[i]]++;
  for (int it = 0; it < 4; it++) { memset(t, 0, n * 8);   // 階段状の線をならす
    for (int i = 0; i < m; i++) for (int s = 0; s < 2; s++) { int a = e[2 * i + s], z = e[2 * i + 1 - s]; t[2 * a] += p[2 * z]; t[2 * a + 1] += p[2 * z + 1]; }
    for (int k = 0; k < n; k++) if (deg[k] == 2) { p[2 * k] = p[2 * k] / 2 + t[2 * k] / 4; p[2 * k + 1] = p[2 * k + 1] / 2 + t[2 * k + 1] / 4; } }
  for (int ch2 = 1; ch2;) { ch2 = 0; for (int i = 0; i < m; i++) { int a = c[e[2 * i]], z = c[e[2 * i + 1]]; if (a != z) { c[e[2 * i]] = c[e[2 * i + 1]] = a < z ? a : z; ch2 = 1; } } }
  int nc = 0; int *map = malloc(n * 4); for (int k = 0; k < n; k++) map[k] = -1;
  for (int k = 0; k < n; k++) { if (map[c[k]] < 0) map[c[k]] = nc++; c[k] = map[c[k]]; }
  free(map); free(deg); free(t); *o = (Glyph){n, m, p, e, c, nc}; splitStrokes(o);
}

static void features(const float *im, float *out) {
  static __thread float bl[N * N]; memset(bl, 0, sizeof bl);
  for (int y = 1; y < N - 1; y++) for (int x = 1; x < N - 1; x++) { const float *q = im + y * N + x;
    bl[y * N + x] = (4 * q[0] + 2 * (q[-1] + q[1] + q[-N] + q[N]) + q[-N - 1] + q[-N + 1] + q[N - 1] + q[N + 1]) / 16; }
  memset(out, 0, FEAT * 4);
  for (int y = 1; y < N - 1; y++) for (int x = 1; x < N - 1; x++) { float *q = bl + y * N + x;
    float gx = q[-N + 1] + 2 * q[1] + q[N + 1] - q[-N - 1] - 2 * q[-1] - q[N - 1];
    float gy = q[N - 1] + 2 * q[N] + q[N + 1] - q[-N - 1] - 2 * q[-N] - q[-N + 1];
    float mag = sqrtf(gx * gx + gy * gy); if (mag < 1e-4f) continue;
    float a = atan2f(gy, gx) * (4 / (float)M_PI); if (a < 0) a += 8;
    int d = (int)a; float fd = a - d; d &= 7; int d2 = (d + 1) & 7;
    float cx = (x + 0.5f) / 8 - 0.5f, cy = (y + 0.5f) / 8 - 0.5f; int ix = (int)floorf(cx), iy = (int)floorf(cy); float fx = cx - ix, fy = cy - iy;
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) { int X = ix + i, Y = iy + j; if (X < 0 || Y < 0 || X > 7 || Y > 7) continue;
      float w = mag * (i ? fx : 1 - fx) * (j ? fy : 1 - fy); float *o = out + (Y * 8 + X) * 8; o[d] += w * (1 - fd); o[d2] += w * fd; } }
  float s = 0; for (int i = 0; i < FEAT; i++) { s += out[i]; out[i] = sqrtf(out[i]); }
  s = 16 / sqrtf(s + 1e-6f); for (int i = 0; i < FEAT; i++) out[i] *= s;
}

// loose = 0: 字全体と部品だけを崩す / 1: 画ごとのずれ・長さ・傾き、角の丸まり、続け字、画の欠けも加える
static void sample(const Glyph *g, uint32_t *s, float k, int loose, float *out) {
  static __thread float p[G * G * 2], sum[G * G * 2], im[N * N]; static __thread uint8_t deg[G * G];
  static __thread float seg[G * G * 4 + MAXS * 4]; float jit[64][4], sj[MAXS][6];
  float rot = gauss(s) * 0.07f * k, sh = gauss(s) * 0.12f * k, sy = gauss(s) * 0.05f * k, asp = expf(gauss(s) * 0.12f * k);
  float g1[2][4][4], g2[2][7][7];
  for (int d = 0; d < 2; d++) { for (int i = 0; i < 16; i++) g1[d][i / 4][i % 4] = gauss(s) * 4.0f * k; for (int i = 0; i < 49; i++) g2[d][i / 7][i % 7] = gauss(s) * 1.7f * k; }
  for (int i = 0; i < 64; i++) { jit[i][0] = gauss(s) * 2.0f * k; jit[i][1] = gauss(s) * 2.0f * k; }
  float lk = loose ? k * (0.4f + 0.9f * rnd(s)) : 0;
  for (int i = 0; i < g->ns; i++) { float a = gauss(s) * 0.08f * lk, c = expf(gauss(s) * 0.12f * lk); sj[i][0] = gauss(s) * 1.9f * lk; sj[i][1] = gauss(s) * 1.9f * lk; sj[i][2] = c * cosf(a); sj[i][3] = c * sinf(a);
    float l = g->end[2 * i] >= 0 && g->end[2 * i + 1] >= 0 ? hypotf(g->p[2 * g->end[2 * i]] - g->p[2 * g->end[2 * i + 1]], g->p[2 * g->end[2 * i] + 1] - g->p[2 * g->end[2 * i + 1] + 1]) : 99;
    sj[i][4] = l < 4 || (l < 14 && g->ns > 5 && rnd(s) < 0.04f * lk); }
  memcpy(p, g->p, g->n * 8);
  if (loose && rnd(s) < 0.6f * k) {   // 角を丸める
    memset(deg, 0, g->n); for (int i = 0; i < 2 * g->m; i++) deg[g->e[i]]++;
    for (int it = 4 + rnd(s) * 30 * k; it > 0; it--) { memset(sum, 0, g->n * 8);
      for (int i = 0; i < g->m; i++) { int a = g->e[2 * i], z = g->e[2 * i + 1]; sum[2 * a] += p[2 * z]; sum[2 * a + 1] += p[2 * z + 1]; sum[2 * z] += p[2 * a]; sum[2 * z + 1] += p[2 * a + 1]; }
      for (int i = 0; i < g->n; i++) if (deg[i] == 2) { p[2 * i] = p[2 * i] / 2 + sum[2 * i] / 4; p[2 * i + 1] = p[2 * i + 1] / 2 + sum[2 * i + 1] / 4; } } }
  float x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9; int ne = 0;
#define BI(t) ((t[b][a] * (1 - u) + t[b][a + 1] * u) * (1 - v) + (t[b + 1][a] * (1 - u) + t[b + 1][a + 1] * u) * v)
#define PUT(i, k_) { float x = p[2 * (i)], y = p[2 * (i) + 1]; float *J = sj[k_], rx = x - g->sc[2 * (k_)], ry = y - g->sc[2 * (k_) + 1]; \
    if (loose) { x = g->sc[2 * (k_)] + rx * J[2] - ry * J[3] + J[0]; y = g->sc[2 * (k_) + 1] + rx * J[3] + ry * J[2] + J[1]; x = fmaxf(0, fminf(G - 0.1f, x)); y = fmaxf(0, fminf(G - 0.1f, y)); } \
    float dx = jit[g->c[i] & 63][0], dy = jit[g->c[i] & 63][1], u = x / G * 3, v = y / G * 3; int a = u, b = v; u -= a; v -= b; dx += BI(g1[0]); dy += BI(g1[1]); \
    u = x / G * 6; v = y / G * 6; a = u; b = v; u -= a; v -= b; dx += BI(g2[0]); dy += BI(g2[1]); \
    x += dx - G / 2; y += dy - G / 2; float X = (x + y * (sh - rot)) * asp, Y = y + x * (sy + rot); \
    seg[ne++] = X; seg[ne++] = Y; x0 = fminf(x0, X); x1 = fmaxf(x1, X); y0 = fminf(y0, Y); y1 = fmaxf(y1, Y); }
  for (int i = 0; i < g->m; i++) { int k_ = g->st[i]; if (loose && sj[k_][4]) continue; PUT(g->e[2 * i], k_); PUT(g->e[2 * i + 1], k_); }
  if (loose) for (int i = 0; i < g->ns; i++) if (!sj[i][4] && g->end[2 * i] >= 0 && rnd(s) < 0.12f * lk) {   // 近くの画と続けて書く
    int from = g->end[2 * i + (g->end[2 * i + 1] >= 0 && rnd(s) < 0.5f)], bj = -1, bs = 0; float best = 30;
    for (int j = 0; j < 2 * g->ns; j++) { int z = g->end[j]; if (z < 0 || j / 2 == i || sj[j / 2][4]) continue; float d = hypotf(g->p[2 * z] - g->p[2 * from], g->p[2 * z + 1] - g->p[2 * from + 1]); if (d > 4 && d < best) best = d, bj = z, bs = j / 2; }
    if (bj >= 0) { PUT(from, i); PUT(bj, bs); } }
  if (!ne) { memset(out, 0, FEAT * 4); return; }
  // handwriting.js の renderInk() と同じ正規化: 長辺を56に、短辺は縦横比の平方根
  float w = fmaxf(x1 - x0, 1), h = fmaxf(y1 - y0, 1), L = fmaxf(w, h), kx = 56 * sqrtf(w / L) / w, ky = 56 * sqrtf(h / L) / h;
  float R = 1.5f + rs(s, 0.35f) * (k > 0), mx = (x0 + x1) / 2, my = (y0 + y1) / 2; memset(im, 0, sizeof im);
  for (int i = 0; i < ne; i += 4) {
    float ax = (seg[i] - mx) * kx + N / 2, ay = (seg[i + 1] - my) * ky + N / 2, bx = (seg[i + 2] - mx) * kx + N / 2, by = (seg[i + 3] - my) * ky + N / 2;
    float vx = bx - ax, vy = by - ay, vv = vx * vx + vy * vy + 1e-9f;
    int X0 = fmaxf(0, fminf(ax, bx) - R - 1), X1 = fminf(N - 1, fmaxf(ax, bx) + R + 1), Y0 = fmaxf(0, fminf(ay, by) - R - 1), Y1 = fminf(N - 1, fmaxf(ay, by) + R + 1);
    for (int y = Y0; y <= Y1; y++) for (int x = X0; x <= X1; x++) { float px = x + 0.5f - ax, py = y + 0.5f - ay, t = (px * vx + py * vy) / vv; t = fmaxf(0, fminf(1, t));
      px -= t * vx; py -= t * vy; float c = R + 0.5f - sqrtf(px * px + py * py); c = fmaxf(0, fminf(1, c)); if (c > im[y * N + x]) im[y * N + x] = c; } }
  features(im, out);
}

static float W1[FEAT * HID], B1[HID], *W2, *B2;
static void forward(const float *x, int n, float *h, float *z) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, HID, FEAT, 1, x, FEAT, W1, HID, 0, h, HID);
  for (int i = 0; i < n; i++) for (int j = 0; j < HID; j++) h[i * HID + j] = fmaxf(0, h[i * HID + j] + B1[j]);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, C, HID, 1, h, HID, W2, HID, 0, z, C);
  for (int i = 0; i < n; i++) cblas_saxpy(C, 1, B2, 1, z + i * C, 1);
}
typedef struct { float *w, *g, *m, *v; int n; } Par;
static void adam(Par *p, float lr, int t) { float c1 = 1 - powf(.9f, t), c2 = 1 - powf(.999f, t); float *w = p->w, *g = p->g, *m = p->m, *v = p->v;
  for (int i = 0; i < p->n; i++) { m[i] = .9f * m[i] + .1f * g[i]; v[i] = .999f * v[i] + .001f * g[i] * g[i]; w[i] -= lr * (m[i] / c1 / (sqrtf(v[i] / c2) + 1e-6f) + 1e-3f * w[i]); } }

// CHARS を指定したとき: 1位とのスコア差が gap 以内なら正解とし、まちがえやすい組の字に strict を超えて負けていたら不正解とする。
// accept は正しい字を受理する率、false は書いた字1つにつき受理してしまう別の字の数
static void schoolReport(float *x, float *h, float *z) {
  int cap = F * C * 6, n = 0, *ys = malloc(cap * 4); float *d = malloc((size_t)MIN(cap, 8 * C * 6) * C * 4); uint32_t s = 777;
  for (int f = 0, hand = 0; f < F; f++) if (held[f] && hand++ < 8) for (int y = 0; y < C; y++) if (glyphs[f * C + y].n) for (int r = 0; r < 6; r++) {
    sample(&glyphs[f * C + y], &s, r % 2 ? 1.5f : 0.75f, 1, x); forward(x, 1, h, z); float m; vDSP_maxv(z, 1, &m, C); for (int c = 0; c < C; c++) d[(size_t)n * C + c] = m - z[c]; ys[n++] = y; }
  uint8_t *pair = malloc(C * C); float *rate = malloc(C * C * 4); int *cnt = malloc(C * 4);
  for (float gap = 2; gap <= 4; gap += 0.5f) { memset(rate, 0, C * C * 4); memset(cnt, 0, C * 4); int np = 0;
    for (int i = 0; i < n; i += 2) { cnt[ys[i]]++; for (int o = 0; o < C; o++) if (o != ys[i] && d[(size_t)i * C + o] <= gap) rate[o * C + ys[i]]++; }
    for (int a = 0; a < C; a++) for (int b = 0; b < C; b++) { float r = fmaxf(rate[a * C + b] / (cnt[b] + 0.01f), rate[b * C + a] / (cnt[a] + 0.01f)); pair[a * C + b] = a != b && r >= 0.2f; np += a < b && pair[a * C + b]; }
    for (float strict = 0; strict <= 1; strict += 0.5f) { printf("gap %.1f strict %.1f", gap, strict);
      for (int lv = 0; lv < 2; lv++) { int ok = 0, bad = 0, sim = 0; for (int i = lv; i < n; i += 2) { float *k = d + (size_t)i * C; for (int o = 0; o < C; o++) if (k[o] <= gap) { int a = 1; for (int b = 0; b < C && a; b++) a = !(pair[o * C + b] && k[o] - k[b] > strict); if (o == ys[i]) ok += a; else bad += a, sim += a && pair[o * C + ys[i]]; } }
        printf(" | distort %.2f accept %.4f false %.3f (similar %.3f)", lv ? 1.5 : 0.75, ok / (n / 2.0), bad / (n / 2.0), sim / (n / 2.0)); }
      printf("\n"); }
    printf("PAIRS gap %.1f (%d):", gap, np); for (int a = 0; a < C; a++) for (int b = a + 1; b < C; b++) if (pair[a * C + b]) { UniChar u[2] = {chars[a], chars[b]}; char o[16]; CFStringGetCString(CFStringCreateWithCharacters(0, u, 2), o, 16, kCFStringEncodingUTF8); printf(" %s", o); } printf("\n"); }
}

static void b64(FILE *f, const uint8_t *d, int n) { const char *T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int i = 0; i < n; i += 3) { int v = d[i] << 16 | (i + 1 < n ? d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
    fputc(T[v >> 18], f); fputc(T[v >> 12 & 63], f); fputc(i + 1 < n ? T[v >> 6 & 63] : '=', f); fputc(i + 2 < n ? T[v & 63] : '=', f); } }
static void writeQ(FILE *f, const char *k, const float *w, int rows, int cols) {  // 行ごとに int8 へ量子化
  int8_t *q = malloc(rows * cols); float *sc = malloc(rows * 4);
  for (int r = 0; r < rows; r++) { float m = 1e-9f; for (int c = 0; c < cols; c++) m = fmaxf(m, fabsf(w[r * cols + c])); sc[r] = m / 127; for (int c = 0; c < cols; c++) q[r * cols + c] = lrintf(w[r * cols + c] / sc[r]); }
  fprintf(f, "  %s: '", k); b64(f, (uint8_t *)q, rows * cols); fprintf(f, "',\n  %sScale: '", k); b64(f, (uint8_t *)sc, rows * 4); fprintf(f, "',\n"); free(q); free(sc); }

int main(int argc, char **argv) {
  int final = argc > 2 && !strcmp(argv[1], "final"), epochs = getenv("EPOCHS") ? atoi(getenv("EPOCHS")) : 16;
  const char *only = getenv("CHARS");   // 対象の字 (なければ JIS第1水準漢字 + 「さいたま」)
  if (only) { CFStringRef s = CFStringCreateWithCString(0, only, kCFStringEncodingUTF8); for (int i = 0; i < CFStringGetLength(s); i++) chars[C++] = CFStringGetCharacterAtIndex(s, i); }
  else {
    UniChar extra[] = {0x3055, 0x3044, 0x305F, 0x307E}; for (int i = 0; i < 4; i++) chars[C++] = extra[i];
    for (int r = 16; r <= 47; r++) for (int c = 1; c <= 94; c++) { UInt8 b[2] = {r + 0xA0, c + 0xA0}; CFStringRef s = CFStringCreateWithBytes(0, b, 2, kCFStringEncodingEUC_JP, 0); if (s && CFStringGetLength(s) == 1) chars[C++] = CFStringGetCharacterAtIndex(s, 0); }
  }
  // 評価用: クイズの答えに出る文字
  CFStringRef ans = CFSTR("さいたま札幌青森盛岡仙台秋田山形福島水戸宇都宮前橋千葉東京新宿横浜新潟富山金沢福井甲府長野岐阜静岡名古屋津大京都阪神戸奈良和歌鳥取松江広口徳高知佐賀長崎熊本分鹿児那覇北海道岩手城茨栃木群馬埼玉神川石梨愛三重滋兵庫根香媛縄沖");
  uint8_t *isAns = calloc(C, 1); int na = 0; for (int i = 0; i < CFStringGetLength(ans); i++) { int hit = 0; for (int c = 0; c < C; c++) if (chars[c] == CFStringGetCharacterAtIndex(ans, i)) { na += !isAns[c]; isAns[c] = 1; hit = 1; } if (!hit && !only) fprintf(stderr, "MISSING char %d\n", i); }
  const int ansRep = 4;   // クイズの答えに出る字を重点的に学習する回数
  loadFonts(); glyphs = calloc((size_t)F * C, sizeof(Glyph));
  dispatch_apply(F, dispatch_get_global_queue(0, 0), ^(size_t f) { for (int c = 0; c < C; c++) makeGlyph(fonts[f], chars[c], &glyphs[f * C + c]); });
  uint32_t *tr = malloc((size_t)F * C * 12), *te = malloc((size_t)F * C * 4); int nt = 0, ne = 0;
  for (int f = 0; f < F; f++) for (int c = 0; c < C; c++) if (glyphs[f * C + c].n) { if (final || !held[f]) { int rep = (held[f] ? 3 : 1) * (isAns[c] && !only ? ansRep : 1); while (rep--) tr[nt++] = f * C + c; } if (held[f]) te[ne++] = f * C + c; }
  fprintf(stderr, "classes %d (answers %d), train %d, held-out %d\n", C, na, nt, ne);
  W2 = calloc((size_t)C * HID, 4); B2 = calloc(C, 4); uint32_t seed = 12345;
  for (int i = 0; i < FEAT * HID; i++) W1[i] = gauss(&seed) * sqrtf(2.0f / FEAT); for (int i = 0; i < C * HID; i++) W2[i] = gauss(&seed) * 0.02f;
  int sz[4] = {FEAT * HID, HID, C * HID, C}; float *ws[4] = {W1, B1, W2, B2}; static Par P[4]; for (int i = 0; i < 4; i++) P[i] = (Par){ws[i], calloc(sz[i], 4), calloc(sz[i], 4), calloc(sz[i], 4), sz[i]};
  float *x = malloc(BATCH * FEAT * 4), *h = malloc(BATCH * HID * 4), *z = malloc((size_t)BATCH * C * 4), *dh = malloc(BATCH * HID * 4);
  int steps = nt / BATCH * epochs, t = 0;
  for (int ep = 0; ep < epochs; ep++) { double loss = 0; int right = 0;
    for (int i = nt - 1; i > 0; i--) { seed = seed * 1664525u + 1013904223u; int j = (uint64_t)seed * (i + 1) >> 32; uint32_t a = tr[i]; tr[i] = tr[j]; tr[j] = a; }
    for (int b = 0; b + BATCH <= nt; b += BATCH) { t++; uint32_t *ix = tr + b; uint32_t base = t * 7919u;
      dispatch_apply(BATCH, dispatch_get_global_queue(0, 0), ^(size_t i) { uint32_t s = (base * 1000003u) ^ ((uint32_t)i * 2654435761u); if (!s) s = 1; for (int q = 0; q < 5; q++) rnd(&s); sample(&glyphs[ix[i]], &s, 0.6f + rnd(&s) * 0.9f, rnd(&s) < 0.75f, x + i * FEAT); });
      forward(x, BATCH, h, z);
      for (int i = 0; i < BATCH; i++) { float *r = z + (size_t)i * C, m; vDSP_Length mi; vDSP_maxvi(r, 1, &m, &mi, C); int y = ix[i] % C; right += (int)mi == y; double s = 0; for (int c = 0; c < C; c++) { r[c] = expf(r[c] - m); s += r[c]; } for (int c = 0; c < C; c++) r[c] = r[c] / s; loss -= log(r[y] + 1e-12); for (int c = 0; c < C; c++) r[c] = (r[c] - 0.05f / C) / BATCH; r[y] -= 0.95f / BATCH; }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, BATCH, HID, C, 1, z, C, W2, HID, 0, dh, HID);
      for (int i = 0; i < BATCH * HID; i++) if (h[i] <= 0) dh[i] = 0;
      cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, C, HID, BATCH, 1, z, C, h, HID, 0, P[2].g, HID);
      cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, FEAT, HID, BATCH, 1, x, FEAT, dh, HID, 0, P[0].g, HID);
      memset(P[1].g, 0, HID * 4); memset(P[3].g, 0, C * 4); for (int i = 0; i < BATCH; i++) { cblas_saxpy(HID, 1, dh + i * HID, 1, P[1].g, 1); cblas_saxpy(C, 1, z + (size_t)i * C, 1, P[3].g, 1); }
      float lr = 2e-3f * (0.5f + 0.5f * cosf(M_PI * t / steps)) + 1e-6f; dispatch_apply(4, dispatch_get_global_queue(0, 0), ^(size_t i) { adam(&P[i], lr, t); }); }
    if (ep % 5 == 4 || ep == 0 || ep == epochs - 1) fprintf(stderr, "epoch %d loss %.3f train-acc %.3f\n", ep + 1, loss / nt, (double)right / nt); }
  // 手書き風書体での精度 (final では学習に含まれるので参考値)
  for (int ls = 0; ls < 2; ls++) for (int lv = 1; lv < 3; lv++) { float k = lv * 0.75f; int cnt[2] = {0}, top[2][4] = {{0}};
    for (int b = 0; b < ne; b += BATCH) { int n = MIN(BATCH, ne - b); dispatch_apply(n, dispatch_get_global_queue(0, 0), ^(size_t i) { uint32_t s = 99 + (b + (uint32_t)i) * 2654435761u; for (int q = 0; q < 5; q++) rnd(&s); sample(&glyphs[te[b + i]], &s, k, ls, x + i * FEAT); });
      forward(x, n, h, z); for (int i = 0; i < n; i++) { int y = te[b + i] % C, rk = 0; float *r = z + (size_t)i * C; for (int c = 0; c < C; c++) rk += r[c] > r[y]; for (int a = 0; a <= isAns[y]; a++) { cnt[a]++; top[a][0] += rk < 1; top[a][1] += rk < 3; top[a][2] += rk < 5; top[a][3] += rk < 10; } } }
    for (int a = 0; a < 2; a++) printf("loose %d distort %.2f %s n=%d top1 %.3f top3 %.3f top5 %.3f top10 %.3f\n", ls, k, a ? "answers" : "all    ", cnt[a], (double)top[a][0] / cnt[a], (double)top[a][1] / cnt[a], (double)top[a][2] / cnt[a], (double)top[a][3] / cnt[a]); }
  if (only) schoolReport(x, h, z);
  else {
  // 判定基準: 1位とのスコア差が gap 以内なら正解とするとき、正しい字を受理する率と、似た別の字を受理してしまう率
  CFStringRef prs = CFSTR("埼崎崎埼阪坂大犬大太千干千手水氷津律鳥島鳥烏岡岩岐枝福副徳得熊態宮官城域梨利潟湯滋磁媛援縄網幌晃仙化橋矯松枚取恥佐左賀貿茨芙栃析奈余良食森林山出金全野町名各古占屋居長表分公形刑秋和札礼盛盗");
  // other は、答えに出る別の字 (よその地名など) を受理してしまう率
  int ids[300], nid = 0; for (int c = 0; c < C; c++) if (isAns[c]) ids[nid++] = c;
  // handwriting.js の matches() と同じ判定: 1位との差が gap 以内で、かつ似た字に strict を超えて負けていないこと
  static int sim[5000][4], ns[5000]; for (int i = 0; i + 1 < CFStringGetLength(prs); i += 2) { int id[2] = {-1, -1}; for (int j = 0; j < 2; j++) for (int c = 0; c < C; c++) if (chars[c] == CFStringGetCharacterAtIndex(prs, i + j)) id[j] = c; if (id[0] >= 0 && id[1] >= 0) for (int j = 0; j < 2; j++) sim[id[j]][ns[id[j]]++] = id[!j]; }
  for (int ls = 0; ls < 2; ls++) for (int lv = 1; lv < 3; lv++) for (int gi = 0; gi < 3; gi++) for (int si = 0; si < 3; si++) { float gap = 4 + gi * 0.5f, strict = si * 0.5f; int cnt[2] = {0}, ok[2] = {0}; uint32_t s = 777;
    for (int f = 0; f < F; f++) if (held[f]) for (int y = 0; y < C; y++) { int tg[5], kinds[5], nt2 = 0; if (isAns[y]) tg[nt2] = y, kinds[nt2++] = 0; for (int j = 0; j < ns[y]; j++) if (isAns[sim[y][j]]) tg[nt2] = sim[y][j], kinds[nt2++] = 1;
      if (!nt2 || !glyphs[f * C + y].n) continue;
      for (int r = 0; r < 3; r++) { sample(&glyphs[f * C + y], &s, lv * 0.75f, ls, x); forward(x, 1, h, z); float m; vDSP_maxv(z, 1, &m, C);
        for (int t = 0; t < nt2; t++) { int a = m - z[tg[t]] <= gap; for (int j = 0; j < ns[tg[t]]; j++) a &= z[sim[tg[t]][j]] - z[tg[t]] <= strict; cnt[kinds[t]]++; ok[kinds[t]] += a; } } }
    printf("RULE loose %d distort %.2f gap %.1f strict %.2f correct %.3f similar %.3f\n", ls, lv * 0.75f, gap, strict, (double)ok[0] / cnt[0], (double)ok[1] / cnt[1]); }
  for (int ls = 0; ls < 2; ls++) for (int lv = 1; lv < 3; lv++) { static int ta[16], tn, fa[16], fn, oa[16], on; memset(ta, 0, 64); memset(fa, 0, 64); memset(oa, 0, 64); tn = fn = on = 0; uint32_t s = 4242;
    for (int f = 0; f < F; f++) if (held[f]) for (int q = 0; q < nid; q++) { Glyph *g = &glyphs[f * C + ids[q]]; if (!g->n) continue;
      for (int r = 0; r < 3; r++) { sample(g, &s, lv * 0.75f, ls, x); forward(x, 1, h, z); float m; vDSP_maxv(z, 1, &m, C); tn++; on += nid - 1; for (int t = 0; t < 16; t++) { ta[t] += m - z[ids[q]] <= t * 0.5f; for (int o = 0; o < nid; o++) if (o != q) oa[t] += m - z[ids[o]] <= t * 0.5f; } } }
    for (int i = 0; i + 1 < CFStringGetLength(prs); i += 2) { int id[2] = {-1, -1}; for (int j = 0; j < 2; j++) for (int c = 0; c < C; c++) if (chars[c] == CFStringGetCharacterAtIndex(prs, i + j)) id[j] = c; if (id[0] < 0 || id[1] < 0) continue;
      for (int f = 0; f < F; f++) if (held[f]) { Glyph *g = &glyphs[f * C + id[1]]; if (!g->n) continue; for (int r = 0; r < 4; r++) { sample(g, &s, lv * 0.75f, ls, x); forward(x, 1, h, z); float m; vDSP_maxv(z, 1, &m, C); fn++; for (int t = 0; t < 16; t++) fa[t] += m - z[id[0]] <= t * 0.5f; } } }
    printf("loose %d distort %.2f\n", ls, lv * 0.75f); for (int t = 0; t < 16; t++) printf("  gap %.1f correct %.3f similar %.3f other %.5f\n", t * 0.5f, (double)ta[t] / tn, (double)fa[t] / fn, (double)oa[t] / on); }
  }
  if (final) { FILE *f = fopen(argv[2], "w"); fprintf(f, "// tools/train_kanji_model.c が生成した手書き漢字認識モデル。直接編集しないこと。\nwindow.KANJI_MODEL = {\n  hidden: %d,\n  chars: '", HID);
    CFStringRef s = CFStringCreateWithCharacters(0, chars, C); char *u = malloc(C * 4); CFStringGetCString(s, u, C * 4, kCFStringEncodingUTF8); fprintf(f, "%s',\n", u);
    float *T1 = malloc(FEAT * HID * 4); for (int i = 0; i < FEAT; i++) for (int j = 0; j < HID; j++) T1[j * FEAT + i] = W1[i * HID + j];
    writeQ(f, "w1", T1, HID, FEAT); writeQ(f, "w2", W2, C, HID); fprintf(f, "  b1: '"); b64(f, (uint8_t *)B1, HID * 4); fprintf(f, "',\n  b2: '"); b64(f, (uint8_t *)B2, C * 4); fprintf(f, "',\n};\n"); fclose(f); }
}
