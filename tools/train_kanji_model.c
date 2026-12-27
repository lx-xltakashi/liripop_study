// 手書き漢字認識モデル (../kanji-model.js) を作る学習プログラム (macOS 専用)
//
//   clang -O3 -ffast-math -DACCELERATE_NEW_LAPACK train_kanji_model.c -o /tmp/train \
//     -framework Accelerate -framework CoreText -framework CoreGraphics -framework CoreFoundation
//   /tmp/train eval                      手書き風書体を学習から外して精度を測る
//   /tmp/train final ../kanji-model.js   全書体で学習して書き出す
//
// 字形を細線化して線の骨格にし、手書きのように崩してから 64x64 の画像にする。
// 画像から方向別の勾配特徴 (8方向 x 8x8) を取り、2層のニューラルネットで分類する。
// features() は index.html の extractFeatures() と同じ計算でなければならない。
#include <Accelerate/Accelerate.h>
#include <CoreText/CoreText.h>
#include <dispatch/dispatch.h>
#include <glob.h>

#define G 96            // 字形を描く画像の一辺
#define N 64            // 認識に使う画像の一辺
#define FEAT 512
#define HID 320
#define BATCH 256
#define MAXF 90

typedef struct { int n, m; float *p; uint16_t *e; uint16_t *c; int nc; } Glyph;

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
  free(map); free(deg); free(t); *o = (Glyph){n, m, p, e, c, nc};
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

static void sample(const Glyph *g, uint32_t *s, float k, float *out) {
  static __thread float q[G * G * 2]; static __thread float im[N * N]; float jit[64][4];
  float rot = gauss(s) * 0.07f * k, sh = gauss(s) * 0.12f * k, sy = gauss(s) * 0.05f * k, asp = expf(gauss(s) * 0.12f * k);
  float g1[2][4][4], g2[2][7][7];
  for (int d = 0; d < 2; d++) { for (int i = 0; i < 16; i++) g1[d][i / 4][i % 4] = gauss(s) * 4.0f * k; for (int i = 0; i < 49; i++) g2[d][i / 7][i % 7] = gauss(s) * 1.7f * k; }
  for (int i = 0; i < 64; i++) { jit[i][0] = gauss(s) * 2.0f * k; jit[i][1] = gauss(s) * 2.0f * k; }
  float x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (int i = 0; i < g->n; i++) { float x = g->p[2 * i], y = g->p[2 * i + 1], dx = jit[g->c[i] & 63][0], dy = jit[g->c[i] & 63][1];
    float u = x / G * 3, v = y / G * 3; int a = u, b = v; u -= a; v -= b;
#define BI(t) ((t[b][a] * (1 - u) + t[b][a + 1] * u) * (1 - v) + (t[b + 1][a] * (1 - u) + t[b + 1][a + 1] * u) * v)
    dx += BI(g1[0]); dy += BI(g1[1]);
    u = x / G * 6; v = y / G * 6; a = u; b = v; u -= a; v -= b; dx += BI(g2[0]); dy += BI(g2[1]);
    x += dx - G / 2; y += dy - G / 2; float X = (x + y * (sh - rot)) * asp, Y = y + x * (sy + rot);
    q[2 * i] = X; q[2 * i + 1] = Y; x0 = fminf(x0, X); x1 = fmaxf(x1, X); y0 = fminf(y0, Y); y1 = fmaxf(y1, Y); }
  // index.html の renderInk() と同じ正規化: 長辺を56に、短辺は縦横比の平方根
  float w = fmaxf(x1 - x0, 1), h = fmaxf(y1 - y0, 1), L = fmaxf(w, h), kx = 56 * sqrtf(w / L) / w, ky = 56 * sqrtf(h / L) / h;
  float R = 1.5f + rs(s, 0.35f) * (k > 0), mx = (x0 + x1) / 2, my = (y0 + y1) / 2; memset(im, 0, sizeof im);
  for (int i = 0; i < g->m; i++) { int a = g->e[2 * i], b = g->e[2 * i + 1];
    float ax = (q[2 * a] - mx) * kx + N / 2, ay = (q[2 * a + 1] - my) * ky + N / 2, bx = (q[2 * b] - mx) * kx + N / 2, by = (q[2 * b + 1] - my) * ky + N / 2;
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

static void b64(FILE *f, const uint8_t *d, int n) { const char *T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int i = 0; i < n; i += 3) { int v = d[i] << 16 | (i + 1 < n ? d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
    fputc(T[v >> 18], f); fputc(T[v >> 12 & 63], f); fputc(i + 1 < n ? T[v >> 6 & 63] : '=', f); fputc(i + 2 < n ? T[v & 63] : '=', f); } }
static void writeQ(FILE *f, const char *k, const float *w, int rows, int cols) {  // 行ごとに int8 へ量子化
  int8_t *q = malloc(rows * cols); float *sc = malloc(rows * 4);
  for (int r = 0; r < rows; r++) { float m = 1e-9f; for (int c = 0; c < cols; c++) m = fmaxf(m, fabsf(w[r * cols + c])); sc[r] = m / 127; for (int c = 0; c < cols; c++) q[r * cols + c] = lrintf(w[r * cols + c] / sc[r]); }
  fprintf(f, "  %s: '", k); b64(f, (uint8_t *)q, rows * cols); fprintf(f, "',\n  %sScale: '", k); b64(f, (uint8_t *)sc, rows * 4); fprintf(f, "',\n"); free(q); free(sc); }

int main(int argc, char **argv) {
  int final = argc > 2 && !strcmp(argv[1], "final"), epochs = getenv("EPOCHS") ? atoi(getenv("EPOCHS")) : 60;
  // 対象: JIS第1水準漢字 + 「さいたま」
  UniChar extra[] = {0x3055, 0x3044, 0x305F, 0x307E}; for (int i = 0; i < 4; i++) chars[C++] = extra[i];
  for (int r = 16; r <= 47; r++) for (int c = 1; c <= 94; c++) { UInt8 b[2] = {r + 0xA0, c + 0xA0}; CFStringRef s = CFStringCreateWithBytes(0, b, 2, kCFStringEncodingEUC_JP, 0); if (s && CFStringGetLength(s) == 1) chars[C++] = CFStringGetCharacterAtIndex(s, 0); }
  // 評価用: クイズの答えに出る文字
  CFStringRef ans = CFSTR("さいたま札幌青森盛岡仙台秋田山形福島水戸宇都宮前橋千葉東京新宿横浜新潟富山金沢福井甲府長野岐阜静岡名古屋津大京都阪神戸奈良和歌鳥取松江広口徳高知佐賀長崎熊本分鹿児那覇北海道岩手城茨栃木群馬埼玉神川石梨愛三重滋兵庫根香媛縄沖");
  uint8_t *isAns = calloc(C, 1); int na = 0; for (int i = 0; i < CFStringGetLength(ans); i++) { int hit = 0; for (int c = 0; c < C; c++) if (chars[c] == CFStringGetCharacterAtIndex(ans, i)) { na += !isAns[c]; isAns[c] = 1; hit = 1; } if (!hit) fprintf(stderr, "MISSING char %d\n", i); }
  loadFonts(); glyphs = calloc((size_t)F * C, sizeof(Glyph));
  dispatch_apply(F, dispatch_get_global_queue(0, 0), ^(size_t f) { for (int c = 0; c < C; c++) makeGlyph(fonts[f], chars[c], &glyphs[f * C + c]); });
  uint32_t *tr = malloc((size_t)F * C * 12), *te = malloc((size_t)F * C * 4); int nt = 0, ne = 0;
  for (int f = 0; f < F; f++) for (int c = 0; c < C; c++) if (glyphs[f * C + c].n) { if (final || !held[f]) { int rep = held[f] ? 3 : 1; while (rep--) tr[nt++] = f * C + c; } if (held[f]) te[ne++] = f * C + c; }
  fprintf(stderr, "classes %d (answers %d), train %d, held-out %d\n", C, na, nt, ne);
  W2 = calloc((size_t)C * HID, 4); B2 = calloc(C, 4); uint32_t seed = 12345;
  for (int i = 0; i < FEAT * HID; i++) W1[i] = gauss(&seed) * sqrtf(2.0f / FEAT); for (int i = 0; i < C * HID; i++) W2[i] = gauss(&seed) * 0.02f;
  int sz[4] = {FEAT * HID, HID, C * HID, C}; float *ws[4] = {W1, B1, W2, B2}; static Par P[4]; for (int i = 0; i < 4; i++) P[i] = (Par){ws[i], calloc(sz[i], 4), calloc(sz[i], 4), calloc(sz[i], 4), sz[i]};
  float *x = malloc(BATCH * FEAT * 4), *h = malloc(BATCH * HID * 4), *z = malloc((size_t)BATCH * C * 4), *dh = malloc(BATCH * HID * 4);
  int steps = nt / BATCH * epochs, t = 0;
  for (int ep = 0; ep < epochs; ep++) { double loss = 0; int right = 0;
    for (int i = nt - 1; i > 0; i--) { seed = seed * 1664525u + 1013904223u; int j = (uint64_t)seed * (i + 1) >> 32; uint32_t a = tr[i]; tr[i] = tr[j]; tr[j] = a; }
    for (int b = 0; b + BATCH <= nt; b += BATCH) { t++; uint32_t *ix = tr + b; uint32_t base = t * 7919u;
      dispatch_apply(BATCH, dispatch_get_global_queue(0, 0), ^(size_t i) { uint32_t s = (base * 1000003u) ^ ((uint32_t)i * 2654435761u); if (!s) s = 1; for (int q = 0; q < 5; q++) rnd(&s); sample(&glyphs[ix[i]], &s, 0.6f + rnd(&s) * 0.9f, x + i * FEAT); });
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
  for (int lv = 0; lv < 3; lv++) { float k = lv * 0.75f; int cnt[2] = {0}, top[2][4] = {{0}};
    for (int b = 0; b < ne; b += BATCH) { int n = MIN(BATCH, ne - b); dispatch_apply(n, dispatch_get_global_queue(0, 0), ^(size_t i) { uint32_t s = 99 + (b + (uint32_t)i) * 2654435761u; for (int q = 0; q < 5; q++) rnd(&s); sample(&glyphs[te[b + i]], &s, k, x + i * FEAT); });
      forward(x, n, h, z); for (int i = 0; i < n; i++) { int y = te[b + i] % C, rk = 0; float *r = z + (size_t)i * C; for (int c = 0; c < C; c++) rk += r[c] > r[y]; for (int a = 0; a <= isAns[y]; a++) { cnt[a]++; top[a][0] += rk < 1; top[a][1] += rk < 3; top[a][2] += rk < 5; top[a][3] += rk < 10; } } }
    for (int a = 0; a < 2; a++) printf("distort %.2f %s n=%d top1 %.3f top3 %.3f top5 %.3f top10 %.3f\n", k, a ? "answers" : "all    ", cnt[a], (double)top[a][0] / cnt[a], (double)top[a][1] / cnt[a], (double)top[a][2] / cnt[a], (double)top[a][3] / cnt[a]); }
  // 判定基準: 1位とのスコア差が gap 以内なら正解とするとき、正しい字を受理する率と、似た別の字を受理してしまう率
  CFStringRef prs = CFSTR("埼崎崎埼阪坂大犬大太千干千手水氷津律鳥島鳥烏岡岩岐枝福副徳得熊態井丼宮官城域梨利潟湯滋磁媛援縄網幌晃仙化前剪橋矯松枚取恥佐左賀貿茨芙栃析奈余良食森林山出金全野町名各古占屋居長表分公形刑秋和札礼盛盗");
  for (int lv = 1; lv < 3; lv++) for (float gap = 0; gap <= 3; gap += 0.5f) { int ta = 0, tn = 0, fa = 0, fn = 0; uint32_t s = 4242;
    for (int i = 0; i + 1 < CFStringGetLength(prs); i += 2) { int id[2] = {-1, -1}; for (int j = 0; j < 2; j++) for (int c = 0; c < C; c++) if (chars[c] == CFStringGetCharacterAtIndex(prs, i + j)) id[j] = c; if (id[0] < 0 || id[1] < 0) continue;
      for (int f = 0; f < F; f++) if (held[f]) for (int j = 0; j < 2; j++) { Glyph *g = &glyphs[f * C + id[j]]; if (!g->n) continue;
        for (int r = 0; r < 4; r++) { sample(g, &s, lv * 0.75f, x); forward(x, 1, h, z); float m; vDSP_maxv(z, 1, &m, C); int ok = m - z[id[0]] <= gap; if (j) fa += ok, fn++; else ta += ok, tn++; } } }
    printf("distort %.2f gap %.1f accept-correct %.3f accept-similar %.3f\n", lv * 0.75f, gap, (double)ta / tn, (double)fa / fn); }
  if (final) { FILE *f = fopen(argv[2], "w"); fprintf(f, "// tools/train_kanji_model.c が生成した手書き漢字認識モデル。直接編集しないこと。\nwindow.KANJI_MODEL = {\n  hidden: %d,\n  chars: '", HID);
    CFStringRef s = CFStringCreateWithCharacters(0, chars, C); char *u = malloc(C * 4); CFStringGetCString(s, u, C * 4, kCFStringEncodingUTF8); fprintf(f, "%s',\n", u);
    float *T1 = malloc(FEAT * HID * 4); for (int i = 0; i < FEAT; i++) for (int j = 0; j < HID; j++) T1[j * FEAT + i] = W1[i * HID + j];
    writeQ(f, "w1", T1, HID, FEAT); writeQ(f, "w2", W2, C, HID); fprintf(f, "  b1: '"); b64(f, (uint8_t *)B1, HID * 4); fprintf(f, "',\n  b2: '"); b64(f, (uint8_t *)B2, C * 4); fprintf(f, "',\n};\n"); fclose(f); }
}
