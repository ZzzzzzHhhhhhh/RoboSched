// Construct a stable first-occurrence index on the exact per-corner attributes.
// Keep vertex, normal and UV seams as well as the original winding and face
// order.
#include <stdlib.h>
typedef struct {
  float v[3], n[3], uv[2];
} Corner;
typedef struct {
  const Corner* corners;
  const unsigned* indices;
  int size;
  int uv;
  int count;
} Indexed;
_Static_assert(sizeof(Corner) == 32 && sizeof(unsigned) == 4,
               "Unsupported vertex format");
static _Thread_local const Indexed* table;
static _Thread_local int limit;
static unsigned key_of(const Corner* c) {
  uint32_t word[8];
  memcpy(word, c, sizeof(word));
  unsigned k = 0x31f1b77bu;
  for (int j = 0; j < 8; ++j) k = (k ^ word[j]) * 16777619u;
  k = (k ^ (k >> 16)) * 0x7feb352du;
  return k ^ (k >> 15);
}

__attribute__((visibility("default"))) int rs_index(
    int size, int nv, int nn, int nt, const float* v, const float* n,
    const float* uv, const int* vi, const int* ni, const int* ti, Corner* out,
    unsigned* indices) {
  if (nv <= 0 || nn <= 0 || nt < 0 || nv > 100000000 || nn > 100000000 ||
      nt > 100000000 || size <= 0 || size % 3 || size > 64000000 || !v || !n ||
      !vi || !ni || !out || !indices || (nt > 0 && (!uv || !ti)))
    return -1;
  unsigned slots = 16;
  while (slots < (unsigned)size * 2) slots *= 2;
  unsigned* which = calloc(slots, sizeof(*which));
  if (!which) return -2;
  unsigned count = 0;
  for (int i = 0; i < size; i += 3) {
    float normal[3];
    for (int j = i; j < i + 3; ++j) {
      if ((unsigned)vi[j] >= (unsigned)nv || (unsigned)ni[j] >= (unsigned)nn ||
          (nt > 0 && (unsigned)ti[j] >= (unsigned)nt)) {
        free(which);
        return -3;
      }
    }
    if (nt <= 0)
      mjr_makeNormal(normal, v + 3 * vi[i], v + 3 * vi[i + 1],
                     v + 3 * vi[i + 2]);
    for (int j = i; j < i + 3; ++j) {
      Corner c = {0};
      const float* p = n + 3 * ni[j];
      if (nt > 0)
        memcpy(c.uv, uv + 2 * ti[j], sizeof(c.uv));
      else if (p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2] < 0.8)
        p = normal;
      memcpy(c.v, v + 3 * vi[j], sizeof(c.v));
      memcpy(c.n, p, sizeof(c.n));
      unsigned spot = key_of(&c) & (slots - 1);
      while (which[spot] && memcmp(out + which[spot] - 1, &c, sizeof(c)))
        spot = (spot + 1) & (slots - 1);
      if (!which[spot]) {
        out[count] = c;
        which[spot] = ++count;
      }
      indices[j] = which[spot] - 1;
    }
  }
  free(which);
  return count;
}
// Experimental screen bounds. Designed only for the small coordinates,
// fixed projection, 224-pixel viewport and pinned llvmpipe implementations.
// Do not infer image equivalence on other platforms from the margin.
// Work in pixels. Test the triangle enlarged by a square of radius E.
// For an edge (dx,dy), its supporting line moves by E*(|dx|+|dy|).
// Every surviving face keeps its original index order.
typedef struct {
  float x, y;
} Pixel;
#define E 0.03125f
static inline float low(float a, float b) { return a < b ? a : b; }
static inline float high(float a, float b) { return a > b ? a : b; }
static inline int keep(const Pixel* p, const unsigned* i, int front, int w,
                       int h, float samples[4][2]) {
  Pixel a = p[i[0]], b = p[i[1]], c = p[i[2]];
  float x0 = low(a.x, low(b.x, c.x)) - E;
  if (x0 > w) return 0;
  float x1 = high(a.x, high(b.x, c.x)) + E;
  if (x1 < 0) return 0;
  float y0 = low(a.y, low(b.y, c.y)) - E;
  if (y0 > h) return 0;
  float y1 = high(a.y, high(b.y, c.y)) + E;
  if (y1 < 0) return 0;
  float dx = b.x - a.x, dy = b.y - a.y, ex = c.x - a.x, ey = c.y - a.y;
  float s = dx * ey - dy * ex;
  if (front &&
      front * s <
          -2 * E * (fabsf(dx) + fabsf(dy) + fabsf(ex) + fabsf(ey) + 4 * E))
    return 0;
  if (x1 - x0 >= 2.5 && y1 - y0 >= 2.5) return 1;
  int wide = (x1 - x0 >= 2.5 || y1 - y0 >= 2.5);
  float orient = s >= 0 ? 1.f : -1.f;
  float d0 = -E * (fabsf(dx) + fabsf(dy)),
        d1 = -E * (fabsf(ex - dx) + fabsf(ey - dy)),
        d2 = -E * (fabsf(ex) + fabsf(ey));
  for (int q = 0; q < 4; ++q) {
    float sx = floorf(x1 - samples[q][0]) + samples[q][0];
    if (sx < x0) continue;
    float sy = floorf(y1 - samples[q][1]) + samples[q][1];
    if (sy < y0) continue;
    if (wide) return 1;
    for (float y = sy; y >= y0; y -= 1)
      for (float x = sx; x >= x0; x -= 1) {
        if (orient * (dx * (y - a.y) - dy * (x - a.x)) < d0) continue;
        if (orient * ((ex - dx) * (y - b.y) - (ey - dy) * (x - b.x)) < d1)
          continue;
        if (orient * (ey * (x - a.x) - ex * (y - a.y)) < d2) continue;
        return 1;
      }
  }
  return 0;
}
static _Thread_local long long corners_seen, corners_kept;
static void rs_list(int base, int dataid) {
  if (!table || dataid < 0 || (dataid & 1) || dataid / 2 >= limit ||
      !table[dataid / 2].size) {
    glCallList(base + dataid);
    return;
  }
  const Indexed* m = table + dataid / 2;
  const Corner* c = m->corners;
  // Account for the whole call even when the original list is required.
  corners_seen += m->size;
  corners_kept += m->size;
  int vp[4], face, cm, ns;
  float view[16], proj[16], samples[4][2];
  // The outer call has established a compatibility context with no VBO
  // bindings.
  glGetIntegerv(GL_VIEWPORT, vp);
  glGetIntegerv(GL_FRONT_FACE, &face);
  glGetIntegerv(GL_CULL_FACE_MODE, &cm);
  glGetIntegerv(GL_SAMPLES, &ns);
  if (ns != 4 || !glIsEnabled(GL_MULTISAMPLE) || glIsEnabled(GL_CLIP_PLANE0) ||
      vp[0] || vp[1] ||
      vp[2] != 224 || vp[3] != 224) {
    glCallList(base + dataid);
    return;
  }
  for (int i = 0; i < 4; ++i)
    glGetMultisamplefv(GL_SAMPLE_POSITION, i, samples[i]);
  int front = glIsEnabled(GL_CULL_FACE) && cm == GL_BACK
                  ? (face == GL_CCW ? 1 : -1)
                  : 0;
  glGetFloatv(GL_MODELVIEW_MATRIX, view);
  glGetFloatv(GL_PROJECTION_MATRIX, proj);
  float mat[16];
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row) {
      double value = 0;
      for (int k = 0; k < 4; ++k)
        value += (double)proj[k * 4 + row] * view[col * 4 + k];
      mat[col * 4 + row] = (float)value;
    }
  Pixel* p = malloc(sizeof(Pixel) * m->count);
  unsigned* kept = malloc(sizeof(unsigned) * m->size);
  if (!p || !kept) goto original;
  // llvmpipe can choose a different setup path when *any* vertex in a
  // submission needs clipping. Deleting an invisible face can then change
  // another face's rasterization. Preserve the entire original draw for a
  // mesh touching the frustum, on both the wrist and the exterior camera.
  for (int i = 0; i < m->count; ++i) {
    const float* v = c[i].v;
    float w = mat[3] * v[0] + mat[7] * v[1] + mat[11] * v[2] + mat[15];
    float x = mat[0] * v[0] + mat[4] * v[1] + mat[8] * v[2] + mat[12];
    float y = mat[1] * v[0] + mat[5] * v[1] + mat[9] * v[2] + mat[13];
    float z = mat[2] * v[0] + mat[6] * v[1] + mat[10] * v[2] + mat[14];
    if (!(w > .06f && z > 1e-5f * w && z < .99999f * w)) goto original;
    float inv = 1.f / w;
    float sx = (inv * x + 1) * .5f * vp[2], sy = (inv * y + 1) * .5f * vp[3];
    if (!(sx > .0625f && sx < vp[2] - .0625f &&
          sy > .0625f && sy < vp[3] - .0625f))
      goto original;
    p[i] = (Pixel){sx, sy};
  }
  int n = 0;
  for (int i = 0; i < m->size; i += 3) {
    const unsigned* idx = m->indices + i;
    if (keep(p, idx, front, vp[2], vp[3], samples)) {
      memcpy(kept + n, idx, 3 * sizeof(unsigned));
      n += 3;
    }
  }
  corners_kept -= m->size - n;
  if (n) {
    glPushClientAttrib(GL_CLIENT_VERTEX_ARRAY_BIT);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_NORMAL_ARRAY);
    glVertexPointer(3, GL_FLOAT, sizeof(Corner), c->v);
    glNormalPointer(GL_FLOAT, sizeof(Corner), c->n);
    if (m->uv) {
      glEnableClientState(GL_TEXTURE_COORD_ARRAY);
      glTexCoordPointer(2, GL_FLOAT, sizeof(Corner), c->uv);
    }
    glDrawElements(GL_TRIANGLES, n, GL_UNSIGNED_INT, kept);
    glPopClientAttrib();
  }
  // DrawElements leaves the current vertex attributes unspecified. Match
  // the normal and texture coordinate left by the original display list.
  const Corner* last = c + m->indices[m->size - 1];
  glNormal3fv(last->n);
  if (m->uv) glTexCoord2fv(last->uv);
  free(p);
  free(kept);
  return;
original:
  free(p);
  free(kept);
  glCallList(base + dataid);
}
#undef E
