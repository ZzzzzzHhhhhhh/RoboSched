// Experimental Linux OSMesa adapter for the pinned official MuJoCo C sources.
// Called synchronously on the render thread with views into documented members.
// The Python objects outlive this call. No address crosses the call boundary.
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES 1
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <mujoco/mujoco.h>
extern void (*OSMesaGetProcAddress(const char *))(void);
extern void *OSMesaGetCurrentContext(void);

static _Thread_local PFNGLCLIPCONTROLPROC clip;
#define glClipControl clip
#define mjGLAD_GL_ARB_clip_control 1
static _Thread_local const unsigned char *rs_mask;
static _Thread_local int rs_current;

// Referenced only by the upstream label pass. Labels are rejected before drawing.
static _Thread_local int labelled;
void mjr_textActual(int font, const char* txt, const mjrContext* con,
                    float x,float y,float z,float r,float g,float b) {
  labelled = 1;
}
#include "rbound.inc"
#include "render/render_util.c"
#include "triangles.inc"
#define mjr_render rs_inner_render
#define mjr_finish rs_inner_finish
#define mjr_getError rs_inner_error
#include "render/render_gl3.c"

#define owner(addr, type, member) ((uintptr_t)(addr) - offsetof(type, member))

__attribute__((visibility("default")))
int rs_pass_version(void) {
  return mj_version() == mjVERSION_HEADER ? mjVERSION_HEADER : 0;
}

__attribute__((visibility("default")))
int rs_draw(int w, int h, int n, int capacity, int base_mesh, int buffer_w,
            const void* flags, const void* tr, const void* rotation,
            const void* fog, const void* auxw, const void* auxh,
            const unsigned char* mask) {
  if (!OSMesaGetCurrentContext() || !rs_pass_version() || !flags || !tr || !rotation ||
      !fog || !auxw || !auxh || !mask)
    return 1;
  uintptr_t scene = owner(flags, mjvScene, flags);
  uintptr_t context = owner(fog, mjrContext, fogRGBA);
  if (!scene || !context || scene != owner(tr, mjvScene, translate) ||
      scene != owner(rotation, mjvScene, rotate) ||
      context != owner(auxw, mjrContext, auxWidth) ||
      context != owner(auxh, mjrContext, auxHeight) ||
      scene % _Alignof(mjvScene) || context % _Alignof(mjrContext)) return 2;
  mjvScene *s = (mjvScene*)scene;
  const mjrContext *c = (const mjrContext*)context;
  if (s->ngeom != n || n < 1 || n > capacity || capacity != s->maxgeom ||
      !s->geoms || c->baseMesh != base_mesh || c->offWidth != buffer_w ||
      w<1 || h<1 || w>c->offWidth || h>c->offHeight || s->stereo || s->enabletransform ||
      s->flags[mjRND_SEGMENT] || s->flags[mjRND_WIREFRAME]) return 3;
  for (int i=0; i<n; i++) {
    const mjvGeom *g = s->geoms+i;
    if (g->label[0] || mask[i]>3 || (mask[i] && g->type != mjGEOM_MESH)) return 4;
  }
  if (!clip) {
    const char* ext = (const char*)glGetString(GL_EXTENSIONS);
    const char* renderer = (const char*)glGetString(GL_RENDERER);
    if (!ext || !strstr(ext, "GL_ARB_clip_control") ||
        !renderer || !strstr(renderer, "llvmpipe")) return 5;
    clip = (PFNGLCLIPCONTROLPROC) OSMesaGetProcAddress("glClipControl");
    if (!clip) return 6;
  }
  if (rs_mask) return 7;
  labelled = 0;
  rs_mask = mask;
  rs_current = 1;
  mjrRect v = {0,0,w,h};
  rs_inner_render(v, s, c);
  rs_mask = NULL;
  return labelled ? 8 : 0;
}

// Optional second entry point keeps rs_draw's ABI intact for per-pass builds.
// Geometry storage and the output counters belong to the synchronous caller.
__attribute__((visibility("default")))
int rs_draw_interior(int w, int h, int n, int capacity, int base_mesh, int buffer_w,
                    const void* flags, const void* tr, const void* rotation,
                    const void* fog, const void* auxw, const void* auxh,
                    const unsigned char* mask, const Indexed* items, int count,
                    int64_t* faces) {
  if (table || !items || !faces || count < 1 || !OSMesaGetCurrentContext())
    return 9;
  GLint array = -1, elements = -1, unit = -1;
  glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &array);
  glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &elements);
  glGetIntegerv(GL_CLIENT_ACTIVE_TEXTURE, &unit);
  if (array || elements || unit != GL_TEXTURE0 || w != 224 || h != 224)
    return 10;
  corners_seen = corners_kept = 0;
  table = items;
  limit = count;
  int result = rs_draw(w,h,n,capacity,base_mesh,buffer_w,flags,tr,rotation,
                       fog,auxw,auxh,mask);
  table = NULL;
  limit = 0;
  faces[0] = corners_seen / 3;
  faces[1] = corners_kept / 3;
  return result;
}
