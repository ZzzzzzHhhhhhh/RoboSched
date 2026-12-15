"""Conservative direct and reflected visibility for stock OSMesa RGB frames.

MuJoCo 3.2.3 and 3.3.2 draw a mesh from a display list when dataid >= 0.
Suppress a list only for a mesh entirely outside the direct camera *and*
every possible reflection. Keep all material setup and native draw order.
This is an opt-in optimization for the pinned LIBERO adapter, not a generic
visibility implementation. See src/render/render_gl3.c in the MuJoCo source.
"""

from __future__ import annotations

import numpy as np


def outside(centers, axes, eye, planes):
    """A positive result requires a separating plane for the full oriented box."""
    distance = (centers - eye) @ planes.T
    extent = np.abs(np.einsum("nij,ki->nkj", axes, planes)).sum(axis=2)
    slack = 1e-3 * np.linalg.norm(planes, axis=1)
    return np.any(distance + extent < -slack, axis=1)


def mirror_planes(eye, planes, g, box):
    """A virtual camera looks through a finite mirror or an unbounded plane."""
    normal = g.mat[:, 2].astype(float)
    surface = g.pos.astype(float)
    if box:
        surface += normal * g.size[2]  # MuJoCo reflects in the positive Z face.
    height = (eye - surface) @ normal
    virtual = eye - 2 * height * normal
    reflected = planes - 2 * np.outer(planes @ normal, normal)
    if not box or g.dataid >= 0 or height <= 0.005 or min(g.size[:2]) <= 0:
        return virtual, reflected
    # The default stencil quad spans [-size, size] in each face axis.
    # Restrict rays from the virtual camera to those crossing this rectangle.
    # Expand it to keep borderline cases in the native renderer.
    sides = []
    for axis, size in zip(g.mat.T[:2], g.size[:2]):
        offset = (virtual - surface) @ axis
        half = float(size) * 1.01 + 0.005
        sides.extend(((half - offset) * normal - height * axis,
                      (half + offset) * normal + height * axis))
    return virtual, np.vstack((reflected, sides))


def camera_planes(viewport, left, right):
    """Support centered, symmetric, fixed perspective cameras in mono mode."""
    for camera in (left, right):
        if (camera.orthographic or camera.frustum_width or camera.frustum_center
                or camera.frustum_top != -camera.frustum_bottom
                or camera.frustum_top <= 0 or camera.frustum_near <= 0
                or camera.frustum_top != left.frustum_top or camera.frustum_near != left.frustum_near):
            return None
    if not (np.array_equal(left.forward, right.forward) and np.array_equal(left.up, right.up)):
        return None
    eye = (left.pos.astype(float) + right.pos) * 0.5
    forward, up = left.forward.astype(float), left.up.astype(float)
    side = np.cross(forward, up)
    if any(abs(1 - v @ v) > 1e-5 for v in (forward, up, side)):
        return None
    y = 1.01 * left.frustum_top / left.frustum_near
    x = y * viewport.width / viewport.height
    planes = np.array([forward, x * forward + side, x * forward - side,
                       y * forward + up, y * forward - up])
    return eye, planes


def rejection_masks(centers, axes, views):
    """Bit 0 skips direct drawing. Bit 1 skips every potential reflection."""
    direct = outside(centers, axes, *views[0])
    reflected = (np.logical_and.reduce([outside(centers, axes, *v) for v in views[1:]])
                 if len(views) > 1 else direct)
    return direct.astype(np.uint8) + 2 * reflected.astype(np.uint8)


class VisibleMeshes:
    """Attach to one materialized OSMesa context with immutable mesh vertices."""

    pass_renderer = None
    table = None

    def __init__(self, ctx, mj, pass_renderer=None):
        self.mj = mj
        self.pass_renderer = pass_renderer
        self.pass_views = self.extra_skips = 0
        self.model = m = ctx.model._model
        self.table = pass_renderer.bind(m) if getattr(pass_renderer, "sampled", False) else None
        self.sample_views = self.tested = self.submitted = 0
        self.boxes = np.empty((m.nmesh, 6))
        for mesh in range(m.nmesh):
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start:start + m.mesh_vertnum[mesh]].astype(float)
            lo, hi = v.min(axis=0), v.max(axis=0)
            self.boxes[mesh, :3] = (hi + lo) / 2
            self.boxes[mesh, 3:] = (hi - lo) / 2 + 1e-3
        self.views = self.faces = self.skipped = 0
        original = ctx.render

        def render(width, height, camera_id=None, segmentation=False):
            if (segmentation or camera_id is None or camera_id < 0 or width > ctx.con.offWidth
                    or height > ctx.con.offHeight):
                return original(width, height, camera_id, segmentation)
            ctx.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            ctx.cam.fixedcamid = camera_id
            mj.mjv_updateScene(m, ctx.data._data, ctx.vopt, ctx.pert, ctx.cam,
                               mj.mjtCatBit.mjCAT_ALL, ctx.scn)
            self.draw(mj.MjrRect(0, 0, width, height), ctx.scn, ctx.con)

        ctx.render = render

    def classify(self, viewport, scene):
        mj, m = self.mj, self.model
        flags = mj.mjtRndFlag
        if (scene.stereo or scene.enabletransform or scene.flags[flags.mjRND_SEGMENT]
                or scene.flags[flags.mjRND_WIREFRAME]
                or (scene.flags[flags.mjRND_SHADOW] and any(
                    light.castshadow for light in scene.lights[:scene.nlight]))):
            return None
        view = camera_planes(viewport, *scene.camera)
        if view is None:
            return None
        views = [view]
        geoms, meshes, indices = [], [], []
        for index, g in enumerate(scene.geoms[:scene.ngeom]):
            if (scene.flags[flags.mjRND_REFLECTION] and g.reflectance > 0
                    and g.type in (mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_PLANE)):
                views.append(mirror_planes(*view, g, g.type == mj.mjtGeom.mjGEOM_BOX))
            if (g.type != mj.mjtGeom.mjGEOM_MESH or g.objtype != mj.mjtObj.mjOBJ_GEOM
                    or g.objid < 0):
                continue
            mesh = m.geom_dataid[g.objid]
            if mesh >= 0 and g.dataid == 2 * mesh and m.mesh_facenum[mesh] >= 128:
                geoms.append(g)
                meshes.append(mesh)
                indices.append(index)
        if not geoms:
            return None
        boxes = self.boxes[meshes]
        rotation = np.array([g.mat for g in geoms])
        centers = np.array([g.pos for g in geoms]) + np.einsum("nij,nj->ni", rotation, boxes[:, :3])
        axes = rotation * boxes[:, None, 3:]
        masks = rejection_masks(centers, axes, views)
        faces = m.mesh_facenum[meshes]
        self.views += 1
        self.faces += int(faces.sum())
        self.skipped += int(faces[masks == 3].sum())
        return geoms, indices, masks, faces

    def hidden(self, viewport, scene):
        result = self.classify(viewport, scene)
        if result is None:
            return []
        geoms, _, masks, _ = result
        return [(g, g.dataid) for g, skip in zip(geoms, masks == 3) if skip]

    def draw(self, viewport, scene, context):
        if self.pass_renderer is None:
            hidden = self.hidden(viewport, scene)
        else:
            result = self.classify(viewport, scene)
            if result is None:
                return self.mj.mjr_render(viewport, scene, context)
            geoms, indices, masks, faces = result
            extra = (masks == 1) | (masks == 2)
            split = bool(np.any(extra))
            if split or self.table is not None:
                full = np.zeros(scene.ngeom, dtype=np.uint8)
                full[indices] = masks
                self.pass_views += int(split)
                self.extra_skips += int(faces[extra].sum())
                if self.table is not None:
                    before, after = self.pass_renderer(viewport, scene, context, full, self.table)
                    self.sample_views += 1
                    self.tested += before
                    self.submitted += after
                    return
                return self.pass_renderer(viewport, scene, context, full)
            hidden = [(g, g.dataid) for g, skip in zip(geoms, masks == 3) if skip]
        try:
            for g, _ in hidden:
                g.dataid = -1
            self.mj.mjr_render(viewport, scene, context)
        finally:
            for g, dataid in hidden:
                g.dataid = dataid

    def take_stats(self):
        result = dict(bounded_views=self.views, bounded_faces=self.faces, skipped_faces=self.skipped)
        if self.pass_renderer is not None:
            result.update(split_views=self.pass_views, pass_skipped_faces=self.extra_skips)
            self.pass_views = self.extra_skips = 0
        if self.table is not None:
            result.update(sample_views=self.sample_views, tested_faces=self.tested,
                          submitted_faces=self.submitted)
            self.sample_views = self.tested = self.submitted = 0
        self.views = self.faces = self.skipped = 0
        return result
