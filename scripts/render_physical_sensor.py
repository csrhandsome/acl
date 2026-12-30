"""Run blender -b -P scripts/render_physical_sensor.py from the paper root."""
from math import sin, cos, sqrt
import os
import bmesh
from mathutils.bvhtree import BVHTree
from pathlib import Path
import bpy

# Show the pulp pressing a GelSight-style elastomer. Model both objects in
# one scene so the nail is dorsal and the gel follows the pad at contact.
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 18
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 640
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.world = bpy.data.worlds.new('Studio')
scene.world.color = (.55, .6, .68)

def finish(obj, name, rgb, rough=.4, transmission=0):
    obj.name = name
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    inputs = mat.node_tree.nodes.get('Principled BSDF').inputs
    inputs['Base Color'].default_value = (*rgb, 1)
    inputs['Roughness'].default_value = rough
    inputs['Transmission Weight'].default_value = transmission
    inputs['IOR'].default_value = 1.41
    obj.data.materials.append(mat)

def surface(name, vertices, faces, color, **kwargs):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    for face in mesh.polygons:
        face.use_smooth = True
    finish(obj,name,color,**kwargs)
    return obj

# Match Spatial with a real MANO index mesh and diffuse ivory lighting.
# Keep the source model external. MANO_RIGHT_OBJ overrides the local path.
source = Path(os.environ.get('MANO_RIGHT_OBJ',
    Path.cwd().parents[3] / 'robot/rysen_sim/assets/mano/MANO_UV_right.obj'))
lines = source.read_text().splitlines()
xyz = [tuple(float(q)*1000 for q in l.split()[1:4]) for l in lines if l.startswith('v ')]
tri = [[int(q.split('/')[0])-1 for q in l.split()[1:]] for l in lines if l.startswith('f ')]
# Isolate the distal and middle phalanges from the spread right hand.
ids = {i: j for j,i in enumerate(i for i,(x,y,z) in enumerate(xyz)
                                  if x < -770 and -33 < z < 5)}
faces = [[ids[i] for i in f] for f in tri if all(i in ids for i in f)]
finger = surface('MANO index', [xyz[i] for i in ids], faces, (.80,.59,.37),rough=.64)
bm = bmesh.new()
bm.from_mesh(finger.data)
bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                       plane_co=(-783,0,0),plane_no=(1,0,0),clear_outer=True)
bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary])
bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
# Tilt the distal phalanx less than the middle one to seat the pulp on the gel.
a = .44
for v in bm.verts:
    x,y,z = v.co
    u,w = (x+818)*.205,(y-205)*.205
    bend = max(0,u-2.6)
    # Rotate the middle phalanx about the joint, keeping its cross section perpendicular.
    tilt = a + .25 * min(1, bend)
    v.co = ((u-bend)*cos(a)+bend*cos(a+.25)-w*sin(tilt), -(z+19)*.205,
            (u-bend)*sin(a)+bend*sin(a+.25)+w*cos(tilt))
tip = min(bm.verts,key=lambda v:v.co.z).co.copy()
for v in bm.verts:
    v.co.x -= tip.x+.65
    v.co.y -= tip.y
    v.co.z -= tip.z+.42
bm.to_mesh(finger.data)
bm.free()
finger.modifiers.new('MANO smoothing','SUBSURF').render_levels = 1
bpy.context.view_layer.update()
tree = BVHTree.FromObject(finger,bpy.context.evaluated_depsgraph_get())

# Only a single translucent gel slab, indented by the underside of the pad.
def gel(x,y):
    hit = tree.ray_cast((x,y,-2),(0,0,1),3)[0]
    if hit is None:
        return 0
    return .5*(hit.z-sqrt(hit.z**2+.008))

nx, ny = 160, 96
verts = [(x,y,gel(x,y)) for j in range(ny+1) for i in range(nx+1)
         for x,y in [(10.6*(i/nx-.5),5.55*(j/ny-.5))]]
faces = [(k,k+1,k+nx+2,k+nx+1) for j in range(ny) for i in range(nx)
         for k in [j*(nx+1)+i]]
g = surface('Compliant gel',verts,faces,(.07,.52,.61),rough=.22,transmission=.47)
solid = g.modifiers.new('Gel depth','SOLIDIFY')
solid.thickness = 1.55
edge = g.modifiers.new('Soft rim','BEVEL')
edge.width, edge.segments = .026, 3

def aim(obj):
    obj.rotation_euler = (-obj.location).to_track_quat('-Z','Y').to_euler()

bpy.ops.object.camera_add(location=(-5,-26,7))
scene.camera = bpy.context.object
aim(scene.camera)
scene.camera.location.z += 2.15
scene.camera.data.type = 'ORTHO'
scene.camera.data.ortho_scale = 13.2
for pos, power in [((-6,-9,10),2040),((6,-5,4),490),((4,4,8),440)]:
    bpy.ops.object.light_add(type='AREA',location=pos)
    lamp = bpy.context.object
    lamp.data.energy, lamp.data.size = power, 10
    aim(lamp)
scene.render.filepath = str(Path('assets/fig1/physical_sensor.png').resolve())
bpy.ops.render.render(write_still=True)
