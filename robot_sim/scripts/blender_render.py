"""Blender headless render of the exported scene, photo-like lighting."""
import bpy
import json
import math
from mathutils import Matrix, Vector

ROOT = r"Y:/acupoint_rl"
import sys
args = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
OBJ = args[0] if len(args) > 0 else ROOT + "/outputs/scene_blender.obj"
CFG = json.load(open(args[1] if len(args) > 1 else ROOT + "/outputs/scene_blender.json"))
OUT = args[2] if len(args) > 2 else ROOT + "/outputs/blender_head.png"

# clear
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# import
try:
    bpy.ops.wm.obj_import(filepath=OBJ, use_split_groups=True, forward_axis='Y', up_axis='Z')
except TypeError:
    bpy.ops.wm.obj_import(filepath=OBJ, forward_axis='Y', up_axis='Z')

objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
print("imported", len(objs), [o.name for o in objs][:12])


def mat(name, color, metallic=0.0, rough=0.5, sss=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    try:
        bsdf.inputs["Subsurface Weight"].default_value = sss
    except Exception:
        pass
    return m


def skin_mat():
    m = bpy.data.materials.new("skin")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.45, 0.28, 0.20, 1)
    ramp.color_ramp.elements[1].color = (0.68, 0.46, 0.35, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.55
    try:
        bsdf.inputs["Subsurface Weight"].default_value = 0.08
    except Exception:
        pass
    return m


skin = skin_mat()
metal = mat("metal", (0.72, 0.74, 0.78), 0.85, 0.32)
dark = mat("dark", (0.05, 0.05, 0.06), 0.2, 0.5)
camm = mat("cam", (0.08, 0.09, 0.1), 0.5, 0.45)

for o in objs:
    n = o.name.lower()
    if "head" in n:
        o.data.materials.append(skin)
    elif "hand" in n:
        o.data.materials.append(skin)
    elif "base" in n or "world" in n:
        o.data.materials.append(dark)
    elif "d435" in n:
        o.data.materials.append(camm)
    else:
        o.data.materials.append(metal)

# world
world = bpy.data.worlds.new("W")
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.72, 0.74, 0.78, 1)
bg.inputs[1].default_value = 0.18


def area(name, loc, power, size, target=Vector((0, 0.42, 0.34))):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = power
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    d = (target - Vector(loc))
    lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return lo


area("key", (0.55, 0.05, 0.85), 18, 0.8)
area("fill", (-0.55, 0.15, 0.55), 7, 1.0)
area("rim", (0.0, 0.75, 0.75), 9, 0.7)

# camera
cd = bpy.data.cameras.new("Cam")
cd.sensor_fit = 'VERTICAL'
cd.angle = math.radians(CFG["fovy_deg"])
co = bpy.data.objects.new("Cam", cd)
bpy.context.scene.collection.objects.link(co)
R = CFG["camera_mat"]
# columns are the camera axes -> build matrix with those columns
M = Matrix(R).to_4x4()
M.translation = Vector(CFG["camera_pos"])
co.matrix_world = M
bpy.context.scene.camera = co
fw = co.matrix_world.to_3x3() @ Vector((0,0,-1))
print("CAM_POS", list(co.location), "FORWARD", list(fw))

# render
sc = bpy.context.scene
try:
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
except Exception:
    sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = CFG["width"]
sc.render.resolution_y = CFG["height"]
sc.render.filepath = OUT
sc.render.image_settings.file_format = 'PNG'
try:
    sc.eevee.taa_render_samples = 64
except Exception:
    pass
try:
    sc.view_settings.view_transform = 'AgX'
except Exception:
    pass
for o in objs:
    print("OBJ", o.name, "mats", [m.name for m in o.data.materials])
bpy.ops.render.render(write_still=True)
print("rendered", OUT)
