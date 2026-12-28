"""MUJOCO_GL=egl python scripts/render_fig1_grippers.py [menagerie root]"""
from pathlib import Path
import sys
import mujoco as mj
from PIL import Image

# Render both grippers matching the requested MANO overlay examples.
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('/data/codes/grade_two/github/other/mujoco_menagerie')
out = Path('assets/fig1/v3')
out.mkdir(parents=True,exist_ok=True)
# Add Rysen Apex to the denser input row alongside Sharpa and Wuji.
apex = Path('/data/codes/grade_two/my_projects/robot/rysen_sim/third_party/rysen-description/apex_hand/mjcf/apex_hand_right/apex_hand_right.xml')
for name,xml,az,z,dist in [('panda','franka_emika_panda/hand.xml',15,.05,.31),
                           ('robotiq','robotiq_2f85/2f85.xml',105,.087,.36), ('rysen',apex,185,.11,.36)]:
    model=mj.MjModel.from_xml_path(str(root/xml))
    model.vis.global_.offwidth=model.vis.global_.offheight=900
    model.vis.headlight.ambient[:]=.35 if name=='panda' else .65
    data=mj.MjData(model)
    if name=='panda':
        data.qpos[:]=.032
    mj.mj_forward(model,data)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=model.stat.center if name=='rysen' else [0,0,z]
    cam.azimuth,cam.elevation,cam.distance=az,-14,dist
    opt=mj.MjvOption()
    opt.geomgroup[3:]=0
    with mj.Renderer(model,900,900) as r:
        r.update_scene(data,camera=cam,scene_option=opt)
        im=Image.fromarray(r.render())
        r.enable_segmentation_rendering()
        mask=Image.fromarray((r.render()[:,:,0]>=0).astype('uint8')*255)
        im.putalpha(mask)
        im.crop(mask.getbbox()).save(out/(name+'.png'))
