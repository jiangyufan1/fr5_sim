"""Same articulated hand as the Isaac asset. A prescribed wrist replaces the arm solver."""
from pathlib import Path
import xml.etree.ElementTree as ET
import sys, numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent/'FR5_Aero'
S=ROOT/'rl'
sys.path.insert(0,str(S))
from upright import SIZES
from upright_shapes import mesh, inertia
from cup_model import moments,solids
def fmt(x):return ' '.join('%.14g'%a for a in np.ravel(x))
for kind in ['round','box','hex','cup']:
    src=ROOT/'source/tetheria/right_hand.xml'
    root=ET.parse(src).getroot()
    for x in list(root):
        if x.tag not in ('compiler','worldbody','default','asset'):root.remove(x)
    root.find('compiler').set('meshdir','../FR5_Aero/source/tetheria/assets')
    ET.SubElement(root,'option',timestep=str(1/1920),gravity='0 0 -9.81',integrator='implicitfast',iterations='40',tolerance='1e-11')
    w=root.find('worldbody')
    wrist=w.find('body')
    palm=wrist.find('body')
    w.remove(wrist)
    w.append(palm)
    palm.attrib.update(mocap='true',pos='0 0 0',quat='1 0 0 0',childclass='tetheria_rh')
    for body in palm.iter('body'):
        for geom in body.findall('geom'):
            geom.attrib.update(contype='1' if geom.get('mesh') else '0',conaffinity='0')
        for j in body.findall('joint'):j.set('frictionloss','0')
    ET.SubElement(w,'geom',name='table',type='plane',pos='0 0 0',size='2 2 .01',contype='2',conaffinity='1',solref='.002 1',friction='.7 .005 .001')
    o=ET.SubElement(w,'body',name='workpiece',pos='0 0 .06')
    ET.SubElement(o,'freejoint')
    I=moments(1.) if kind=='cup' else inertia(kind,*SIZES[kind],1.)
    ET.SubElement(o,'inertial',mass='1',diaginertia=fmt(I),pos='0 0 0')
    parts=list(solids()) if kind=='cup' else [('item',mesh(kind,*SIZES[kind])[0])]
    for name,v in parts:
        ET.SubElement(root.find('asset'),'mesh',name=name,vertex=fmt(v))
        ET.SubElement(o,'geom',name='payload_'+name,type='mesh',mesh=name,contype='4',conaffinity='3',solref='.002 1',friction='.7 .005 .001')
    ET.ElementTree(root).write(D/(kind+'.xml'))
