"""Manual pixel picks on frame zero of 20261218-130805, portrait 540 x 960. Approximate pinhole camera."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=np.array([[0,0,1.25],[-.222,0,1.25],[.222,0,1.25],[-.222,0,.963],[.222,0,.963],
    [-.222,-.332,.945],[.222,-.332,.945],[.286,-.457,.955],[.219,-.462,.945],[-.219,-.461,.945]])
pixels=np.array([[293,183],[197,170],[418,202],[194,322],[397,371],[100,380],[309,447],[305,490],[263,469],[36,394]])
def cam(v):
    x,y,z,az,pitch,roll,f=v
    u=[np.cos(az),np.sin(az),0.]
    back=[np.sin(az)*np.cos(pitch),-np.cos(az)*np.cos(pitch),np.sin(pitch)]
    return np.array([x,y,z]),np.column_stack([u,np.cross(back,u),back])@Rotation.from_euler('z',roll).as_matrix(),f
def project(points,v):
    c,m,f=cam(v)
    t=(points-c)@m
    return t[:,:2]/(-t[:,2:])*[f,-f]+[270,480]
def loss(v):
    return np.r_[(project(p,v)-pixels).ravel(),v[5]*28]
def on_table(pts,v,h):
    c,m,f=cam(v)
    d=np.c_[(np.array(pts)-[270,480])/[f,-f],-np.ones(len(pts))]@m.T
    return c+d*((h-c[2])/d[:,2:])
def estimate():
    v=least_squares(loss,[.75,-1.36,1.55,.48,.44,0,745],loss='soft_l1',f_scale=5.).x
    c,m,f=cam(v)
    return dict(center=c.tolist(),xyaxes=m[:,:2].T.flatten().tolist(),fovy=float(np.degrees(2*np.arctan(480/f))),
                median_pixel_residual=float(np.median(np.linalg.norm(project(p,v)-pixels,axis=1)))),v
if __name__=='__main__':
    z,v=estimate()
    print(z,v,project(p,v).round())
    for h in [.74,.77,.80,.83,.86]:
        print(h,on_table([[49,667],[286,709],[314,600],[111,567],[408,646],[0,348],[540,515],[0,742],[383,960]],v,h)[:,:2].round(3))
