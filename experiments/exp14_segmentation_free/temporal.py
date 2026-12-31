"""Fisher-weighted smoothing and sparse SE(3) trajectory optimization."""

from time import perf_counter

import numpy as np
from scipy.sparse import block_diag, coo_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp


def transforms(x):
    out=np.broadcast_to(np.eye(4),(len(x),4,4)).copy()
    out[:,:3,:3]=Rotation.from_euler("xyz",x[:,3:],degrees=True).as_matrix()
    out[:,:3,3]=x[:,:3]
    return out


def chart(matrices):
    return np.c_[matrices[:,:3,3],Rotation.from_matrix(matrices[:,:3,:3]).as_euler("xyz",degrees=True)]


def cross(w):
    a,b,c=w.T
    z=np.zeros_like(a)
    return np.stack((z,-c,b,c,z,-a,-b,a,z),axis=-1).reshape(-1,3,3)


def exponential(x, radius):
    delta=np.broadcast_to(np.eye(4),(len(x),4,4)).copy()
    w=x[:,3:]/radius
    angle=np.linalg.norm(w,axis=1)
    j=cross(w)
    u=.5*np.sinc(angle/(2*np.pi))**2
    v=np.full_like(angle,1/6)
    valid=angle>1e-3
    v[valid]=(angle[valid]-np.sin(angle[valid]))/angle[valid]**3
    J=np.eye(3)+u[:,None,None]*j+v[:,None,None]*(j@j)
    delta[:,:3,:3]=Rotation.from_rotvec(w).as_matrix()
    delta[:,:3,3]=np.einsum("nij,nj->ni",J,x[:,:3])
    return delta


def inverse(t):
    result=t.copy()
    result[:,:3,:3]=t[:,:3,:3].transpose(0,2,1)
    result[:,:3,3]=-np.einsum("nij,nj->ni",result[:,:3,:3],t[:,:3,3])
    return result


def increment(left,right,radius):
    relative=right@inverse(left)
    w=Rotation.from_matrix(relative[:,:3,:3]).as_rotvec()
    angle=np.linalg.norm(w,axis=1)
    j=cross(w)
    v=np.full_like(angle,1/12)
    valid=angle>1e-3
    v[valid]=(1-.5*angle[valid]/np.tan(.5*angle[valid]))/angle[valid]**2
    inv_j=np.eye(3)-.5*j+v[:,None,None]*(j@j)
    return np.c_[np.einsum("nij,nj->ni",inv_j,relative[:,:3,3]),radius*w]


def derivative(n):
    return kron(diags([-1.,1.],[0,1],shape=(n-1,n)),eye(6),format="csr")


def rts(x,info,strength,units,kind="first",delta=.45):
    """Batch form of the diffuse-prior Gaussian random-walk Kalman smoother."""
    scaled=x*units
    normal=info/units[None,:,None]/units[None,None,:]
    w=block_diag(normal,format="csr")
    d=derivative(len(x))
    if kind=="second":
        d=derivative(len(x)-1)@d
    result=scaled.ravel()
    for _ in range(5 if kind=="huber" else 1):
        weights=np.ones(d.shape[0])
        if kind=="huber":
            norms=np.linalg.norm((d@result).reshape(-1,6),axis=1)
            weights=np.repeat(delta/np.maximum(norms,delta),6)
        result=spsolve(w+strength*(d.T@d.multiply(weights[:,None])),w@scaled.ravel())
    return result.reshape(x.shape)/units


def interpolate(samples, centers, grid):
    if len(centers)==1:
        return np.broadcast_to(samples[0],(len(grid),6)).copy()
    clamped=grid.clip(centers[0],centers[-1])
    translation=np.column_stack([np.interp(clamped,centers,col) for col in samples[:,:3].T])
    rotation=Slerp(centers,Rotation.from_euler("xyz",samples[:,3:],degrees=True))(clamped)
    return np.c_[translation,rotation.as_euler("xyz",degrees=True)]


def penalty(t, kind, radius, delta, jacobian=False):
    v=increment(t[:-1],t[1:],radius)
    if kind=="second":
        d=derivative(len(v))
        r=(d@v.ravel()).reshape(-1,6)
    else:
        d=None
        r=v
    norms=np.linalg.norm(r,axis=1)
    weights=np.ones(len(r))
    value=.5*norms**2
    if kind=="huber":
        high=norms>delta
        value[high]=delta*(norms[high]-.5*delta)
        weights[high]=delta/norms[high]
    if not jacobian:
        return float(value.sum())
    h=.001
    step=np.eye(6)*h
    dl,dr=[],[]
    for q in step:
        plus,minus=(exponential(np.broadcast_to(sign*q,(len(v),6)),radius) for sign in (1,-1))
        dl.append((increment(t[:-1]@plus,t[1:],radius)-increment(t[:-1]@minus,t[1:],radius))/(2*h))
        dr.append((increment(t[:-1],t[1:]@plus,radius)-increment(t[:-1],t[1:]@minus,radius))/(2*h))
    rows=np.repeat(np.arange(6*len(v)),6)
    cols=(np.arange(len(v))[:,None,None]*6+np.arange(6)[None,None,:]+np.zeros((1,6,1),int)).ravel()
    values=np.r_[np.stack(dl,axis=-1).ravel(),np.stack(dr,axis=-1).ravel()]
    j=coo_matrix((values,(np.r_[rows,rows],np.r_[cols,cols+6])),
                  shape=(6*len(v),6*len(t))).tocsr()
    if d is not None:
        j=d@j
    return float(value.sum()),r.ravel(),j,np.repeat(weights,6)


def chart_jacobian(t,radius):
    h=.001
    return np.stack([(chart(t@exponential(np.broadcast_to(q,(len(t),6)),radius))-
                      chart(t@exponential(np.broadcast_to(-q,(len(t),6)),radius)))/(2*h)
                     for q in np.eye(6)*h],axis=-1)


def optimize(model, observations, initial, fisher, kind, strength, config):
    """Use the occupied-bin Poisson NLL plus the full LOR sensitivity mass."""
    radius,delta=config["rotation_scale_radius_mm"],config["huber_delta_mm"]
    t=transforms(initial)
    log=[]
    began=perf_counter()
    def data(matrices, gradient):
        values=[]
        for ob,x in zip(observations,chart(matrices),strict=True):
            values.append(model.calculate(ob,x,gradient))
        return sum(v for v,_ in values),np.array([g for _,g in values]) if gradient else None
    for iteration in range(config["joint_iterations"]):
        value,g=data(t,True)
        p,r,j,w=penalty(t,kind,radius,delta,True)
        mapping=chart_jacobian(t,radius)
        wt=j.multiply(w[:,None])
        blocks=mapping.transpose(0,2,1)@fisher@mapping
        ridge=.025*np.trace(blocks,axis1=1,axis2=2)/6
        hessian=block_diag(blocks+ridge[:,None,None]*np.eye(6),format="csr")+strength*(j.T@wt)
        grad=np.einsum("nji,nj->ni",mapping,g).ravel()+strength*(j.T@(w*r))
        step=spsolve(hessian,-grad).reshape(initial.shape)
        value_total=value+strength*p
        accepted=0.
        attempted=0
        for fraction in (1.,.5,.25):
            attempted+=1
            trial=t@exponential(step*fraction,radius)
            score,_=data(trial,False)
            q=penalty(trial,kind,radius,delta)
            if score+strength*q<value_total:
                t=trial
                accepted=fraction
                break
        log.append(dict(iteration=iteration+1,nll_before=value,nll_after=score if accepted else value,
                        penalty_before=p,penalty_after=q if accepted else p,step_fraction=accepted,
                        attempts=attempted,seconds=perf_counter()-began))
        if not accepted:
            break
    return chart(t),log
