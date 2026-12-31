"""Scanner-only native LOR moments and compact learned basis."""

import numpy as np


def lookup(scanner, grouping, xp):
    endpoints = xp.asarray(scanner.d.endpoints)
    xy = endpoints[0, :, :2]
    a = xy[scanner.d.start_in_ring_index].reshape(-1, 2)
    b = xy[scanner.d.end_in_ring_index].reshape(-1, 2)
    z0 = endpoints[scanner.d.start_plane_index, 0, 2]
    z1 = endpoints[scanner.d.end_plane_index, 0, 2]
    return dict(a_xy=a, b_xy=b, z_start=z0,z_end=z1,
                view=xp.asarray(grouping["vr0"]//int(grouping["shape0"][1])),
                nr=scanner.nr,planes=scanner.np)


def native_coordinates(indices, scanner, xp):
    width = int(scanner["planes"])
    row, plane = indices//width, indices%width
    a = xp.cat((scanner["a_xy"][row],scanner["z_start"][plane,None]),axis=-1) if hasattr(xp,"cat") else xp.concatenate(
        (scanner["a_xy"][row],scanner["z_start"][plane,None]),axis=-1)
    b = xp.cat((scanner["b_xy"][row],scanner["z_end"][plane,None]),axis=-1) if hasattr(xp,"cat") else xp.concatenate(
        (scanner["b_xy"][row],scanner["z_end"][plane,None]),axis=-1)
    return a,b,scanner["view"][row]


def features(a,b,xp):
    midpoint=(a+b)*(.5/120.)
    direction=b-a
    flip=(direction[:,0]<0)|((direction[:,0]==0)&(direction[:,1]<0))
    direction=direction*xp.where(flip,-1.,1.)[:,None]
    direction=direction/xp.linalg.norm(direction,axis=-1)[:,None]
    x,y,z=midpoint.T
    u,v,w=direction.T
    plucker=(y*w-z*v,z*u-x*w,x*v-y*u)
    # Transverse signed distance from the native line and axial obliqueness.
    r=(x*v-y*u)/xp.sqrt(u*u+v*v)
    a,b,c=plucker
    return xp.stack((x,y,z,x*x,x*y,x*z,y*y,y*z,z*z,u*u,u*v,u*w,v*v,v*w,w*w,
                     a,b,c,a*a,b*b,c*c,r,w,r*w),axis=-1)


def native_aggregate(indices,counts,scanner,xp,reverse=False):
    a,b,group=native_coordinates(indices,scanner,xp)
    values=features(b,a,xp) if reverse else features(a,b,xp)
    values=xp.concat((values,values[:, :1]*0+1),axis=-1) if hasattr(xp,"concat") else xp.concatenate(
        (values,values[:, :1]*0+1),axis=-1)
    if xp.__name__=="torch":
        contribution=values*counts[:,None]
        result=xp.zeros((8,values.shape[1]),device=counts.device,dtype=contribution.dtype)
        return result.scatter_add_(0,group.long()[:,None].expand_as(contribution),contribution)
    return xp.stack([xp.bincount(group,weights=values[:,j]*counts,minlength=8)
                     for j in range(values.shape[1])],axis=-1)


def cell_approximation(geometry):
    """Render the same polynomial at the coarse cell representative coordinates."""
    s=geometry["shape0"]
    theta,r,z,o=np.meshgrid((np.arange(s[0])+.5)*np.pi/s[0],
        geometry["radial0"],geometry["axial0"],geometry["oblique0"],indexing="ij")
    n=np.stack((np.cos(theta),np.sin(theta),theta*0),axis=-1)
    midpoint=n*r[...,None]
    midpoint[...,2]=z
    d=np.stack((np.sin(theta),-np.cos(theta),o*.20/17),axis=-1)*100
    a=(midpoint-d).reshape(-1,3)
    b=(midpoint+d).reshape(-1,3)
    polynomial=features(a,b,np)
    return np.concatenate((polynomial,np.ones((len(a),1))),axis=-1).astype(np.float32).reshape(8,-1,25)
