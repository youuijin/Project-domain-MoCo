"""Fused CUDA lookup and piecewise-linear pose derivative for occupied LORs."""
import cupy as cp
import numpy as np

from ..exp01_motion_modeling.run import rigid
from .likelihood import Likelihood

KERNEL=cp.RawKernel(r'''


__device__ float dot3(const float* row, const float *p) {
    return row[0]*p[0]+row[1]*p[1]+row[2]*p[2];
}

extern "C" __global__ void lookup(
    const float* first, const float* last, const float* matrix, const float* jac,
    const float* table, const float* params, const int* shape, const float* bounds,
    float scale, float bg, int count, bool differentiate, float* out, float* grad
) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    const float* start=first+i*3;
    float delta[3]={last[3*i]-start[0],last[3*i+1]-start[1],last[3*i+2]-start[2]};
    float a[3], d[3];
    for (int k=0;k<3;k++) {
        a[k]=dot3(matrix+4*k,start)+matrix[4*k+3];
        d[k]=dot3(matrix+4*k,delta);
    }
    float h=hypotf(d[0],d[1]);
    float sign=(d[1]<0 || (d[1]==0 && d[0]<0)) ? -1.f : 1.f;
    float ux=d[0]*sign/h, uy=d[1]*sign/h;
    float theta=atan2f(uy,ux);
    float rad=-a[0]*uy+a[1]*ux;
    float along=a[0]*ux+a[1]*uy;
    float k=d[2]/(sign*h);
    float z=a[2]-k*along;
    float coord[4]={theta,rad,z,k};
    float p[3]={-rad*uy,rad*ux,z};
    float u[3]={ux,uy,k};
    const float infinity=__int_as_float(0x7f800000);
    const float nan_value=__int_as_float(0x7fc00000);
    float lower=-infinity, upper=infinity;
    bool miss=false;
    for (int j=0;j<3;j++) {
        if (fabsf(u[j])<1e-7f) {
            miss=miss || p[j]<bounds[j] || p[j]>bounds[3+j];
        } else {
            float t0=(bounds[j]-p[j])/u[j], t1=(bounds[3+j]-p[j])/u[j];
            lower=fmaxf(lower,fminf(t0,t1));
            upper=fminf(upper,fmaxf(t0,t1));
        }
    }
    if (miss || lower>upper) {
        out[i]=bg;
        if (differentiate) for (int j=0;j<6;j++) grad[i*6+j]=0.f;
        return;
    }
    int cell[4];
    float fractional[4];
    for (int j=0;j<4;j++) {
        float c=(coord[j]-params[j])/params[4+j]+(j==0 ? 3.f : 0.f);
        if (!isfinite(c) || c<0 || c>shape[j]-1) {
            out[i]=nan_value;
            if (differentiate) for (int j=0;j<6;j++) grad[i*6+j]=nan_value;
            return;
        }
        cell[j]=min((int)floorf(c),shape[j]-2);
        fractional[j]=c-cell[j];
    }
    float value=0.f, gradient[4]={0.f,0.f,0.f,0.f};
    for (int mask=0;mask<16;mask++) {
        unsigned long long offset=0;
        float w[4];
        for (int j=0;j<4;j++) {
            int high=(mask>>j)&1;
            offset=offset*shape[j]+cell[j]+high;
            w[j]=high ? fractional[j] : 1.f-fractional[j];
        }
        float rate=table[offset];
        value+=w[0]*w[1]*w[2]*w[3]*rate;
        if (differentiate) {
            for (int j=0;j<4;j++) {
                float weight=(mask>>j)&1 ? rate : -rate;
                for (int m=0;m<4;m++) if (m!=j) weight*=w[m];
                gradient[j]+=weight;
            }
        }
    }
    out[i]=fmaxf(value,0.f)*scale+bg;
    if (!differentiate) return;
    for (int j=0;j<4;j++) gradient[j]*=scale/params[4+j];
    for (int j=0;j<6;j++) {
        const float* block=jac+12*j;
        float da[3], dd[3];
        for (int m=0;m<3;m++) {
            da[m]=dot3(block+4*m,start)+block[4*m+3];
            dd[m]=dot3(block+4*m,delta);
        }
        float dt=sign*(ux*dd[1]-uy*dd[0])/h;
        float dr=-da[0]*uy+da[1]*ux-along*dt;
        float ds=da[0]*ux+da[1]*uy+rad*dt;
        float dk=(dd[2]-k*(ux*dd[0]+uy*dd[1]))/(sign*h);
        float dz=da[2]-k*ds-along*dk;
        grad[6*i+j]=gradient[0]*dt+gradient[1]*dr+gradient[2]*dz+gradient[3]*dk;
    }
}
''',"lookup")


class FusedLikelihood(Likelihood):
    tiled=False

    def __init__(self,case,ref,table,mass,obs):
        super().__init__(case,ref,table,mass,obs)
        self.params=cp.asarray(np.r_[table.origin,table.spacing],dtype=cp.float32)
        self.shape=cp.asarray(table.data.shape,dtype=cp.int32)
        self.y=self.y.astype(cp.float32)

    def launch(self,x,gradient=False):
        def matrix(pose):
            return np.linalg.inv(rigid(pose,self.case.center).matrix())[:3].copy()
        m=matrix(x)
        jac=np.zeros((6,3,4),dtype=np.float32)
        if gradient:
            for i,d in enumerate(np.eye(6)*.002):
                jac[i]=(matrix(x+d)-matrix(x-d))/.004
        matrix_device=cp.asarray(m,dtype=cp.float32)
        jac_device=cp.asarray(jac)

        def dispatch(end,table,params,shape):
            n=len(end[0])
            rate=cp.empty(n,dtype=cp.float32)
            grad=cp.empty((n,6) if gradient else (1,),dtype=cp.float32)
            KERNEL(((n+255)//256,),(256,),(*end,matrix_device,jac_device,table.data,params,shape,
                   table.support,np.float32(self.scale),np.float32(self.bg),np.int32(n),np.bool_(gradient),rate,grad))
            return rate,grad

        rate,grad=dispatch(self.end,self.table,self.params,self.shape)
        outer=self.table.outer
        if self.tiled and outer is not None:
            missing=~cp.isfinite(rate)
            if bool(cp.any(missing)):
                params=cp.asarray(np.r_[outer.origin,outer.spacing],dtype=cp.float32)
                shape=cp.asarray(outer.data.shape,dtype=cp.int32)
                result,differential=dispatch(tuple(a[missing] for a in self.end),outer,params,shape)
                rate[missing]=result
                if gradient:
                    grad[missing]=differential
        self.calls+=1
        return rate,grad

    def rates(self,x):
        rate=self.launch(x)[0]
        if self.table.outer is not None and bool(cp.any(~cp.isfinite(rate))):
            return super().rates(x)
        return rate

    def value(self,x):
        rate=self.rates(x)
        if bool(cp.any(~cp.isfinite(rate)|(rate<=0))):
            return np.inf
        return float((self.total(x)-cp.sum(self.y*cp.log(rate),dtype=cp.float64))/self.target)

    def differential(self,x,with_hessian=False):
        base,j=self.launch(x,True)
        if self.table.outer is not None and bool(cp.any(~cp.isfinite(base))):
            return super().differential(x,with_hessian)
        if bool(cp.any(~cp.isfinite(base)|(base<=0))):
            return np.inf,None,None
        value=float((self.total(x)-cp.sum(self.y*cp.log(base),dtype=cp.float64))/self.target)
        h=.01
        directions=np.eye(6)*h
        mass=np.array([(self.total(x+d)-self.total(x-d))/(2*h) for d in directions])
        gradient=(mass-cp.asnumpy((self.y/base)@j))/self.target
        curvature=None
        if with_hessian:
            weighted=j*(cp.sqrt(self.y)/base)[:,None]
            curvature=cp.asnumpy(weighted.T@weighted).astype(np.float64)/self.target
            curvature+=np.eye(6)*max(1e-9,.025*np.trace(curvature)/6)
        return value,gradient,curvature


class TiledFusedLikelihood(FusedLikelihood):
    tiled=True
