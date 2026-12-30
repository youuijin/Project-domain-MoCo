"""Image-adjoint gradient of the occupied-LOR Poisson objective."""
from time import perf_counter

import cupy as cp
import numpy as np
from scipy.optimize import minimize

from ..exp01_motion_modeling.run import clock, nll, rigid
from ..exp02_projection_compression.run import SparseObjective


def pull_transform(pose, center, spacing, origin):
    """Return the index-space inverse map and its six analytic derivatives."""
    unit = np.diag(spacing)
    inverse_unit = np.diag(1 / np.asarray(spacing))
    a, b, c = np.deg2rad(pose[3:])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    generators = np.array([[[0, 0, 0], [0, 0, -1], [0, 1, 0]],
                           [[0, 0, 1], [0, 0, 0], [-1, 0, 0]],
                           [[0, -1, 0], [1, 0, 0], [0, 0, 0]]])
    rotation = (rz @ ry @ rx).T
    derivatives = np.array([rz @ ry @ rx @ generators[0],
                            rz @ ry @ generators[1] @ rx,
                            rz @ generators[2] @ ry @ rx]).transpose(0, 2, 1) * (np.pi / 180)
    offset = origin - center - pose[:3]
    affine = np.column_stack((inverse_unit @ rotation @ unit,
                              inverse_unit @ (rotation @ offset + center - origin)))
    jacobian = np.zeros((6, 3, 4))
    jacobian[:3, :, 3] = (-inverse_unit @ rotation).T
    jacobian[3:, :, :3] = inverse_unit @ derivatives @ unit
    jacobian[3:, :, 3] = (inverse_unit @ derivatives @ offset)
    return affine.round(12), jacobian


# Every thread contracts a voxel's three trilinear slopes with the six pose
# derivatives. Only the six block reductions are materialized.
CONTRACT = cp.RawKernel(r'''
extern "C" {
__device__ float voxel(const float* x, int i, int j, int k, int ny, int nz) {
    return x[(i*ny+j)*nz+k];
}
__global__ void contract(const float* image, const float* weight, const double* map,
    const double* deriv, const int nx, const int ny, const int nz, double* partial) {
    __shared__ double scratch[6][128];
    const int lane=threadIdx.x;
    const int id=blockIdx.x*blockDim.x+lane;
    const int lengths[3]={nx,ny,nz};
    double result[6]={};
    if (id<nx*ny*nz && weight[id]!=0) {
        int plane=ny*nz;
        double r[4]={double(id/plane),double((id/nz)%ny),double(id%nz),1.};
        double q[3]={};
        int index[3]={};
        double fraction[3]={};
        bool inside=true;
        for (int d=0; d<3; ++d) {
            for (int j=0; j<4; ++j) q[d]+=map[4*d+j]*r[j];
            if (fabs(q[d]-nearbyint(q[d]))<1e-9) q[d]=nearbyint(q[d]);
            inside &= q[d]>=0 && q[d]<=lengths[d]-1;
            index[d]=max(0,min(lengths[d]-2,(int)floor(q[d])));
            fraction[d]=q[d]-index[d];
        }
        if (inside) {
            double slope[3]={};
            for (int d=0; d<3; ++d) {
                int e=(d+1)%3, f=(d+2)%3;
                int p[3]={index[0],index[1],index[2]};
                for (int ie=0; ie<2; ++ie) for (int jf=0; jf<2; ++jf) {
                    p[e]=index[e]+ie;
                    p[f]=index[f]+jf;
                    double w=(ie ? fraction[e] : 1-fraction[e]) *
                             (jf ? fraction[f] : 1-fraction[f]);
                    // Interior knots use the symmetric derivative. The outer
                    // zero-padding discontinuity has no two-sided derivative.
                    bool knot=fraction[d]==0 && index[d]>0;
                    p[d]=index[d]+1;
                    double hi=voxel(image,p[0],p[1],p[2],ny,nz);
                    p[d]=index[d]-(knot ? 1 : 0);
                    double lo=voxel(image,p[0],p[1],p[2],ny,nz);
                    slope[d]+=w*(hi-lo)*(knot ? .5 : 1.);
                }
            }
            for (int k=0; k<6; ++k)
                for (int d=0; d<3; ++d)
                    for (int j=0; j<4; ++j)
                        result[k]+=weight[id]*slope[d]*deriv[12*k+4*d+j]*r[j];
        }
    }
    for (int k=0; k<6; ++k) scratch[k][lane]=result[k];
    __syncthreads();
    for (int s=64; s>0; s/=2) {
        if (lane<s) for(int k=0; k<6; ++k) scratch[k][lane]+=scratch[k][lane+s];
        __syncthreads();
    }
    if (!lane) for (int k=0; k<6; ++k) partial[k*gridDim.x+blockIdx.x]=scratch[k][0];
}
}
''', 'contract')


class AdjointObjective(SparseObjective):
    def __init__(self, scanner, image, center, base, obs):
        super().__init__(scanner, image, center, base, obs)
        self.y = self.y.astype(cp.float32)
        self.sensitivity_scale = np.float32(self.scale / self.target)
        self.background_mass = self.bg * scanner.nvalid
        self.gradient_times = {k: 0. for k in ("warp_s", "forward_s", "backward_s", "derivative_s", "likelihood_s")}
        self.backward_calls = 0
        self.warp_calls = 0

    def calculate(self, x, derivative=None, step=.05):
        t = clock()
        moved = self.scanner.warp(self.image, rigid(x, self.center))
        self.warp_calls += 1
        t1 = clock()
        rates = self.op(moved) * self.scale + self.bg
        t2 = clock()
        mass = self.scanner.mass(moved) * self.scale + self.background_mass
        value = nll(mass, rates, self.y)[0] / self.target
        t3 = clock()
        self.gradient_times["warp_s"] += t1 - t
        self.gradient_times["forward_s"] += t2 - t1
        self.gradient_times["likelihood_s"] += t3 - t2
        if derivative is None or not np.isfinite(value):
            return value, None
        adjoint = self.sensitivity_scale * (self.scanner.sens - self.op.adjoint(self.y / rates))
        self.backward_calls += 1
        t4 = clock()
        self.gradient_times["backward_s"] += t4 - t3
        if derivative == "image_fd":
            g = []
            for direction in np.eye(6) * step:
                plus = self.scanner.warp(self.image, rigid(x + direction, self.center))
                minus = self.scanner.warp(self.image, rigid(x - direction, self.center))
                g.append(cp.sum(adjoint * (plus - minus), dtype=cp.float64))
            gradient = cp.asnumpy(cp.stack(g)) / (2 * step)
            self.warp_calls += 12
        elif derivative == "analytic":
            grid = self.scanner.grid
            affine, jac = pull_transform(x, self.center, grid.spacing, grid.origin)
            blocks = (self.image.size + 127) // 128
            partial = cp.empty((6, blocks), dtype=cp.float64)
            CONTRACT((blocks,), (128,), (self.image, cp.ascontiguousarray(adjoint), cp.asarray(affine),
                                          cp.asarray(jac), *map(np.int32, self.image.shape), partial))
            gradient = cp.asnumpy(partial.sum(axis=1))
        else:
            raise ValueError(derivative)
        self.gradient_times["derivative_s"] += clock() - t4
        return value, gradient


class StopFit(Exception):
    pass


def fit(objective, initial, method="numerical", *, budget=200, deadline=None, rules=None, reuse_initial=False, max_updates=None):
    """Track actual objective calls and accepted L-BFGS-B iterations separately."""
    trace, accepted = [], []
    initial = np.clip(initial, -18, 18)
    t0 = perf_counter()
    stop_reason = ""
    successive = 0
    initial_result = None

    def evaluate(x):
        nonlocal initial_result
        if initial_result is not None:
            _,cached_value,cached_pose,cached_gradient = initial_result
            initial_result = None
            if np.array_equal(x,cached_pose):
                return cached_value if method=="numerical" else (cached_value,cached_gradient)
        if len(trace) >= budget:
            raise StopFit("evaluation budget")
        if deadline is not None and trace and perf_counter() - t0 >= deadline:
            raise StopFit("wall clock")
        if np.isfinite(x).all():
            value, gradient = objective.calculate(x, None if method == "numerical" else method)
        else:
            value, gradient = np.inf, None
        trace.append((perf_counter()-t0, float(value), x.copy(), gradient))
        return value if method == "numerical" else (value, gradient if gradient is not None else np.full(6, np.nan))

    def callback(intermediate_result):
        nonlocal successive
        x = intermediate_result.x
        value = intermediate_result.fun
        delta = np.linalg.norm(x - (accepted[-1][4] if accepted else initial))
        old = accepted[-1][3] if accepted else trace[0][1]
        change = abs(value-old) / max(1., abs(old)) if np.isfinite(old) else np.inf
        match = next((r for r in reversed(trace) if np.array_equal(r[2],x)),None)
        gradient = np.linalg.norm(match[3],np.inf) if match is not None and match[3] is not None else np.nan
        if not np.isfinite(gradient) and match is not None and method == "numerical":
            found = {}
            for _,f,q,_ in reversed(trace):
                diff = q-x
                axis = np.flatnonzero(np.abs(diff)>1e-10)
                if len(axis)==1 and np.isclose(abs(diff[axis[0]]),.05) and np.isfinite(f):
                    found.setdefault(axis[0],(f-value)/diff[axis[0]])
                if len(found)==6:
                    gradient = max(map(abs,found.values()))
                    break
        accepted.append((len(trace),perf_counter()-t0,delta,value,x.copy(),change,gradient))
        if max_updates is not None and len(accepted)>=max_updates:
            raise StopFit("update budget")
        if rules:
            small = change < rules["relative"]
            successive = successive+1 if small else 0
            if successive>=rules["patience"] and (delta<rules["update"] or gradient<rules["gradient"]):
                raise StopFit("combined stopping")

    try:
        evaluate(initial)
        candidate = initial
        if not np.isfinite(trace[-1][1]):
            for step in (.4, 1.5, 3.):
                for move in step*np.vstack((np.eye(6),-np.eye(6))):
                    evaluate(np.clip(initial+move,-18,18))
                finite=[r for r in trace if np.isfinite(r[1])]
                if finite:
                    candidate=min(finite,key=lambda r:r[1])[2]
                    break
        if any(np.isfinite(r[1]) for r in trace):
            if reuse_initial:
                initial_result=next(r for r in reversed(trace) if np.array_equal(candidate,r[2]))
            with np.errstate(invalid="ignore"):
                result = minimize(evaluate,candidate,method="L-BFGS-B",jac=method!="numerical",
                                  bounds=[(-18.,18.)]*6,callback=callback,
                                  options={"eps":.05,"ftol":1e-10,"gtol":2e-6,"maxls":7})
            stop_reason=str(result.message)
        else:
            stop_reason="no finite start"
    except StopFit as exc:
        stop_reason=str(exc)
    elapsed=perf_counter()-t0
    finite=[r for r in trace if np.isfinite(r[1])]
    best=min(finite,key=lambda r:r[1]) if finite else (np.nan,np.inf,np.full(6,np.nan),None)
    return dict(x=best[2],finite=bool(finite),trace=trace,accepted=accepted,elapsed=elapsed,status=stop_reason,
                overshoot=max(0.,elapsed-deadline) if deadline is not None else 0.)
