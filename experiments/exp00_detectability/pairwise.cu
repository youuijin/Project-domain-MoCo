// A thread handles one (four native views, axial plane) profile in one pair.
// Slot order is pooled radial, native view within the pool, native radial.
struct Draw {
    const double* cdf;
    const short* slots;
    int n, bin;
    __device__ int slot(int width) { return bin<n ? slots[bin] : width; }
    double scale;
    unsigned long long state;

    __device__ double uniform() {
        state += 0x9e3779b97f4a7c15ULL;
        unsigned long long x = state;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return ((x >> 12) + 0.5) * 0x1.0p-52;
    }

    __device__ double next() {
        if (!n) { bin=0; return 0; }
        double boundary = bin < 0 ? 0.0 : cdf[bin];
        if (scale == 0) {
            while (++bin < n) {
                double value = cdf[bin] - boundary;
                if (value > 0) return value;
            }
            return 0;
        }
        // Exponential arrival in cumulative intensity, followed by the
        // remaining Poisson counts within the occupied bin.
        double target = boundary - log(uniform()) / scale;
        if (target >= cdf[n - 1]) {
            bin = n;
            return 0;
        }
        int lo = bin + 1;
        int hi = min(lo + 4, n - 1);
        for (int step = 8; cdf[hi] <= target; step *= 2) {
            lo = hi + 1;
            hi = min(hi + step, n - 1);
        }
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cdf[mid] <= target) lo = mid + 1;
            else hi = mid;
        }
        bin = lo;
        double remaining = (cdf[bin] - target) * scale;
        double count = 1;
        while ((remaining += log(uniform())) > 0) ++count;
        return count;
    }
};

// Bivariate sufficient statistics of transverse midpoint. The axial
// coordinate is constant within a profile and added before the reduction.
struct Stats {
    double a[11], b[11], ab, dev, moments[3], eligible;
    __device__ void init() {
        for (int i=0; i<11; ++i) a[i] = b[i] = 0;
        ab = dev = eligible = 0;
        for (int i=0; i<3; ++i) moments[i] = 0;
    }
    __device__ void bin(double u, double v, const float* xy) {
        double x=xy[0], y=xy[1];
        a[0]+=u; a[1]+=u*u; a[2]+=u*x; a[3]+=u*y;
        a[5]+=u*x*x; a[6]+=u*x*y; a[8]+=u*y*y;
        b[0]+=v; b[1]+=v*v; b[2]+=v*x; b[3]+=v*y;
        b[5]+=v*x*x; b[6]+=v*x*y; b[8]+=v*y*y;
        ab += u*v;
        double pooled = (u+v)*0.5;
        if (u>0) dev += 2*u*log(u/pooled);
        if (v>0) dev += 2*v*log(v/pooled);
    }
    __device__ void profile(const double* m) {
        if (m[0]<2 || m[3]<2) return;
        double w=fmin(m[0],m[3]), x=m[1]/m[0], y=m[4]/m[3];
        double delta=x-y;
        double var=fmax(0.,m[2]/m[0]-x*x)-fmax(0.,m[5]/m[3]-y*y);
        moments[0]+=w*delta*delta;
        moments[1]+=w*var*var;
        moments[2]+=w;
        ++eligible;
    }
    __device__ void write(double* dest, long stride, float z) {
        a[4]=a[0]*z; a[7]=a[2]*z; a[9]=a[3]*z; a[10]=a[4]*z;
        b[4]=b[0]*z; b[7]=b[2]*z; b[9]=b[3]*z; b[10]=b[4]*z;
        for(int j=0;j<11;++j) {
            dest[j*stride]=a[j];
            dest[(j+11)*stride]=b[j];
        }
        dest[22*stride]=ab; dest[23*stride]=dev;
        for(int j=0;j<3;++j) dest[(24+j)*stride]=moments[j];
        dest[27*stride]=eligible;
    }
};

extern "C" __global__ void score(
 const double* a, const short* ai, const long* ao,
 const double* b, const short* bi, const long* bo,
 const int* profiles, const int active,
 const int planes, const int width, const float* native, const float* pooled,
 const float* axial, const double scale, const unsigned long long* seeds,
 const int repeats, double* output
) {
    long job=(long)blockDim.x*blockIdx.x+threadIdx.x;
    long jobs=(long)active*repeats;
    if (job>=jobs) return;
    int profile=profiles[job%active], trial=job/active;
    int group=profile/planes;
    auto seed=seeds[trial]+(unsigned long long)profile*0xd1342543de82ef95ULL;
    long ap=ao[profile],bp=bo[profile];
    Draw first={a+ap,ai+ap,(int)(ao[profile+1]-ap),-1,scale,seed};
    Draw second={b+bp,bi+bp,(int)(bo[profile+1]-bp),-1,scale,seed^0xa0761d6478bd642fULL};
    double u=first.next(),v=second.next();
    double m[4][6]={}, pm[6]={};
    Stats s,t;
    s.init(); t.init();
    int pool=-1;
    double p=0,q=0;
    while (first.bin<first.n || second.bin<second.n) {
        int f=first.slot(width), g=second.slot(width);
        int i=min(f,g), j=i/16;
        if (j!=pool && pool>=0) {
            const float* info=pooled+(group*(width/16)+pool)*3;
#ifndef NATIVE_ONLY
            t.bin(p,q,info);
            double r=info[2];
            pm[0]+=p; pm[1]+=p*r; pm[2]+=p*r*r;
            pm[3]+=q; pm[4]+=q*r; pm[5]+=q*r*r;
#endif
            p=q=0;
        }
        pool=j;
        double x=0,y=0;
        if (i==f) { x=u; u=first.next(); }
        if (i==g) { y=v; v=second.next(); }
#ifndef POOLED_ONLY
        auto info=native+((long)group*width+i)*3;
        s.bin(x,y,info);
        double r=info[2];
        auto h=m[(i%16)/4];
        h[0]+=x; h[1]+=x*r; h[2]+=x*r*r;
        h[3]+=y; h[4]+=y*r; h[5]+=y*r*r;
#endif
#ifndef NATIVE_ONLY
        p+=x; q+=y;
#endif
    }
#ifndef NATIVE_ONLY
    if(pool>=0) {
        const float* info=pooled+(group*(width/16)+pool)*3;
        t.bin(p,q,info);
        double r=info[2];
        pm[0]+=p; pm[1]+=p*r; pm[2]+=p*r*r;
        pm[3]+=q; pm[4]+=q*r; pm[5]+=q*r*r;
    }
    t.profile(pm);
#endif
#ifndef POOLED_ONLY
    for(int i=0;i<4;++i) s.profile(m[i]);
#endif
    float z=axial[profile%planes];
    s.write(output+job,jobs,z);
    t.write(output+28*jobs+job,jobs,z);
}

extern "C" __global__ void diagnostic_plane(
 const double* cdf, int width, int planes, int plane, int plane_columns, double scale,
 unsigned long long pair_seed, int member, int* out
) {
    int group=blockDim.x*blockIdx.x+threadIdx.x;
    if (group>=plane_columns) return;
    int profile=group*planes+plane;
    auto seed=pair_seed+(unsigned long long)profile*0xd1342543de82ef95ULL;
    Draw draw={cdf+(long)group*width,nullptr,width,-1,scale,
               member ? seed^0xa0761d6478bd642fULL : seed};
    double count=draw.next();
    while (draw.bin<width) {
        out[group*width+draw.bin]=(int)count;
        count=draw.next();
    }
}
