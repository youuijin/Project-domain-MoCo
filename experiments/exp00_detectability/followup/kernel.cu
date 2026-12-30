// Appended to the pilot CUDA source to reuse its sparse Poisson sampler.
__device__ double overlap_loss(double a, double b) {
    if (!(a > 0 && b > 0)) return 0;
    return 2 * (a * log1p(b / a) + b * log1p(a / b));
}

struct Pair {
    Draw a, b;
    double x,y;
    int width;
    __device__ void start() { x=a.next(); y=b.next(); }
    __device__ int slot() { return min(a.slot(width),b.slot(width)); }
    __device__ void get(int i,double& u,double& v) {
        u=v=0;
        if (a.slot(width)==i) {u=x; x=a.next();}
        if (b.slot(width)==i) {v=y; y=b.next();}
    }
};

__device__ Pair make_pair(const double* a,const short* ai,const long* ao,
                          const double* b,const short* bi,const long* bo,int profile,
                          int width,double sa,double sb,unsigned long long seed) {
    const long ap=ao[profile], bp=bo[profile];
    seed += (unsigned long long)profile*0xd1342543de82ef95ULL;
    Pair pair={{a+ap,ai+ap,(int)(ao[profile+1]-ap),-1,sa,seed},
               {b+bp,bi+bp,(int)(bo[profile+1]-bp),-1,sb,seed^0xa0761d6478bd642fULL},0,0,width};
    pair.start();
    return pair;
}

struct Spatial {
    double a[6]={}, b[6]={}, overlap=0;
    int occ_a=0,occ_b=0,joint=0;
    __device__ void bin(double u,double v,const float* xy) {
        const double x=xy[0], y=xy[1], xx=x*x, xy2=x*y, yy=y*y;
        a[0]+=u; a[1]+=u*x; a[2]+=u*y; a[3]+=u*xx; a[4]+=u*xy2; a[5]+=u*yy;
        b[0]+=v; b[1]+=v*x; b[2]+=v*y; b[3]+=v*xx; b[4]+=v*xy2; b[5]+=v*yy;
        occ_a+=u>0; occ_b+=v>0; joint+=(u>0 && v>0);
        overlap+=overlap_loss(u,v);
    }
    __device__ void moments(double* out,long stride,const double* t,double z) {
        out[0]=t[0]; out[stride]=t[1]; out[2*stride]=t[2]; out[3*stride]=t[0]*z;
        out[4*stride]=t[3]; out[5*stride]=t[4]; out[6*stride]=t[1]*z;
        out[7*stride]=t[5]; out[8*stride]=t[2]*z; out[9*stride]=t[0]*z*z;
    }
    __device__ void write(double* out,long stride,double z) {
        moments(out,stride,a,z); moments(out+10*stride,stride,b,z);
        out[20*stride]=occ_a; out[21*stride]=occ_b; out[22*stride]=joint; out[23*stride]=overlap;
    }
};

extern "C" __global__ void follow_ab(
 const double* a,const short* ai,const long* ao,const double* b,const short* bi,const long* bo,
 const int* profiles,int active,int planes,int width,const float* native,const float* pooled,const float* axial,
 double scale,const unsigned long long* seeds,int repeats,double* out,unsigned long long* cells
) {
    const long job=(long)blockIdx.x*blockDim.x+threadIdx.x, jobs=(long)active*repeats;
    if(job>=jobs) return;
    const int profile=profiles[job%active], trial=job/active, group=profile/planes;
    auto pair=make_pair(a,ai,ao,b,bi,bo,profile,width,scale,scale,seeds[trial]);
    Spatial original,pooling;
    int last=-1;
    double ca[3]={},cb[3]={},u=0,v=0;
    while (pair.slot()<width) {
        const int slot=pair.slot(), radial=slot/16;
        if (radial!=last && last>=0) {
            pooling.bin(u,v,pooled+((long)group*(width/16)+last)*3);
            u=v=0;
        }
        last=radial;
        double x,y;
        pair.get(slot,x,y);
        original.bin(x,y,native+((long)group*width+slot)*3);
        const int region=(radial>=width/32-16)+(radial>=width/32+16);
        ca[region]+=x; cb[region]+=y;
        u+=x; v+=y;
    }
    if(last>=0) pooling.bin(u,v,pooled+((long)group*(width/16)+last)*3);
    const double z=axial[profile%planes];
    original.write(out+job,jobs,z);
    pooling.write(out+24*jobs+job,jobs,z);
    if(scale>0) {
        const int region=9*(group>=33)+9*(group>=67)+3*(z>=-20)+3*(z>=20);
        for(int i=0;i<3;++i) {
            if(ca[i]) atomicAdd(cells+trial*54+region+i,(unsigned long long)ca[i]);
            if(cb[i]) atomicAdd(cells+trial*54+27+region+i,(unsigned long long)cb[i]);
        }
    }
}

extern "C" __global__ void follow_exposure(
 const double* a,const short* ai,const long* ao,const double* b,const short* bi,const long* bo,
 const int* profiles,int active,int planes,int width,double sa,double sb,
 const unsigned long long* seeds,int repeats,double* out
) {
    const long job=(long)blockIdx.x*blockDim.x+threadIdx.x, jobs=(long)active*repeats;
    if(job>=jobs) return;
    const int profile=profiles[job%active], trial=job/active;
    auto pair=make_pair(a,ai,ao,b,bi,bo,profile,width,sa,sb,seeds[trial]);
    int last=-1;
    double na=0,nb=0,original=0,pooled=0,u=0,v=0;
    while(pair.slot()<width) {
        const int slot=pair.slot(), rad=slot/16;
        if(rad!=last) { pooled+=overlap_loss(u,v); u=v=0; last=rad; }
        double x,y;
        pair.get(slot,x,y);
        na+=x; nb+=y; u+=x; v+=y;
        original+=overlap_loss(x,y);
    }
    out[job]=na;
    out[job+jobs]=nb;
    out[job+2*jobs]=original;
    out[job+3*jobs]=pooled+overlap_loss(u,v);
}

__device__ int lower_slot(const short* slots,int lo,int hi,int wanted) {
    while(lo<hi) {
        int mid=(lo+hi)/2;
        if(slots[mid]<wanted) lo=mid+1; else hi=mid;
    }
    return lo;
}
__device__ double mass(const double* cdf,int from,int to) {
    if(from==to) return 0;
    return cdf[to-1]-(from ? cdf[from-1] : 0);
}

extern "C" __global__ void follow_known(
 const double* a,const short* ai,const long* ao,const double* b,const short* bi,const long* bo,
 const int* profiles,int active,int planes,int width,double scale,
 const unsigned long long* seeds,int repeats,double* out
) {
    const long job=(long)blockIdx.x*blockDim.x+threadIdx.x, jobs=(long)active*repeats;
    if(job>=jobs) return;
    const int profile=profiles[job%active], trial=job/active;
    auto seed=(seeds[trial]+(unsigned long long)profile*0xd1342543de82ef95ULL)^0xa0761d6478bd642fULL;
    const long ap=ao[profile], bp=bo[profile];
    const int n=(int)(ao[profile+1]-ap);
    const double* cdf=a+ap;
    const short* slots=ai+ap;
    Draw draw={b+bp,bi+bp,(int)(bo[profile+1]-bp),-1,scale,seed};
    int last=-1,start=0,lo=0;
    double count=0,pool_count=0,original=0,pooled=0,zeros=0,pool_zeros=0;
    for(double y=draw.next();draw.bin<draw.n;y=draw.next()) {
        const int slot=draw.slot(width), rad=slot/16;
        if(rad!=last) {
            if(last>=0) {
                const double mu=scale*mass(cdf,start,lower_slot(slots,lo,n,(last+1)*16));
                if(mu>0) pooled+=pool_count*log(pool_count/mu); else pool_zeros+=pool_count;
            }
            last=rad;
            start=lower_slot(slots,lo,n,rad*16);
            lo=start;
            pool_count=0;
        }
        lo=lower_slot(slots,lo,n,slot);
        const double mu=lo<n && slots[lo]==slot ? scale*mass(cdf,lo,lo+1) : 0;
        if(mu>0) original+=y*log(y/mu); else zeros+=y;
        pool_count+=y;
        count+=y;
    }
    if(last>=0) {
        const double mu=scale*mass(cdf,start,lower_slot(slots,lo,n,(last+1)*16));
        if(mu>0) pooled+=pool_count*log(pool_count/mu); else pool_zeros+=pool_count;
    }
    out[job]=count;
    out[job+jobs]=original;
    out[job+2*jobs]=pooled;
    out[job+3*jobs]=zeros;
    out[job+4*jobs]=pool_zeros;
}
