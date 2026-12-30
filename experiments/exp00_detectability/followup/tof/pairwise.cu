struct Overlap {
    double loss=0, joint=0, occupied_a=0, occupied_b=0;
    __device__ void add(double a,double b) {
        loss+=overlap_loss(a,b);
        occupied_a+=a>0;
        occupied_b+=b>0;
        joint+=(a>0 && b>0);
    }
    __device__ void write(double* out,long stride) {
        out[0]=loss; out[stride]=joint; out[2*stride]=occupied_a; out[3*stride]=occupied_b;
    }
};

struct Moments {
    double v[10]={};
    __device__ void add(double n,double x,double y,double z) {
        v[0]+=n; v[1]+=n*x; v[2]+=n*y; v[3]+=n*z;
        v[4]+=n*x*x; v[5]+=n*x*y; v[6]+=n*x*z;
        v[7]+=n*y*y; v[8]+=n*y*z; v[9]+=n*z*z;
    }
    __device__ void write(double* out,long stride) {
        for(int i=0;i<10;i++) out[i*stride]=v[i];
    }
};

extern "C" __global__ void follow_tof(
 const double* a,const short* ai,const long* ao,const double* b,const short* bi,const long* bo,
 const int* profiles,int active,int planes,int width,const float* xy,const float* delta,
 const float* axial,const float* axial_delta,double spacing,double scale,
 const unsigned long long* seeds,int trials,double* out
) {
    const long job=(long)blockIdx.x*blockDim.x+threadIdx.x, jobs=(long)active*trials;
    if(job>=jobs) return;
    const int profile=profiles[job%active], trial=job/active, group=profile/planes, plane=profile%planes;
    auto pair=make_pair(a,ai,ao,b,bi,bo,profile,width,scale,scale,seeds[trial]);
    Overlap non_tof,tof,pooled_non_tof,pooled_tof;
    Moments ma,mb,ta,tb;
    int previous_lor=-1, previous_radial=-1;
    double sum_a=0,sum_b=0,bucket_a[5]={},bucket_b[5]={};
    const double z=axial[plane], dz=axial_delta[plane];
    while(pair.slot()<width) {
        const int slot=pair.slot(), lor=slot/5, radial=lor/16,t=slot%5;
        if(lor!=previous_lor) {
            non_tof.add(sum_a,sum_b);
            sum_a=sum_b=0;
            previous_lor=lor;
        }
        if(radial!=previous_radial) {
            double x=0,y=0;
            for(int k=0;k<5;k++) {
                pooled_tof.add(bucket_a[k],bucket_b[k]);
                x+=bucket_a[k]; y+=bucket_b[k];
                bucket_a[k]=bucket_b[k]=0;
            }
            pooled_non_tof.add(x,y);
            previous_radial=radial;
        }
        double x,y;
        pair.get(slot,x,y);
        tof.add(x,y);
        sum_a+=x; sum_b+=y;
        bucket_a[t]+=x; bucket_b[t]+=y;
        const long line=(long)group*(width/5)+lor;
        const double mx=xy[3*line],my=xy[3*line+1];
        const double dx=delta[2*line],dy=delta[2*line+1];
        const double step=spacing*(t-2)/sqrt(dx*dx+dy*dy+dz*dz);
        ma.add(x,mx,my,z); mb.add(y,mx,my,z);
        ta.add(x,mx+step*dx,my+step*dy,z+step*dz);
        tb.add(y,mx+step*dx,my+step*dy,z+step*dz);
    }
    non_tof.add(sum_a,sum_b);
    double x=0,y=0;
    for(int k=0;k<5;k++) {
        pooled_tof.add(bucket_a[k],bucket_b[k]);
        x+=bucket_a[k]; y+=bucket_b[k];
    }
    pooled_non_tof.add(x,y);
    non_tof.write(out+job,jobs); tof.write(out+4*jobs+job,jobs);
    pooled_non_tof.write(out+8*jobs+job,jobs); pooled_tof.write(out+12*jobs+job,jobs);
    ma.write(out+16*jobs+job,jobs); mb.write(out+26*jobs+job,jobs);
    ta.write(out+36*jobs+job,jobs); tb.write(out+46*jobs+job,jobs);
}
