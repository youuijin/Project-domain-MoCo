__device__ void add_point(unsigned int* map,int bins,double origin,double step,
                          double x,double y,double z,unsigned int count) {
    if (!count) return;
    int ix=(int)floor((x-origin)/step), iy=(int)floor((y-origin)/step), iz=(int)floor((z-origin)/step);
    if (ix<0 || iy<0 || iz<0 || ix>=bins || iy>=bins || iz>=bins) return;
    long area=(long)bins*bins;
    atomicAdd(map+ix*bins+iy,count);
    atomicAdd(map+area+ix*bins+iz,count);
    atomicAdd(map+2*area+iy*bins+iz,count);
}

extern "C" __global__ void tof_position_histogram(
 const double* a,const short* ai,const long* ao,const double* b,const short* bi,const long* bo,
 const int* profiles,int active,int planes,int width,const float* mid,const float* delta,
 const float* axial,const float* axial_delta,double tof_spacing,double scale,
 unsigned long long seed,int bins,double origin,double step,unsigned int* maps
) {
    const int job=blockIdx.x*blockDim.x+threadIdx.x;
    if(job>=active) return;
    const int profile=profiles[job], group=profile/planes, plane=profile%planes;
    auto pair=make_pair(a,ai,ao,b,bi,bo,profile,width,scale,scale,seed);
    const double z=axial[plane],dz=axial_delta[plane];
    const long stride=3*(long)bins*bins;
    while(pair.slot()<width) {
        const int slot=pair.slot(), lor=slot/5, t=slot%5;
        const long line=(long)group*(width/5)+lor;
        double u,v;
        pair.get(slot,u,v);
        const double x=mid[3*line],y=mid[3*line+1],dx=delta[2*line],dy=delta[2*line+1];
        const double s=tof_spacing*(t-2)/sqrt(dx*dx+dy*dy+dz*dz);
        add_point(maps,bins,origin,step,x,y,z,(unsigned int)u);
        add_point(maps+stride,bins,origin,step,x+s*dx,y+s*dy,z+s*dz,(unsigned int)u);
        add_point(maps+2*stride,bins,origin,step,x,y,z,(unsigned int)v);
        add_point(maps+3*stride,bins,origin,step,x+s*dx,y+s*dy,z+s*dz,(unsigned int)v);
    }
}
