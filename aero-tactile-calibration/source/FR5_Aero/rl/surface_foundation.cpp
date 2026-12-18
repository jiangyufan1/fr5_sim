// 16 x 16 composite midpoint integration for the five pads. SI units.
// Advance the same tangential spring only at live nodes on successive calls.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int D=16, H=10*D, W=6*D;
constexpr double eps=1.e-12;
struct V {
    double x,y,z;
    V operator+(V b)const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(double a)const {return {x*a,y*a,z*a};}
    double dot(V b)const {return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    void store(double *p)const {p[0]=x; p[1]=y; p[2]=z;}
};
inline V vec(const double *p){return {p[0],p[1],p[2]};}
struct Plane {double a,b,c,s; int id=-1;};

// Exact directed crop for one axis. Centroids remain in increasing/decreasing
// grid order on the subset with nonzero quadrature weight.
template<int N> void grid_axis(const double *base,double pitch,const double *bounds,
                              int axis,double (&xy)[N],double (&fraction)[N]){
    for(int i=0;i<N;++i){
        xy[i]=base[i];
        fraction[i]=1.;
        if(bounds){
            double lo=std::max(base[i]-.5*pitch,bounds[axis]);
            double hi=std::min(base[i]+.5*pitch,bounds[axis+2]);
            fraction[i]=std::clamp((hi-lo)/pitch,0.,1.);
            if(fraction[i]>0.) xy[i]=.5*(hi+lo);
        }
    }
}

// Intersect each pad row with all halfspaces. A*x+B*y+s is monotone on
// the row: binary search uses exactly the same inequality as the scalar test.
inline void restrict_row(const double* x,double y,const Plane& p,int &lo,int &hi){
    const double by=p.b*y;
    auto inside=[&](int j){return p.a*x[j]+by+p.s<=eps;};
    if(p.a>=0.){
        if(inside(hi-1))return;
        if(!inside(lo)){hi=lo;return;}
        int l=lo,r=hi-1;
        while(r-l>1){int q=(l+r)/2; if(inside(q))l=q;else r=q;}
        hi=r;
    }else{
        if(inside(lo))return;
        if(!inside(hi-1)){lo=hi;return;}
        int l=lo,r=hi-1;
        while(r-l>1){int q=(l+r)/2;if(inside(q))r=q;else l=q;}
        lo=r;
    }
}
}

extern "C" double integrate_surface(
    int pieces, const int *cuts, const double *abc, const double *s0,
    const double *bounds, const double *grid, const double *origins, const double *bases,
    const double *tip, const double *obj, const double *com, const double *obj_com,
    const double *material, double dt, double tick, double *history, double *out){
    const int count=cuts[pieces];
    const double kn=material[0],kt=material[1],cn=material[2],ct=material[3],
                 mu_s=material[4],mu_d=material[5];
    double deepest=0.;
    std::fill(out,out+952,0.);
    V object_f{},object_m{};
    std::vector<Plane> clip,exits;
    double depths[H][W];
    int faces[H][W];
    std::vector<int> near;
    // For hollow bodies, merge touching/overlapping ray intervals. A sector
    // cut inside the cup is not an exterior contact face. The search covers
    // every crossing within the original 3 mm pad compression envelope.
    constexpr double envelope=.003;
    for(int k=0;k<5;++k){
        const double *t=tip+13*k,*q=grid+k*(W+H+2),*b=bounds+5*k;
        if(b[4]<0.) continue;
        double x[W],y[H],wx[W],wy[H];
        grid_axis(q+2,q[0],b[4]?b:nullptr,0,x,wx);
        grid_axis(q+2+W,q[1],b[4]?b:nullptr,1,y,wy);
        int first=0,last=W;
        while(first<last && wx[first]==0.)++first;
        while(first<last && wx[last-1]==0.)--last;
        if(first>=last)continue;
        double ex=std::max(std::abs(x[0]),std::abs(x[W-1]));
        double ey=std::max(std::abs(y[0]),std::abs(y[H-1]));
        int row_lo[H],row_hi[H];
        std::fill(row_lo,row_lo+H,W); std::fill(row_hi,row_hi+H,0);
        const double *A=abc+(k*3)*count,*B=A+count,*C=B+count,*S=s0+k*count;
        near.clear();
        if(pieces>1)for(int piece=0;piece<pieces;++piece){
            bool reaches=true;
            for(int n=cuts[piece];n<cuts[piece+1];++n){
                double low=S[n]-ex*std::abs(A[n])-ey*std::abs(B[n]);
                if(low+envelope*std::min(0.,C[n])>eps){reaches=false;break;}
            }
            if(reaches)near.push_back(piece);
        }
        bool any=false;
        for(int p=0;p<pieces;++p){
            double upper=std::numeric_limits<double>::infinity();
            bool reject=false;
            clip.clear(); exits.clear();
            for(int n=cuts[p];n<cuts[p+1];++n){
                const double radius=ex*std::abs(A[n])+ey*std::abs(B[n]);
                double low=S[n]-radius, high=S[n]+radius;
                if(low>eps){reject=true;break;}
                if(high>eps)clip.push_back({A[n],B[n],C[n],S[n]});
                if(C[n]>eps)upper=std::min(upper,-low/C[n]);
            }
            if(reject)continue;
            for(int n=cuts[p];n<cuts[p+1];++n){
                if(C[n]<=eps)continue;
                double high=S[n]+(ex*std::abs(A[n])+ey*std::abs(B[n]));
                if(-high<=C[n]*upper+eps)exits.push_back({A[n],B[n],C[n],S[n],n});
            }
            if(exits.empty()) continue;
            for(int i=0;i<H;++i){
                if(wy[i]==0.)continue;
                int lo=first,hi=last;
                for(const auto &u:clip){
                    restrict_row(x,y[i],u,lo,hi);
                    if(lo>=hi)break;
                }
                if(lo>=hi)continue;
                double *z=depths[i];
                // Clear only newly visited parts of a row, including gaps.
                if(row_lo[i]>=row_hi[i])std::fill(z+lo,z+hi,0.);
                else {
                    if(lo<row_lo[i])std::fill(z+lo,z+row_lo[i],0.);
                    if(hi>row_hi[i])std::fill(z+row_hi[i],z+hi,0.);
                }
                row_lo[i]=std::min(row_lo[i],lo);row_hi[i]=std::max(row_hi[i],hi);
                for(int j=lo;j<hi;++j){
                    double val=std::numeric_limits<double>::infinity();
                    int face=-1;
                    for(const auto &u:exits){
                        double t=-(u.a*x[j]+u.b*y[i]+u.s)/u.c;
                        if(t<val){val=t;face=u.id;}
                    }
                    if(val>z[j]){z[j]=val;faces[i][j]=face;}
                }
                any=true;
            }
        }
        if(!any)continue;
        const V origin=vec(origins+3*k),cx=vec(com+3*k);
        const V X=vec(bases+9*k),Y=vec(bases+9*k+3),Z=vec(bases+9*k+6);
        const V dw=vec(obj+10)-vec(t+10);
        const V v0=vec(obj+7)-vec(t+7)+vec(obj+10).cross(origin-vec(obj))
                   -vec(t+10).cross(origin-vec(t));
        V F{},M{};
        for(int i=0;i<H;++i)for(int j=row_lo[i];j<row_hi[i];++j){
            double d=depths[i][j],frac=wx[j]*wy[i];
            if(!(d>0.)||frac<1.e-12)continue;
            int face=faces[i][j];
            // Include any adjacent piece covering the current exit and
            // extending it forward. The selected face is on the outside of
            // the connected component of the union that covers this node.
            bool extended=false;
            for(size_t kpass=0;kpass<near.size() && d<=envelope;++kpass){
                double next=d;
                int next_face=face;
                for(int piece:near){
                    double upper=std::numeric_limits<double>::infinity();
                    int winner=-1;
                    for(int n=cuts[piece];n<cuts[piece+1];++n){
                        const double val=A[n]*x[j]+B[n]*y[i]+S[n];
                        if(val+C[n]*d>eps){winner=-1;break;}
                        if(C[n]>eps && -val/C[n]<upper){
                            upper=-val/C[n];
                            winner=n;
                        }
                    }
                    if(winner>=0 && upper>next+eps){next=upper;next_face=winner;}
                }
                if(next==d)break;
                d=next; face=next_face;
                extended=true;
            }
            if(extended)out[948]+=1.;
            deepest=std::max(deepest,d);  // keep original pad safety envelope
            // N is the object's outward normal expressed in the pad frame.
            V N{A[face],B[face],C[face]};
            double dn=d*N.z;  // orthogonal distance to the supporting plane
            out[941]=std::max(out[941],dn);
            V offset=X*x[j]+Y*y[i],v=v0+dw.cross(offset);
            V rel{v.dot(X),v.dot(Y),v.dot(Z)};
            double vn=rel.dot(N);
            double p=kn*dn+cn*vn;
            if(p<=0.)continue;
            V vt=rel-N*vn;
            double *h=history+7*((k*H+i)*W+j);
            bool live=tick>1. && std::abs(h[6])==tick-1.;
            V xi{};
            if(live){
                V old=vec(h);
                double cosine=vec(h+3).dot(N);
                if(cosine<1.-1.e-10)out[949]+=1.;
                // Do not carry a spring through a reversal of the contact
                // normal. Project across adjacent facets without adding energy.
                if(cosine<=0.)live=false;
                else xi=old-N*old.dot(N);
            }
            xi=xi+vt*dt;
            V traction=xi*kt+vt*ct;
            double norm=std::sqrt(traction.dot(traction));
            bool running=live && h[6]<0. && traction.dot(vt)>0. && norm>=mu_d*p;
            bool slip=norm>mu_s*p || running;
            if(slip){
                double speed=std::sqrt(vt.dot(vt));
                V direction=speed>1.e-12?vt*(1./speed):traction*(1./std::max(norm,1.e-30));
                double cap=mu_d*p;
                traction=direction*cap;
                xi=direction*(std::max(0.,cap-ct*speed)/kt);
                out[947]+=1.;
            }
            xi.store(h); N.store(h+3); h[6]=slip?-tick:tick;
            double area=(q[0]*q[1])*frac;
            V local=(N*p+traction)*area;  // signed pad readings, no clamping
            out[936+k]+=p*area;
            out[942+k]+=std::min(local.z,0.);
            out[950]+=1.;
            out[951]+=N.z*p*area;
            double *cell=out+3*((k*10+i/D)*6+j/D);
            (vec(cell)+local).store(cell);
            V world=X*local.x+Y*local.y+Z*local.z;
            F=F+world; M=M+(origin+offset-cx).cross(world);
        }
        F.store(out+900+k*3); M.store(out+915+k*3);
        object_f=object_f-F;
        object_m=object_m-(M+(cx-vec(obj_com)).cross(F));
    }
    object_f.store(out+930);object_m.store(out+933);
    return deepest;
}
