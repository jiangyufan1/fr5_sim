// Coarse free-surface PBF in SI units. Densities and derivatives use particle spacing as length unit.
// Only the interior is pressure coupled. Free jets/drops are ballistic until entry or table impact.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr double dt=1./480., d=.006299605249474366, mass=.00025; // 0.25 mL
constexpr double mouth=-.060, radius=.032282, limit=radius-.49*d, floor_x=.058-.49*d;
constexpr double poly=315./(64.*3.141592653589793*8.); // poly6 kernel, support 2d
struct V {
    double x=0,y=0,z=0;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s)const{return {x*s,y*s,z*s};}
    void operator+=(V b){*this=*this+b;}
    void operator-=(V b){*this=*this-b;}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    double sq()const{return dot(*this);}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
static_assert(sizeof(V)==3*sizeof(double));
struct State {
    V pos, v;
    int flag; // 0 = fresh jet, 1 = inside, 2 = outside after exit, 3/4 = landed (never entered / escaped).
};
struct Work {
    V p, g, corr, dv;
    double rho=poly, sum=0, lambda=0;
};
struct Pair {int i,j; V grad, repel; double w;};
}

extern "C" int water_step(int count, double *data, const double *center, const double *rotation,
                           const double *prev, const double *prevRot, double *out) {
  try {
    auto vec=[](const double *v)->V{return {v[0],v[1],v[2]};};
    const V c=vec(center);
    const V axis={rotation[0],rotation[3],rotation[6]};
    const V oldAxis={prevRot[0],prevRot[3],prevRot[6]};
    V force,torque;
    std::vector<State> s(count);
    std::vector<Work> w(count);
    std::vector<int> active;
    std::vector<Pair> pairs;
    pairs.reserve(16*count);
    auto impulse=[&](V at,V dp) {
        V reaction=dp*(-mass/(dt*dt));
        force+=reaction;
        torque+=at.cross(reaction);
    };
    auto wall=[&](V& p) {
        V r=p-c;
        double x=r.dot(axis);
        V radial=r-axis*x, dp;
        if(x>floor_x)dp+=axis*(floor_x-x);
        if(radial.sq()>limit*limit)
            dp+=radial*(limit/std::sqrt(radial.sq())-1.);
        p+=dp;
        impulse(r,dp);
    };
    for(int i=0;i<count;++i) {
        auto a=data+7*i;
        s[i]={vec(a),vec(a+3),int(a[6])};
        auto& q=s[i];
        if(q.flag>=3)continue;
        q.v.z-=9.81*dt;
        V& p=w[i].p;
        p=q.pos+q.v*dt;
        V r=p-c;
        double x=r.dot(axis);
        V radial=r-axis*x;
        if(q.flag!=1 && x>=mouth) {
            V prior=q.pos-vec(prev);
            double x0=prior.dot(oldAxis);
            double u=x0<mouth ? (mouth-x0)/(x-x0):1.;
            V at=(prior-oldAxis*x0)*(1-u)+radial*u;
            if((x0<=mouth || (q.flag==0 && x<floor_x && (prior-oldAxis*x0).sq()<radius*radius))
                && at.sq()<=radius*radius) q.flag=1;
            else if(x<=.06 && radial.sq()<.032982*.032982) {
                // Exterior side or underside hit. Never enter through the wall.
                V dp;
                if(x0>=.06 || radial.sq()<1.e-16) dp=axis*(.06-x);
                else dp=radial*(.032982/std::sqrt(radial.sq())-1.);
                impulse(r,dp);
                p+=dp;
            }
        }
        if(q.flag==1 && x<mouth) q.flag=2;
        if(q.flag==1) {wall(p); active.push_back(i);}
        else if(p.z<=0.) {
            double u=q.pos.z>0 ? q.pos.z/(q.pos.z-p.z) : 0.;
            p=q.pos+(p-q.pos)*u;
            p.z=0.;
            q.flag=q.flag==2 ? 4:3;
        }
    }
    // Unilateral density constraints (no tensile pressure at the free surface).
    // Symmetric short-range separation prevents coincident particles near walls.
    for(int iter=0;iter<4 && !active.empty();++iter) {
        pairs.clear();
        for(int i:active) {
            auto& a=w[i]; a.g={}; a.corr={}; a.rho=poly; a.sum=0;
            for(int j:active) {
                if(j>=i)break;
                auto& b=w[j];
                V dr=(a.p-b.p)*(1./d);
                double rr=dr.sq();
                if(rr>=4.)continue;
                if(rr<1e-15){dr={1.e-6,0,0};rr=1.e-12;}
                double k=1.-.25*rr;
                double rho=poly*k*k*k;
                V g=dr*(-1.5*poly*k*k);
                a.g+=g; b.g-=g;
                a.rho+=rho; b.rho+=rho;
                a.sum+=g.sq(); b.sum+=g.sq();
                V sep;
                if(rr<.91*.91)sep=dr*(.22*(.91/std::sqrt(rr)-1.));
                pairs.push_back({i,j,g,sep,rho});
            }
        }
        for(int i:active) {
            auto& a=w[i];
            a.lambda=-std::min(.20,std::max(a.rho-1.,0.)/(a.g.sq()+a.sum+.08));
        }
        for(auto& pair:pairs) {
            Work& a=w[pair.i]; Work& b=w[pair.j];
            V delta=(pair.grad*(.42*(a.lambda+b.lambda))+pair.repel)*d;
            a.corr+=delta; b.corr-=delta;
        }
        for(int i:active){w[i].p+=w[i].corr; wall(w[i].p);}
    }
    for(int i:active) {
        s[i].v=(w[i].p-s[i].pos)*(1./dt);
        if((w[i].p-c).dot(axis)<mouth)s[i].flag=2;
    }
    // Pairwise XSPH viscosity conserves total linear momentum.
    for(auto& pair:pairs) {
        V dv=(s[pair.j].v-s[pair.i].v)*(.18*pair.w);
        w[pair.i].dv+=dv; w[pair.j].dv-=dv;
    }
    for(int i=0;i<count;++i) {
        auto a=data+7*i;
        if(a[6]>=3) continue;
        V p=w[i].p, v=(p-s[i].pos)*(1./dt)+w[i].dv;
        if(s[i].flag>=3)v={};
        if(!std::isfinite(v.sq()+p.sq()))return -1;
        a[0]=p.x;a[1]=p.y;a[2]=p.z;a[3]=v.x;a[4]=v.y;a[5]=v.z;a[6]=s[i].flag;
    }
    out[0]=force.x;out[1]=force.y;out[2]=force.z;
    out[3]=torque.x;out[4]=torque.y;out[5]=torque.z;
    return 0;
  } catch(...) {return -2;}
}
