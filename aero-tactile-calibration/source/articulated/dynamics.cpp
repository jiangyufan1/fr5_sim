#include <mujoco/mujoco.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <string>
struct Stage{
 mjModel* m;
 mjData* d;
 int tip[5],payload,table;
};
extern "C" Stage* openstage(const char* file,double dt,double mass,double mu){
 char error[2048]={0};
 mjModel* m=mj_loadXML(file,nullptr,error,sizeof(error));
 if(!m){std::fprintf(stderr,"%s\n",error);return nullptr;}
 if(m->nq!=23 || m->nv!=22 || m->nu!=0 || m->nmocap!=1){mj_deleteModel(m);return nullptr;}
 int obj=mj_name2id(m,mjOBJ_BODY,"workpiece");
 m->opt.timestep=dt;
 m->body_mass[obj]=mass;
 for(int i=0;i<3;i++)m->body_inertia[obj*3+i]*=mass;
 for(int i=0;i<m->ngeom;i++)m->geom_friction[3*i]=mu;
 auto d=mj_makeData(m);
 mj_setConst(m,d);mj_resetData(m,d);
 auto w=new Stage{m,d,{},obj,mj_name2id(m,mjOBJ_GEOM,"table")};
 int i=0;
 for(const char* digit : {"index","middle","ring","pinky","thumb"}){
     w->tip[i++]=mj_name2id(m,mjOBJ_BODY,("right_"+std::string(digit)+"_distal_link").c_str());
 }
 return w;
}
extern "C" void closestage(Stage*w){mj_deleteData(w->d);mj_deleteModel(w->m);delete w;}
extern "C" void initial(Stage*w,double* q,double* v,double*x){
 auto d=w->d;
 mju_copy(d->qpos,q,16);mju_copy(d->qvel,v,16);
 mju_copy(d->qpos+16,x,7);mju_zero(d->qvel+16,6);
}
extern "C" void position(Stage*w,double* pose,double* state,double* pad,double* centers){
 auto d=w->d;
 mju_copy(d->mocap_pos,pose,3);mju_copy(d->mocap_quat,pose+3,4);
 mj_step1(w->m,d);
 mju_copy(state,d->qpos,23);mju_copy(state+23,d->qvel,22);
 for(int i=0;i<5;i++){
    int b=w->tip[i];
    mju_copy(pad+7*i,d->xpos+3*b,3);mju_copy(pad+7*i+3,d->xquat+4*b,4);
    mju_copy(centers+3*i,d->xipos+3*b,3);
 }
}
extern "C" int advance(Stage*w,double* tau,double* loads,double* result){
 auto d=w->d;
 mju_copy(d->qfrc_applied,tau,16);
 for(int i=0;i<6;i++)mju_copy(d->xfrc_applied+6*(i==5?w->payload:w->tip[i]),loads+6*i,6);
 mj_step2(w->m,d);
 mju_copy(result,d->qpos+16,7);
 mju_copy(result+7,d->qvel+16,6);
 result[13]=result[14]=result[15]=0.;
 for(int i=0;i<d->ncon;i++){
   auto c=d->contact+i;
   int a=c->geom[0],b=c->geom[1];
   if(a<0||b<0)continue;
   auto m=w->m;
   bool payload=m->geom_bodyid[a]==w->payload||m->geom_bodyid[b]==w->payload;
   bool table=a==w->table||b==w->table;
   double v[6]={0};mj_contactForce(m,d,i,v);
   if(payload&&table)result[13]+=std::abs(v[0]);
   else if (c->dist<=0. || v[0]!=0.)result[table?15:14]=1.;
 }
 for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)return i+1;
 return 0;
}
