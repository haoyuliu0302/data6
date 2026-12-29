// Independent CPU implementation of the no-source variant in Pazdera & Kahana,
// Modality effects in free recall, DOI 10.1037/xlm0001140. Equations checked
// against jpazdera/PazdKaha22 at 9e394a7655bd97f966e3d15e694cae9745bd5eb1.
// Original implementation: CC BY 4.0. No fitted extensions to the model.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <cstdint>
#include <cstdlib>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace {
using fl=std::vector<float>;
struct RandomDraw {
 std::mt19937_64 src;
 bool ref,normal;
 RandomDraw(uint64_t s,int mode):src(s),ref(mode==2),normal(mode==1) {if(ref)std::srand((unsigned)s);}
 double uniform(){return ref ? ((double)std::rand())/RAND_MAX : (src()>>11)*0x1.0p-53;}
 int choose(int n){return ref?std::rand()%n:int(src()%n);}
 void pair(double& x,double& y){
    double r=0;
    do{x=uniform()*2-1;y=uniform()*2-1;r=x*x+y*y;}while(r>=1. || r<=0.);
    const double s=std::sqrt(-2.*std::log(r)/r);
    x*=s;
    // Preserve the second component transformation in the archived file.
    // Mode 1 is a transparent calculation with two Gaussian components.
    y*=normal?s:2.;
 }
};
float dot(const float* x,const float* y,int n){
    float v0=0,v1=0,v2=0,v3=0;
    for(int i=0;i<n;i+=4){v0+=x[i]*y[i];v1+=x[i+1]*y[i+1];v2+=x[i+2]*y[i+2];v3+=x[i+3]*y[i+3];}
    return (v0+v1)+(v2+v3);
}
// Each identifier is a positive pool code, zero indicates padding.
int session(const int16_t* X,int trials,int L,int pool,const float* S,const double* P,RandomDraw& draw,int16_t* outputs,int16_t* probe=nullptr) {
    std::vector<int> ids;int n=0;
    for(int j=0;j<trials*L;j++){if(X[j]<0||X[j]>pool)return 1;if(X[j])ids.push_back(X[j]-1);}
    std::sort(ids.begin(),ids.end());
    if(std::adjacent_find(ids.begin(),ids.end())!=ids.end() || ids.size()<48)return 2;
    n=(int)ids.size();const int dim=((n+trials+3)/4)*4;
    const double beta=P[0],retrieve=P[1],gfc=P[2],gcf=P[3];
    const float leak=P[6]*.25f,cross=P[13]*.25f,sd=std::sqrt(P[7])*.5;
    std::vector<int> key(pool+1,-1),leaders(n);
    fl F(dim*dim,0.f),G(n*dim,0.f),c(dim,0),cue(dim,0),threshold(n,1.f),act(n);
    for(int i=0;i<n;i++){
        key[ids[i]+1]=i;
        for(int j=0;j<n;j++){
            float prior=i==j?1.f:float(P[8]*S[ids[i]*pool+ids[j]]);
            G[i*dim+j]=prior*float(1.f-(float)gcf);
        }
    }
    for(int i=0;i<n+trials;i++)F[i*dim+i]=1.f-(float)gfc;
    auto update=[&](int word,double b,int sp){
        float* column=&F[word*dim];
        float scale=std::sqrt(dot(column,column,dim));
        for(int j=0;j<dim;j++)cue[j]=column[j]/scale;
        const float cos=dot(c.data(),cue.data(),dim);
        const float rho=float(std::sqrt(std::max(0.,1.+b*b*(cos*cos-1.)))-b*cos);
        if(sp>=0){
            double prim=1.+P[4]*std::exp(-P[5]*sp);
            for(int j=0;j<dim;j++){
                column[j]+=float(gfc)*c[j];
                G[word*dim+j]=float(G[word*dim+j]+float(gcf)*prim*c[j]);
            }
        }
        for(int j=0;j<dim;j++)c[j]=rho*c[j]+float(b)*cue[j];
        return cos;
    };
    for(int t=0;t<trials;t++){
        update(n+t,t==0?1.:P[9],-1);
        for(int j=0;j<L;j++){int word=X[t*L+j];if(word)update(key[word],beta,j);}
        int cycles=240,words_reported=0;
        // An optional diagnostic shadow race never changes the actual simulation.
        const auto saved=draw;
        for(int tries=probe?-2:0;tries<30 && cycles>0;tries++){
            if(tries<0){cycles=240;draw=saved;}
            for(int j=0;j<n;j++) act[j]=dot(&G[j*dim],c.data(),dim);
            if(tries==-2){
                // All pre-experimental semantic contributions to first-race inputs.
                for(int j=0;j<n;j++){
                    float total=0.f;
                    for(int k=0;k<n;k++)if(k!=j)
                        total+=float(P[8]*S[ids[j]*pool+ids[k]])*float(1.f-(float)gcf)*c[k];
                    act[j]-=total;
                }
            }
            std::iota(leaders.begin(),leaders.end(),0);
            auto cmp=[&](int a,int b){return act[a]<act[b] || (act[a]==act[b]&&a<b);};
            if(n>48)std::nth_element(leaders.begin(),leaders.end()-48,leaders.end(),cmp);
            std::sort(leaders.end()-48,leaders.end(),cmp);
            int* id=leaders.data()+n-48;
            float a[48],x[48]={};int winners[48],nw=0;
            for(int i=0;i<48;i++)a[i]=.25f*std::max(0.f,act[id[i]]);
            while(cycles>0 && !nw){
                cycles--;float total=0.f;
                for(float v:x) total+=v;
                for(int i=0;i<48;i+=2){
                    double noise[2];draw.pair(noise[0],noise[1]);
                    for(int k=0;k<2;k++){
                        int j=i+k;
                        x[j]=std::max(0.f,float(x[j]+(a[j]+sd*noise[k]-leak*x[j]-cross*(total-x[j]))));
                        if(x[j]>=threshold[id[j]])winners[nw++]=id[j];
                    }
                }
            }
            if(tries<0){
                int result=0;
                if(nw){
                    const int item=winners[nw==1?0:draw.choose(nw)];
                    const float* col=&F[item*dim];
                    float norm=std::sqrt(dot(col,col,dim));
                    for(int k=0;k<dim;k++)cue[k]=col[k]/norm;
                    const float similarity=dot(c.data(),cue.data(),dim);
                    if(similarity>=P[12])result=ids[item]+1;
                }
                probe[2*t+tries+2]=int16_t(result);
                cycles=240;draw=saved;
                continue;
            }
            if(!nw)break;
            const int win=winners[nw==1?0:draw.choose(nw)];
            for(float& v:threshold)v=1.f+float(P[11])*(v-1.f);
            threshold[win]=float(1.+P[10]);
            const float match=update(win,retrieve,-1);
            if(match>=P[12])outputs[t*30+words_reported++]=int16_t(ids[win]+1);
        }
    }
    return 0;
}
}
API int group_run(int n,int trials,int width,int vocabulary,const int16_t* lists,const float* semantics,
  const double* params,const uint64_t* seeds,int mode,int16_t* output) {
  for(int i=0;i<n;i++){
    RandomDraw rng(seeds[i],mode);
    int ok=session(lists+i*trials*width,trials,width,vocabulary,semantics,params+14*i,rng,output+i*trials*30);
    if(ok)return ok;
  }
  return 0;
}

API int first_races(int n,int trials,int width,int vocabulary,const int16_t* lists,const float* semantics,
  const double* params,const uint64_t* seeds,int16_t* output,int16_t* probe) {
  for(int k=0;k<n;k++){
    RandomDraw rng(seeds[k],0);
    int rc=session(lists+k*trials*width,trials,width,vocabulary,semantics,params+14*k,rng,
                   output+k*trials*30,probe+k*trials*2);
    if(rc)return rc;
  }
  return 0;
}
