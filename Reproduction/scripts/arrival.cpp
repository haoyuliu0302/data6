// For each true arrival at a strong pair, replay only the unobserved tail from this exact prefix.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <random>
#ifdef _WIN32
#define DLL extern "C" __declspec(dllexport)
#else
#define DLL extern "C"
#endif
DLL void tails(int n,int L,int draws,uint64_t seed,const double* w,const double* back,double eps,
  const int32_t* keys,const int32_t* ranks,double* y) {
  std::mt19937_64 rng(seed);
  for(int u=0;u<n;u++){
    const int* v=keys+u*6;
    int r=v[0],first=v[1],target=v[2],step=v[3],K=v[4],two=v[5];
    if(step>=K)continue;
    const int B=r*L*L;
    int pool[32],size=0;
    for(int j=0;j<L;j++)if(ranks[r*L+j]==0||ranks[r*L+j]>step)pool[size++]=j;
    if(size!=L-step){y[2*u]=-1.;continue;}
    // exact immediate probability, estimate the chance of a later success by simulation
    double sum=0.,chosen=0.;
    for(int j=0;j<size;j++){
       int b=pool[j];double f=w[B+first*L+b]*(two<0?1.:back[B+two*L+b]);
       sum+=f;if(b==target)chosen=f;
    }
    y[2*u]=(1.-eps)*chosen/sum+eps/size;
    if(K-step==1 || size==1)continue;
    int success=0;
    // Draw first conditional on *not* choosing the partner, then continue with the ordinary model.
    for(int rep=0;rep<draws;rep++){
        int a=first,a2=two,m=size,free[32];std::copy(pool,pool+size,free);
        for(int z=step;z<K;z++){
           double total=0.,scores[32];
           for(int j=0;j<m;j++){
               int b=free[j];
               scores[j]=w[B+a*L+b]*(a2<0?1.:back[B+a2*L+b]);total+=scores[j];
           }
           double prob=(rng()>>11)*(1./9007199254740992.);
           if(z==step)prob*=1.-y[2*u];
           int next=0,best=-1;
           for(int j=0;j<m;j++){
               if(z==step && free[j]==target)continue;
               best=j;
               prob-=(1.-eps)*scores[j]/total+eps/m;
               if(prob<=0)break;
           }
           next=free[best];free[best]=free[--m];
           if(next==target){if(z>step)success++;break;}
           a2=a;a=next;
        }
    }
    y[2*u+1]=(1.-y[2*u])*success/draws;
  }
}
