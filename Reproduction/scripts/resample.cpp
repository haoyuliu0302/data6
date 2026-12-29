// Sequential list generation, under each calibrated person's cue weights.
// Input: arrays of first-order utility, second-order utility, lapse by list.
// Output: per-pair counts and several single synthetic response paths for recovery.
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdint>
#ifdef _WIN32
#define DLL extern "C" __declspec(dllexport)
#else
#define DLL extern "C"
#endif
DLL void chain(int n,int L,int reps,int retained,uint64_t seed,const double* w, const double* back,
    const double* lapse, const int8_t* first,const int8_t* amount,uint16_t* joint,uint16_t* seq,int8_t* paths){
 std::mt19937_64 eng(seed);
 auto unif=[&](){return (eng()>>11)*(1./9007199254740992.);};
 for(int h=0;h<n;h++){
   int base=h*L*L;double eps=lapse[h];
   for(int rep=0;rep<reps;rep++){
     const int m=amount[h*reps+rep];if(m==0)continue;
     int order[32],free[32],k=0;
     order[0]=first[h*reps+rep];int a=first[h*reps+rep],a2=-1;
     joint[base+a*L+a]++;
     for(int v=0;v<L;v++){if(v!=a)free[k++]=v;}
     for(int i=1;i<m;i++){
         double weights[32],sum=0.;
         for(int v=0;v<k;v++){
            const int y=free[v];
            weights[v]=w[base+a*L+y]*(a2<0?1.:back[base+a2*L+y]);
            sum+=weights[v];
         }
         double u=unif();int l=0;
         while(l+1<k){
            const double cur=(1.-eps)*weights[l]/sum+eps/k;
            if(u<cur)break;
            u-=cur;++l;
         }
         int b=free[l];free[l]=free[--k];order[i]=b;seq[base+a*L+b]++;
         joint[base+b*L+b]++;
         for(int z=0;z<i;z++){joint[base+b*L+order[z]]++;joint[base+order[z]*L+b]++;}
         a2=a;a=b;
     }
     if(rep<retained)for(int j=0;j<m;j++)paths[(rep*n+h)*L+order[j]]=j+1;
   }
 }
}
