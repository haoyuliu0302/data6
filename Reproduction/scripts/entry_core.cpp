#include <random>
// Individual transition likelihood and gradient. The input arrays already
// encode the currently available legal words and the observed next word.
#include <cmath>
#include <algorithm>
#include <cstdint>
#ifdef _WIN32
#define DLL extern "C" __declspec(dllexport)
#else
#define DLL extern "C"
#endif
// codes packs temporal category, position, spline base index in USF and GloVe.
// features: position covariate, lag2 forward/back, sem2, glove2, list support,
// fractional spline positions and overlap indicator. All are fixed before choice.
DLL double entry_choice(int n, int mode,const int* starts,const int* pick,
                  const int16_t* idx,const float* mat,const double* p,double* g,
                  double* out,int noerror) {
    const double eps=noerror?0.:p[64];double loss=0.;
    for(int k=0;k<n;k++){
        const int base=starts[k],m=starts[k+1]-base,a=pick[k];
        double logw[32],wt[32];double maxval=-1e100;
        for(int j=0;j<m;j++){
            const int16_t* e=idx+4*(base+j);
            const float* x=mat+18*(base+j);
            double b=p[e[1]];for(int r=0;r<6;r++)b+=x[r]*p[56+r];
            const double u=p[e[0]],v=(1.-x[6])*p[e[2]]+x[6]*p[e[2]+1]+(1.-x[7])*p[e[3]]+x[7]*p[e[3]+1];
            b+=u+v+p[62]*x[8];
            for(int z=0;z<5;z++) b+=x[9+z]*p[65+z];
            if(mode>0) b+=p[70]*x[14+2*(mode-1)]+p[71]*x[15+2*(mode-1)];
            maxval=std::max(maxval,b);logw[j]=b;
        }
        double sum=0.;
        for(int j=0;j<m;j++){wt[j]=std::exp(logw[j]-maxval);sum+=wt[j];}
        double pa=wt[a]/sum;
        double prob=(1.-eps)*pa+eps/m;
        double resp=pa*(1.-eps)/prob;
        loss-=std::log(prob);
        if(!noerror)g[64]+=(pa-1./m)/prob;
        double link=0.;int have=0,direction=0;
        for(int j=0;j<m;j++){
            const int16_t* e=idx+4*(base+j);const float* x=mat+18*(base+j);
            double pij=wt[j]/sum;double dx=resp*(pij-(j==a));
            g[e[1]]+=dx;for(int r=0;r<6;r++)g[56+r]+=dx*x[r];
            double dt=dx,ds=dx;
            g[e[0]]+=dt;
            g[e[2]]+=ds*(1.-x[6]);g[e[2]+1]+=ds*x[6];
            g[e[3]]+=ds*(1.-x[7]);g[e[3]+1]+=ds*x[7];
            g[62]+=dx*x[8];
            for(int z=0;z<5;z++)g[65+z]+=dx*x[9+z];
            if(mode>0){
                g[70]+=dx*x[14+2*(mode-1)];g[71]+=dx*x[15+2*(mode-1)];
            }
            if(x[8]>.5){
               link+=(1.-eps)*pij+eps/m;
               have++;direction=e[0]>=7?-1:1;
            }
        }
        if(out){
            out[6*k]=-std::log2(prob);
            out[6*k+1]=link;out[6*k+2]=mat[18*(base+a)+8];out[6*k+3]=have;
            out[6*k+4]=m;out[6*k+5]=direction;
        }
    }
    return loss;
}

DLL void entry_chain(int n,int L,int reps,int retained,uint64_t seed,const double* w, const double* back,
    const double* lapse, const int8_t* first,const int8_t* amount,uint16_t* joint,uint16_t* seq,int8_t* paths,const double* stepweights){
 std::mt19937_64 eng(seed);
 auto unif=[&](){return (eng()>>11)*(1./9007199254740992.);};
 for(int h=0;h<n;h++){
   int base=h*L*L;double eps=lapse[h];
   for(int rep=0;rep<reps;rep++){
     const int m=amount[h*reps+rep];if(m==0)continue;
     int order[32],free[32],k=0;unsigned mask=(1u<<L)-1u;
     order[0]=first[h*reps+rep];int a=first[h*reps+rep],a2=-1;
     mask&=~(1u<<a);joint[base+a*L+a]++;
     for(int v=0;v<L;v++){if(v!=a)free[k++]=v;}
     for(int i=1;i<m;i++){
         double weights[32],sum=0.;
         for(int v=0;v<k;v++){
            const int y=free[v];
            weights[v]=w[base+a*L+y]*(a2<0?1.:back[base+a2*L+y]);
            // Precomputed multipliers. The left and right neighbors are still in the pool iff their bits are set.
            if(stepweights){
                const int flag=int((mask>>(y+1))&1u)+2*int(y>0&&((mask>>(y-1))&1u));
                weights[v]*=stepweights[4*(h*L+y)+flag];
            }
            sum+=weights[v];
         }
         double u=unif();int l=0;
         while(l+1<k){
            const double cur=(1.-eps)*weights[l]/sum+eps/k;
            if(u<cur)break;
            u-=cur;++l;
         }
         int b=free[l];mask&=~(1u<<b);free[l]=free[--k];order[i]=b;seq[base+a*L+b]++;
         joint[base+b*L+b]++;
         for(int z=0;z<i;z++){joint[base+b*L+order[z]]++;joint[base+order[z]*L+b]++;}
         a2=a;a=b;
     }
     if(rep<retained)for(int j=0;j<m;j++)paths[(rep*n+h)*L+order[j]]=j+1;
   }
 }
}
