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
DLL double choice(int n, int mode,const int* starts,const int* pick,
                  const int16_t* idx,const float* mat,const double* p,double* g,
                  double* out,int noerror, double* soft, int action) {
    const double eps=noerror?0.:p[64];double loss=0.;
    for(int k=0;k<n;k++){
        const int base=starts[k],m=starts[k+1]-base,a=pick[k];
        double logw[32],prop[32],wt[32];double maxval=-1e100;
        for(int j=0;j<m;j++){
            const int16_t* e=idx+4*(base+j);
            const float* x=mat+9*(base+j);
            double b=p[e[1]];for(int r=0;r<6;r++)b+=x[r]*p[56+r];
            const double u=p[e[0]],v=(1.-x[6])*p[e[2]]+x[6]*p[e[2]+1]+(1.-x[7])*p[e[3]]+x[7]*p[e[3]+1];
            if(mode==1){
               const double shift=std::max(u,v);
               const double t=std::exp(u-shift),r=std::exp(v-shift);
               prop[j]=t/(t+r);
               b+=shift+std::log(.5*(t+r));
            }else{
               b+=u+v+(mode==2?p[62]*x[8]:0.);
            }
            maxval=std::max(maxval,b);logw[j]=b;
        }
        double sum=0.;
        for(int j=0;j<m;j++){wt[j]=std::exp(logw[j]-maxval);sum+=wt[j];}
        double pa=wt[a]/sum;
        double prob=(1.-eps)*pa+eps/m;
        double resp=pa*(1.-eps)/prob;
        if(action!=2)loss-=std::log(prob);
        if(!noerror && action!=2)g[64]+=(pa-1./m)/prob;
        double mixscore=0.;
        if(action==2){
            for(int h=0;h<m;h++){
                double ph=wt[h]/sum;
                mixscore+=soft[base+h]*(1.-eps)*ph/((1.-eps)*ph+eps/m);
            }
        }
        double link=0.;int have=0,direction=0;
        for(int j=0;j<m;j++){
            const int16_t* e=idx+4*(base+j);const float* x=mat+9*(base+j);
            double pij=wt[j]/sum;double dx=resp*(pij-(j==a));
            if(action==1)soft[base+j]=(1-eps)*pij+eps/m;
            if(action==2){
               double obs=soft[base+j];double pj=(1-eps)*pij+eps/m;
               loss-=obs*std::log(pj);
               if(!noerror)g[64]+=obs*(pij-1./m)/pj;
               dx=mixscore*pij-obs*(1.-eps)*pij/pj;
            }
            g[e[1]]+=dx;for(int r=0;r<6;r++)g[56+r]+=dx*x[r];
            double dt=(mode==1?prop[j]:1.)*dx;
            double ds=(mode==1?1.-prop[j]:1.)*dx;
            g[e[0]]+=dt;
            g[e[2]]+=ds*(1.-x[6]);g[e[2]+1]+=ds*x[6];
            g[e[3]]+=ds*(1.-x[7]);g[e[3]+1]+=ds*x[7];
            if(mode==2)g[62]+=dx*x[8];
            if(x[8]>.5){
               link+=(1.-eps)*pij+eps/m;
               have++;direction=e[0]>=7?-1:1;
            }
        }
        if(out){
            out[6*k]=-std::log2(prob);
            out[6*k+1]=link;out[6*k+2]=mat[9*(base+a)+8];out[6*k+3]=have;
            out[6*k+4]=m;out[6*k+5]=direction;
        }
    }
    return loss;
}
