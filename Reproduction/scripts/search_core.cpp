// Evaluation and list-wise simulation for sequential choices. No file system or network access.
#include <cmath>
#include <random>
#include <cstdint>
#include <algorithm>
#ifdef _WIN32
#define DLL extern "C" __declspec(dllexport)
#else
#define DLL extern "C"
#endif
// ids: item, position, signed displacement, association, corpus similarity, plus joint indicator.
static inline double eta(const double* par,const int16_t* e,int features) {
    double z=0;
    for(int f=0;f<features;f++)z+=par[e[f]];
    return z;
}
DLL double objective(int n,int m,int width,int features,const int16_t* codes,const int8_t* order,
                     const int8_t* gate,const int8_t* kind,int restrict_edges,const double* par,
                     double* grad,double* vals) {
    double loss=0.;
    for(int a=0;a<n;a++){
        const int8_t *ord=order+a*m;
        bool available[32];std::fill(available,available+m,true);
        double* row=vals+a*10;
        for(int k=0;k<m-1&&ord[k+1]>=0;k++){
            const int last=ord[k], next=ord[k+1],off=(a*m+last)*m;
            available[last]=false;
            if(restrict_edges && !gate[off+next])continue;
            double v[32],mx=-1e90;
            int choices[32],J=0;
            for(int j=0;j<m;j++){
                if(!available[j] || (restrict_edges&&!gate[off+j]))continue;
                const int16_t *e=codes+(off+j)*width;
                v[j]=eta(par,e,features);mx=std::max(mx,v[j]);
                choices[J++]=j;
            }
            if(J==0) return NAN;
            double den=0., score=v[next]-mx;
            for(int h=0;h<J;h++){
                const int j=choices[h];
                v[j]=std::exp(v[j]-mx);den+=v[j];
            }
            double correction=1./den,pr=0;
            for(int h=0;h<J;h++){
                const int j=choices[h];const double prob=v[j]*correction;
                double dx=prob-(j==next);
                if(kind[off+j])pr+=prob;
                const int16_t *e=codes+(off+j)*width;
                for(int f=0;f<features;f++)grad[e[f]]+=dx;
            }
            const double nll=std::log(den)-score;
            loss+=nll;row[0]+=nll;row[1]++;row[2]+=pr;row[3]+=kind[off+next];row[4]+=(J>1);
            if(pr>0. && J>1){row[5]+=nll;row[6]++;row[7]+=(pr-kind[off+next])*(pr-kind[off+next]);row[8]+=pr;row[9]+=kind[off+next];}
        }
    }
    return loss;
}
// Always start with the first valid report, emit exactly the observed number of different correct items.
DLL void simulate(int n,int m,int width,int features,const int16_t* codes,const int8_t* order,
                  const double *par,int draws,uint64_t seed,uint16_t* inclusion,uint16_t* consecutive) {
    std::mt19937_64 rng(seed);
    for(int a=0;a<n;a++){
        const int8_t *ord=order+a*m;int k=0;
        while(k<m && ord[k]>=0) k++;
        if(k==0)continue;
        double probabilities[32*32];
        for(int h=0;h<m*m;h++)
            probabilities[h]=std::exp(eta(par,codes+(a*m*m+h)*width,features));
        uint16_t *q=inclusion+a*m*m,*r=consecutive+a*m*m;
        for(int rep=0;rep<draws;rep++){
            int chosen[32],pool[32],left=0;
            int last=ord[0];chosen[0]=last;q[last*m+last]++;
            for(int j=0;j<m;j++)if(last!=j)pool[left++]=j;
            for(int b=1;b<k;b++){
                const double* w=probabilities+last*m;
                double den=0.;
                for(int j=0;j<left;j++)den+=w[pool[j]];
                double u=(rng()>>11)*(1./9007199254740992.)*den;
                int h=0;
                while(h+1<left && u>=w[pool[h]]){u-=w[pool[h]];h++;}
                const int y=pool[h];pool[h]=pool[--left];
                r[last*m+y]++;chosen[b]=y;
                for(int x=0;x<=b;x++){q[y*m+chosen[x]]++;if(x<b)q[chosen[x]*m+y]++;}
                last=y;
            }
        }
    }
}
