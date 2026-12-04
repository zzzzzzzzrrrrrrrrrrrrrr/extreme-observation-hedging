/* Bootstrap 1D empirical quantile transport on the same sorted support as
 * ProjectionDistance. Each stock receives its whole bootstrap multiplicity. */
#include <math.h>
#include <stdint.h>
void transport_batch(int n, int groups, int nboot, const double *delta,
                     const int32_t *key, const int32_t *nh, const int32_t *ns,
                     const int32_t *weights, double low, double high, double *out) {
    for (int r=0;r<nboot;r++) {
        const int32_t *w=weights+r*groups;
        int ah=0,as=0,th=0,ts=0;
        for(int j=0;j<groups;j++){th+=nh[j]*w[j];ts+=ns[j]*w[j];}
        if(!th||!ts){out[r]=NAN;continue;}
        double ih=1./th,is=1./ts,sum=0.;
        if(low==0. && high==1. && th==ts){
            int diff=0;
            for(int i=0;i<n-1;i++){
                int k=key[i];
                diff+=(k>=0?w[k]:-w[~k]);
                sum+=fabs((double)diff)*delta[i];
            }
            out[r]=sum*ih;
        }else{
            for(int i=0;i<n-1;i++){
                int k=key[i];
                if(k>=0)ah+=w[k];else as+=w[~k];
                double ph=fmin(high,fmax(low,ah*ih));
                double ps=fmin(high,fmax(low,as*is));
                sum+=fabs(ph-ps)*delta[i];
            }
            out[r]=sum/(high-low);
        }
    }
}
