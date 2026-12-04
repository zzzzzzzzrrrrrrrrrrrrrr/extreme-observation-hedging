/* Observable-path likelihood for a finite, single-mark prior.
   The caller supplies one observed stock/market pair and the posterior on
   pre-event anchors. Each candidate integrates its own hidden filter forward. */
#include <math.h>
#include <stddef.h>

void shock_prefix(int kind, int na, int nm, int nt, const double *anchors,
                  const double *marks, const double *days, const double *params,
                  double *out) {
    const double location=params[0], phi=params[1], feedback=params[2], spill=params[3];
    const double gasdf=params[4], df=params[5], s=params[6], body=params[7], cut=params[8];
    const double own=params[9], decay=params[10], xp=params[11], xn=params[12];
    double peak[21], mass[21];
    for(int t=0;t<nt;t++) {peak[t]=-INFINITY; mass[t]=0.;}
    for(int a=0;a<na;a++) {
        const double *v=anchors+5*a;
        for(int k=0;k<nm;k++) {
            const double *m=marks+3*k;
            double ll=v[2]+m[2], f=v[3], clock=v[4], amp=m[0];
            for(int t=0;t<nt;t++,amp*=m[1]) {
                const double *d=days+8*t;
                double hazard=d[2]+own*clock, p=-expm1(-hazard);
                double sigma=v[1]*exp(f)*(kind==1?sqrt(1.+amp):1.);
                double z=(d[0]-(v[0]+(kind==0?amp:0.))*d[1])/sigma;
                double raw=z+p*d[3], jump=fabs(raw)>cut;
                if(t==0 && jump) break;
                double term;
                if(jump) {
                    double xi=raw>0?xp:xn, b=raw>0?d[5]:d[6];
                    double e=(fabs(raw)-cut)/b;
                    term=log(p)+log(raw>0?d[4]:1.-d[4])-log(b)
                         -(xi>1e-10?(1.+1./xi)*log1p(xi*e):e);
                } else {
                    term=body-(df+1.)*.5*log1p((raw/s)*(raw/s)/df)-hazard;
                }
                ll+=term-log(sigma);
                f=location+phi*(f-location)+feedback*(jump?0.:(gasdf+1.)*z*z/(gasdf-2.+z*z)-1.)+spill*d[7];
                clock=decay*clock+(1.-decay)*jump;
                if(t==0 || t==1 || t==3 || t==5 || t==10 || t==20) {
                    if(ll>peak[t]) {mass[t]=mass[t]*exp(peak[t]-ll)+1.; peak[t]=ll;}
                    else mass[t]+=exp(ll-peak[t]);
                }
            }
        }
    }
    for(int t=0;t<nt;t++) out[t]=mass[t]>0?peak[t]+log(mass[t]):-INFINITY;
}
