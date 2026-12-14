// Synchronous, frozen generations. The optimizer clock includes pool creation.
// Only whole batches completed strictly before the deadline are published.
#include "cpso/thread_pool.hpp"
#include "cpso/inverse_diffusion_benchmark.hpp"
#include <numeric>
#include <random>
#include <string>
#include <cmath>

namespace {
using Vec = std::vector<double>;
using Matrix = std::vector<Vec>;
using Clock = std::chrono::steady_clock;
enum Variant { Classic, Inertia, Constriction, Ring, CLPSO, SLPSO, SPSO, FIPS, CSO, DMS };
}
extern "C" int cpso_inverse_baseline(int m, int n, int d, int steps, int workers,
    unsigned long long seed, int budget, double deadline, int schedule,
    double* trace, int capacity, double* elapsed, int* discarded) try {
    const auto start = Clock::now();
    if (m<0 || m>DMS || n<4 || n%2 || d<1 || budget<n || workers<1 || capacity<1) return -1;
    auto now = [&]{ return std::chrono::duration<double>(Clock::now()-start).count(); };
    std::mt19937_64 rng(seed);
    auto u = [&]{ return std::generate_canonical<double,53>(rng); };
    auto index = [&](int count){ return std::uniform_int_distribution<int>(0,count-1)(rng); };
    std::normal_distribution<double> normal;
    cpso::ThreadPool pool(workers);
    Matrix x(n,Vec(d)),v=x,pbest=x,proposal=x;
    Vec value(n),pf(n,INFINITY),fresh(n),mean(d);
    std::vector<int> order(n),active(n),leader(n),stall(n);
    std::iota(order.begin(),order.end(),0);
    std::vector<std::vector<int>> inform(n), exemplar(n,std::vector<int>(d));
    auto renew = [&]{
        for(int i=0;i<n;++i) inform[i]={i};
        for(int i=0;i<n;++i)
            for(int j=0;j<3;++j) inform[index(n)].push_back(i);
    };
    if(m==SPSO) renew();
    for(int i=0;i<n;++i) for(int j=0;j<d;++j){
        x[i][j]=4*u()-2;
        if(m==SPSO) v[i][j]=4*u()-2-x[i][j];
        else if(m!=CSO && m!=SLPSO) v[i][j]=.8*u()-.4;
    }
    const double chi=2/(2.1+std::sqrt(4.1*4.1-16.4));
    int fe=0,rows=0,g=0,best=0;
    double record=INFINITY;
    *discarded=0;
    while(fe<budget){
        if(deadline && now()>=deadline) break;
        int count=std::min(budget-fe,(fe && m==CSO)?n/2:n);
        std::iota(active.begin(),active.end(),0);
        if(!fe) proposal=x;
        else {
            const double progress=std::min(1.,double(g)/std::max(1,schedule-1));
            const double inertia=.9-(m==DMS?.7:.5)*progress;
            std::fill(leader.begin(),leader.end(),best);
            if(m==CSO || m==SLPSO){
                std::fill(mean.begin(),mean.end(),0.);
                for(auto& row:x) for(int j=0;j<d;++j) mean[j]+=row[j]/n;
            }
            if(m==CSO){
                std::shuffle(order.begin(),order.end(),rng);
                for(int r=0;r<count;++r){
                    int a=order[2*r],b=order[2*r+1];
                    if(value[b]<value[a]) std::swap(a,b);
                    active[r]=b; leader[b]=a;
                }
            }
            if(m==SLPSO){
                std::stable_sort(order.begin(),order.end(),[&](int a,int b){return value[a]>value[b];});
                active=order;
            }
            if(m==DMS){
                if(g%5==0) std::shuffle(order.begin(),order.end(),rng);
                for(int k=0;k<n;){
                    int end=n-k<=4?n:k+3, winner=order[k];
                    for(int t=k;t<end;++t) if(pf[order[t]]<pf[winner]) winner=order[t];
                    for(int t=k;t<end;++t) leader[order[t]]=winner;
                    k=end;
                }
            }
            for(int r=0;r<count;++r){
                int i=active[r], left=(i+n-1)%n,right=(i+1)%n;
                if(m==Ring || m==SPSO){
                    leader[i]=i;
                    if(m==Ring){
                        for(int t:{left,right}) if(pf[t]<pf[leader[i]]) leader[i]=t;
                    }else for(int t:inform[i]) if(pf[t]<pf[leader[i]]) leader[i]=t;
                }
                int l=leader[i];
                if(m==CLPSO && (!g || stall[i]>=7)){
                    auto tournament=[&]{
                        int a=i,b=i;
                        while(a==i) a=index(n);
                        while(b==i || b==a) b=index(n);
                        return pf[a]<=pf[b]?a:b;
                    };
                    double prob=.05+.45*std::expm1(10.*i/(n-1))/std::expm1(10.);
                    bool changed=false;
                    for(auto& t:exemplar[i]){
                        t=u()<prob?tournament():i;
                        changed |= t!=i;
                    }
                    if(!changed) exemplar[i][index(d)]=tournament();
                    stall[i]=0;
                }
                Vec center,dir;
                double scale=0,a=0,b=0,c=0;
                if(m==SPSO){
                    center.resize(d);dir.resize(d);
                    double radius=0,norm=0;
                    bool same=pbest[i]==pbest[l];
                    for(int j=0;j<d;++j){
                        double z=x[i][j];
                        center[j]=(.5+std::log(2.))*(same?(pbest[i][j]-z)/2:
                            (pbest[i][j]+pbest[l][j]-2*z)/3);
                        radius+=center[j]*center[j];
                        dir[j]=normal(rng); norm+=dir[j]*dir[j];
                    }
                    if(norm>0) scale=u()*std::sqrt(radius/norm);
                }
                if(m==SLPSO){
                    if(r==n-1 || u()>std::pow(1.-double(r)/n,.5*std::log(std::ceil(d/100.)))){
                        proposal[r]=x[i]; continue;
                    }
                    a=u();b=u();c=u();
                }
                for(int j=0;j<d;++j){
                    double z=x[i][j],w=v[i][j],next;
                    if(m==CSO){
                        a=u();b=u();c=u();
                        next=a*w+b*(x[l][j]-z)+.1*c*(mean[j]-z);
                    }else if(m==SLPSO){
                        int t=order[r+1+index(n-r-1)];
                        next=a*w+b*(x[t][j]-z)+c*.0001*d*(mean[j]-z);
                    }else if(m==SPSO) next=w/(2*std::log(2.))+center[j]+scale*dir[j];
                    else if(m==CLPSO) next=inertia*w+1.49445*u()*(pbest[exemplar[i][j]][j]-z);
                    else if(m==FIPS){
                        a=u();b=u();
                        next=chi*(w+2.05*(a*(pbest[left][j]-z)+b*(pbest[right][j]-z)));
                    }else{
                        a=u();b=u();
                        double force=(m==Classic || m==DMS?2:2.05)*(a*(pbest[i][j]-z)+b*(pbest[l][j]-z));
                        next=m==Constriction?chi*(w+force):(m==Classic?1:inertia)*w+force;
                    }
                    if(m==Classic || m==Ring || m==Inertia || m==CLPSO || m==DMS)
                        next=std::clamp(next,-.8,.8);
                    proposal[r][j]=std::clamp(z+next,-2.,2.);
                    v[i][j]=std::abs(z+next)>2?-.5*next:next;
                }
            }
            ++g;
        }
        if(deadline && now()>=deadline) break;
        pool.parallel_for(static_cast<std::size_t>(count),[&](std::size_t i){
            fresh[i]=cpso::evaluate_inverse_diffusion_benchmark(proposal[i],steps);
        });
        double timestamp=now();
        if(deadline && timestamp>=deadline){*discarded=count;break;}
        double before=record;
        for(int r=0;r<count;++r){
            int i=active[r];
            x[i]=proposal[r]; value[i]=fresh[r];
            if(value[i]<pf[i]){
                pf[i]=value[i];pbest[i]=x[i];stall[i]=0;
                if(pf[i]<record){record=pf[i];best=i;}
            }else ++stall[i];
        }
        if(m==SPSO && record>=before) renew();
        fe+=count;
        if(rows>=capacity) return -2;
        trace[3*rows]=fe;trace[3*rows+1]=timestamp;trace[3*rows+2]=record;
        ++rows;
    }
    *elapsed=now();
    return rows;
} catch (...) { return -3; }
