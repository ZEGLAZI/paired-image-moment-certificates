// Unit rays of a feature box and a quadratic lower bound for each ridge-class contrast.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

extern "C" void dsyev_(const char*,const char*,const int*,double*,const int*,double*,double*,const int*,int*);
namespace {
constexpr int kMax = 10;
constexpr int kShape = 9;
constexpr double tol = 1e-8;
using Vec = std::array<double,kMax>;
using Mat = std::array<Vec,kMax>;
double dot(const Vec& a,const Vec& b,int n) {
    double sum=0; for(int j=0;j<n;++j) sum+=a[j]*b[j]; return sum;
}
double kernel(double x) {return (8*x+x*x)/39;}
struct Range {double lo,hi;};
Range ratio(double x,double y,double lower,double upper) {
    return {std::min(x/lower,x/upper),std::max(y/lower,y/upper)};
}
struct RayBox {
    int k=0;
    double H=0;
    std::array<int,kShape> active{};
    Vec lo{},hi{},center{};
    std::vector<Vec> corners;
    void prepareCorners() {
        if(!corners.empty()) return;
        corners.resize(1<<k);
        for(int s=0;s<(1<<k);++s){
            Vec& x=corners[s]; x[0]=H;
            for(int j=0;j<k;++j) x[j+1]=(s&(1<<j))?hi[j]:lo[j];
            double norm=std::sqrt(dot(x,x,k+1));
            for(int j=0;j<=k;++j)x[j]/=norm;
        }
    }
    double minimize(const Vec& g,Vec& feasible){
        double num=g[0]*H;
        for(int j=0;j<k;++j) num+=std::min(g[j+1]*lo[j],g[j+1]*hi[j]);
        if(num>=0){
            prepareCorners(); double best=std::numeric_limits<double>::infinity();
            for(const auto& x:corners){double v=dot(g,x,k+1);if(v<best){best=v;feasible=x;}}
            return best-1e-11;
        }
        double left=0,right=std::sqrt(dot(g,g,k+1))/H+1e-12;
        for(int step=0;step<18;++step){
            double t=(left+right)/2,derivative=H*(H*t+g[0]);
            for(int j=0;j<k;++j){
                double z=-g[j+1];
                derivative+=std::max(0.,t*lo[j]-z)*lo[j]-std::max(0.,z-t*hi[j])*hi[j];
            }
            if(derivative>=0)right=t;else left=t;
        }
        double t=(left+right)/2, polar=0,norm2=0;
        feasible[0]=t*H;
        for(int j=0;j<k;++j){
            double z=-g[j+1],x=std::clamp(z,t*lo[j],t*hi[j]);feasible[j+1]=x;
            polar-=std::max((z-x)*lo[j],(z-x)*hi[j])/H;norm2+=x*x;
        }
        double len=std::sqrt(norm2+feasible[0]*feasible[0]);
        for(int j=0;j<=k;++j)feasible[j]/=len;
        return -std::sqrt(norm2+(-g[0]-polar)*(-g[0]-polar))-1e-11;
    }
};
double quadratic(const Mat& m,const Vec& x,int n){
    double sum=0;for(int i=0;i<n;++i)sum+=x[i]*dot(m[i],x,n);return sum;
}
int compareQuadratic(double c,const Vec& b,Mat Q,RayBox& box,int rounds,Vec& witness){
    int n=box.k+1,info=0,worksize=64*kMax;
    double eig[kMax],matrix[kMax*kMax],work[64*kMax];
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)matrix[i*n+j]=Q[i][j];
    const char job='N',upper='U';
    dsyev_(&job,&upper,&n,matrix,&n,eig,work,&worksize,&info);
    if(info!=0)return 0;
    double shift=eig[0]-1e-10;Mat P=Q;
    for(int j=0;j<n;++j)P[j][j]-=shift;
    Vec u=box.center,s{},grad{},pu{},delta{};
    for(int it=0;it<rounds;++it){
        for(int j=0;j<n;++j){pu[j]=dot(P[j],u,n);grad[j]=b[j]+2*pu[j];}
        double linear=box.minimize(grad,s);
        if(c+shift-dot(u,pu,n)+linear>39*tol)return 1;
        if(c+dot(b,s,n)+quadratic(Q,s,n)<-39*tol){witness=s;return 2;}
        for(int j=0;j<n;++j)delta[j]=s[j]-u[j];
        double gap=-dot(grad,delta,n);if(gap<1e-12)break;
        double den=2*quadratic(P,delta,n),step=den<=1e-16?1.:std::clamp(gap/den,0.,1.);
        for(int j=0;j<n;++j)u[j]+=step*delta[j];
    }
    return 0;
}
}

// mode 0: independent intervals, 1: shared first-order bound, 2: sharp affine control,
// 3: quadratic class certificate. State 2 is a feasible flip in the declared box.
extern "C" int checkClass(int n,const double* h,const double* v,double norm2,const double* U,
    const double* A,const double* prior,const double* lo,const double* hi,int mode,int* state,int* rival,double* witness){
    RayBox box;box.H=std::sqrt(norm2);
    double nlo=norm2,nhi=norm2,nmid=norm2,known2=norm2;
    Vec mid{},radius{};
    for(int k=0;k<kShape;++k){
        mid[k]=(lo[k]+hi[k])/2;radius[k]=(hi[k]-lo[k])/2;
        double shortv=std::clamp(0.,lo[k],hi[k]);nlo+=shortv*shortv;
        nhi+=std::max(lo[k]*lo[k],hi[k]*hi[k]);nmid+=mid[k]*mid[k];
        if(lo[k]==hi[k])known2+=lo[k]*lo[k];
        else {int j=box.k++;box.active[j]=k;box.lo[j]=lo[k];box.hi[j]=hi[k];}
    }
    box.H=std::sqrt(known2);nlo=std::sqrt(nlo);nhi=std::sqrt(nhi);nmid=std::sqrt(nmid);
    if(box.H<1e-10 || nlo<1e-12){*state=0;return -1;}
    box.center[0]=box.H/nmid;
    for(int j=0;j<box.k;++j)box.center[j+1]=mid[box.active[j]]/nmid;
    std::vector<Vec> V(n);
    std::vector<double> p(n),s0(n),sl(n),su(n),scores(prior,prior+n),margins(n);
    for(int r=0;r<n;++r){
        double ak=v[r],sigma=0; p[r]=v[r];
        for(int k=0;k<kShape;++k){
            double z=U[r*kShape+k];p[r]+=z*mid[k];sigma+=std::abs(z)*radius[k];
            if(lo[k]==hi[k])ak+=z*lo[k];
        }
        V[r][0]=ak/box.H;for(int j=0;j<box.k;++j)V[r][j+1]=U[r*kShape+box.active[j]];
        s0[r]=h[r]+p[r]/nmid;
        Range extent=ratio(p[r]-sigma,p[r]+sigma,nlo,nhi);
        sl[r]=h[r]+std::max(-.5,extent.lo);su[r]=h[r]+std::min(.5,extent.hi);
        for(int j=0;j<n;++j)scores[j]+=kernel(s0[r])*A[r*n+j];
    }
    int winner=std::max_element(scores.begin(),scores.end())-scores.begin();
    std::vector<int> rivals;
    for(int j=0;j<n;++j)if(j!=winner){
        Vec slopes{};double centre=0,rem=0,boxmargin=prior[winner]-prior[j];
        for(int r=0;r<n;++r){
            double d=A[r*n+winner]-A[r*n+j];boxmargin+=d*kernel(d>=0?sl[r]:su[r]);
            double w=d*(8+2*s0[r]);centre+=p[r]*w;
            for(int k=0;k<kShape;++k)slopes[k]+=w*U[r*kShape+k];
            if(d<0)rem+=d*std::max(std::pow(sl[r]-s0[r],2),std::pow(su[r]-s0[r],2));
        }
        double width=0;for(int k=0;k<kShape;++k)width+=std::abs(slopes[k])*radius[k];
        double tang=scores[winner]-scores[j]+(ratio(centre-width,centre+width,nlo,nhi).lo-centre/nmid+rem)/39;
        margins[j]=mode==0?boxmargin:tang;
        if(margins[j]<=tol)rivals.push_back(j);
    }
    if(rivals.empty()){*state=1;return winner;}
    if(mode<2){*state=0;return winner;}
    std::sort(rivals.begin(),rivals.end(),[&](int a,int b){return margins[a]<margins[b];});
    Vec atom{};
    if(mode==2){
        for(int r=0;r<n;++r){
            sl[r]=h[r]+box.minimize(V[r],atom);
            Vec neg=V[r];for(int k=0;k<=box.k;++k)neg[k]=-neg[k];
            su[r]=h[r]-box.minimize(neg,atom);
        }
    }
    bool unresolved=false;
    for(int j:rivals){
        int dim=box.k+1;
        double c=39*(prior[winner]-prior[j]),rem=0,center=0;Vec b{};Mat Q{};
        for(int r=0;r<n;++r){
            double d=A[r*n+winner]-A[r*n+j];
            if(mode==2){
                double w=d*(8+2*s0[r]);center+=w*(s0[r]-h[r]);
                for(int l=0;l<dim;++l)b[l]+=w*V[r][l];
                if(d<0)rem+=d*std::max(std::pow(sl[r]-s0[r],2),std::pow(su[r]-s0[r],2));
            }else{
                c+=d*(8+h[r])*h[r];
                for(int l=0;l<dim;++l){
                    b[l]+=d*(8+2*h[r])*V[r][l];
                    for(int k=0;k<dim;++k)Q[l][k]+=d*V[r][l]*V[r][k];
                }
            }
        }
        if(mode==2){
            double lb=scores[winner]-scores[j]+(box.minimize(b,atom)-center+rem)/39;
            if(lb<=tol){*state=0;return winner;}
        }else{
            Vec alternative{};
            int sign=compareQuadratic(c,b,Q,box,12,alternative);
            if(sign==2){
                *state=2;*rival=j;
                std::copy(lo,lo+kShape,witness);
                for(int l=0;l<box.k;++l)witness[box.active[l]]=box.H*alternative[l+1]/alternative[0];
                return winner;
            }
            if(sign==0)unresolved=true;
        }
    }
    *state=unresolved?0:1;return winner;
}
