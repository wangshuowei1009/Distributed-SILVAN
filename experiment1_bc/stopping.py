import numpy as np
import math
C=25
def varbound(w,m,d):
    h=math.log(1/d)/m
    return w+h+math.sqrt(h*h+2*w*h)

def sufficient(w,lengths,D,eps,delta):
    # Split sufficientSamples failure budget among pilot variance, rho, and theorem.
    d=delta/3;m=len(lengths);nu=min(.25,varbound(w,m,d))
    rho=min(D,float(np.mean(lengths)+math.sqrt(2*np.var(lengths,ddof=1)*math.log(2/d)/m)+7*D*math.log(2/d)/(3*m)))
    def den(x):
        g=x*(1-x);y=eps/g;return g*((1+y)*np.log1p(y)-y)
    lo=.5-math.sqrt(eps/3-eps*eps/9);hi=.5
    for _ in range(60):
        mid=(lo+hi)/2
        if den(mid)<=2*eps*eps:hi=mid
        else:lo=mid
    xhat=min(hi,.5-math.sqrt(.25-nu));a=min(-40.,math.log(xhat)-1);b=math.log(xhat);const=math.log(2*rho/d)
    # Enclose supremum: on each interval both numerator and denominator decrease with x.
    # Tail bound follows g*h(eps/g) >= eps*(log(eps/x)-1).
    tail=max(1/eps,(const-a)/(eps*(math.log(eps)-a-1)))
    for k in (20000,100000,500000,2000000):
        ts=np.linspace(a,b,k+1);ds=den(np.exp(ts));nums=const-ts
        lower=max(1/eps,float(np.max(nums/ds)));upper=max(tail,float(np.max(np.maximum(nums[:-1],0)/ds[1:])))
        if math.ceil(lower)==math.ceil(upper):break
    return max(1,math.ceil(upper)),nu,rho,lower,upper

def schedule(w,m0,eps,delta,cap):
    L=math.log(2/delta); v=w+1/m0; lo=max(1,math.ceil(L/eps));hi=max(lo,cap)
    while lo<hi:
        mid=(lo+hi)//2
        if math.sqrt(2*v*L/mid)+L/(3*mid)<=eps:hi=mid
        else:lo=mid+1
    m=min(lo,max(1,cap//4));out=[m]
    while m<cap:
        m=min(cap,math.ceil(1.2*m));out.append(m)
    return out

def bounds(w,mc,k,m,g,budget):
    # Three candidate bounds, separately budgeted. Paper Theorem 4.2 + Proposition 4.3;
    # McDiarmid alternative; two-sided Bennett + union, inverse as in proof of Thm 4.7.
    d=budget/3;h=math.log(5*g/d)/m;nu=min(.25,w+h+math.sqrt(h*h+2*w*h));r0=max(mc,0.)+math.sqrt(4*w*h/C);r=r0+h+math.sqrt(h*h+2*h*r0)
    if k==1:r=0.
    a=2*r+math.sqrt(2*h*(nu+4*r))+h/3
    alt=2*r+math.sqrt(h/2)
    hu=math.log(5*g*k/d)/m;u=math.sqrt(2*nu*hu)+hu/3
    return np.array([a,alt,u,min(a,alt,u),mc,w])

