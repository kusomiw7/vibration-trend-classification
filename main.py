#!/usr/bin/env python3
"""Vibration trend classification and onset estimation, v3.
Keeps the v2 classifier and JSON I/O; adds a shoulder guard on the
sustained-rise onset (see _rise_onset). Standard library only.
"""
import bisect
import json
import math
import os
import statistics
import sys
LABELS=("sustained_rise","step_stable","spike_recovery","no_change","insufficient_data")
def _median(xs):
    return statistics.median(xs)
def _quantile(xs,q):
    s=sorted(xs)
    if not s:return 0.0
    pos=q*(len(s)-1);lo=int(math.floor(pos));hi=int(math.ceil(pos))
    if lo==hi:return s[lo]
    return s[lo]*(hi-pos)+s[hi]*(pos-lo)
def _floor_split(y):
    n=len(y)
    if n<8:return [False]*n
    c_lo,c_hi=min(y),max(y)
    if c_hi-c_lo<0.35:return [False]*n
    for _ in range(30):
        lo=[v for v in y if abs(v-c_lo)<=abs(v-c_hi)]
        hi=[v for v in y if abs(v-c_lo)>abs(v-c_hi)]
        if not lo or not hi:return [False]*n
        nlo=sum(lo)/len(lo);nhi=sum(hi)/len(hi)
        if abs(nlo-c_lo)<1e-9 and abs(nhi-c_hi)<1e-9:
            c_lo,c_hi=nlo,nhi;break
        c_lo,c_hi=nlo,nhi
    if c_hi-c_lo<0.35:return [False]*n
    lo_vals=[10**v for v in y if abs(v-c_lo)<=abs(v-c_hi)]
    if _median(lo_vals)>0.13:return [False]*n
    thr=(c_lo+c_hi)/2.0
    return [v<thr for v in y]
def _hinge_onset(ta,ya,c0):
    n=len(ya)
    s1=[0.0]*(n+1);s2=[0.0]*(n+1);t1=[0.0]*(n+1);t2=[0.0]*(n+1);ty=[0.0]*(n+1)
    for i in range(n):
        s1[i+1]=s1[i]+ya[i];s2[i+1]=s2[i]+ya[i]*ya[i];t1[i+1]=t1[i]+ta[i];t2[i+1]=t2[i]+ta[i]*ta[i];ty[i+1]=ty[i]+ta[i]*ya[i]
    t_k=ta[c0];cand=[k for k in range(n) if t_k-35.0<=ta[k]<=t_k]
    if len(cand)>60:
        step=len(cand)/60.0;cand=[cand[int(i*step)] for i in range(60)]
    best=None
    for k in cand:
        tau=ta[k];a=bisect.bisect_left(ta,tau-30.0);e=bisect.bisect_right(ta,tau+35.0)
        if k-a<6 or e-k<8:continue
        npre=k-a;npost=e-k;level=(s1[k]-s1[a])/npre
        q1=s1[e]-s1[k];q2=s2[e]-s2[k];tt1=t1[e]-t1[k];tt2=t2[e]-t2[k];tyy=ty[e]-ty[k]
        num=(tyy-tau*q1)-level*(tt1-tau*npost);den=tt2-2*tau*tt1+tau*tau*npost
        if den<=0:continue
        slope=num/den
        if slope<=0:continue
        sse_pre=(s2[k]-s2[a])-2*level*(s1[k]-s1[a])+npre*level*level
        sse_post0=q2-2*level*q1+npost*level*level
        sse_post=sse_post0-2*slope*num+slope*slope*den
        score=(sse_pre+sse_post)/(npre+npost)
        if best is None or score<best[0]:best=(score,tau)
    return best[1] if best else ta[c0]
def _global_hinge(ta, ya, c0):
    """Compare common-domain hinge and step residuals, rather than fitting
    different 30/35-day windows. Center time for numerical stability.
    Prefix sums give O(n) work, with an intercept fitted jointly with slope.
    """
    n = len(ya)
    if n < 15 or c0 < 6:
        return None
    t = [x-ta[0] for x in ta]
    sy=[0.0]*(n+1); sy2=[0.0]*(n+1); st=[0.0]*(n+1)
    st2=[0.0]*(n+1); sty=[0.0]*(n+1)
    for i,(x,y) in enumerate(zip(t,ya)):
        sy[i+1]=sy[i]+y; sy2[i+1]=sy2[i]+y*y
        st[i+1]=st[i]+x; st2[i+1]=st2[i]+x*x; sty[i+1]=sty[i]+x*y
    mean=sy[n]/n
    null=max(0.0,sy2[n]-sy[n]*mean)
    best=None; best_step=math.inf
    for k in range(6,min(c0+4,n-7)):
        tau=t[k]; m=n-k
        sx=st[n]-st[k]-tau*m
        sx2=st2[n]-st2[k]-2*tau*(st[n]-st[k])+tau*tau*m
        sxy=sty[n]-sty[k]-tau*(sy[n]-sy[k])
        den=sx2-sx*sx/n
        if den>1e-12:
            num=sxy-sx*mean
            if num>0:
                slope=num/den; err=max(0.0,null-num*num/den)
                if best is None or err<best[0]:
                    best=(err,k,slope,mean-slope*sx/n)
        if sy[n]-sy[k] > m*sy[k]/k:
            e=max(0.0,sy2[n]-sy[k]*sy[k]/k-(sy[n]-sy[k])**2/m)
            best_step=min(best_step,e)
    if best is None or null<1e-12:
        return None
    err,k,slope,base=best
    return (ta[k],err/null,best_step/null,slope,base)


def _short_recovered_spike(ta, ya, b0, d):
    """A median-of-five needs five elevated points in v1. Retain an
    isolated, clearly supported shorter excursion (>=3 actual readings),
    but never interpret a single-point artifact as a change.
    """
    n=len(ya); threshold=b0+max(d,0.085)
    i=6; best=None
    while i<n:
        if ya[i]<=threshold:
            i+=1; continue
        j=i+1
        while j<n and ya[j]>threshold: j+=1
        if j-i>=3 and n-j>=3:
            peak=_median(ya[i:j]); amp=peak-b0
            # Require a stable pre-event baseline and actual recovery in
            # the final observations, not just one low reading.
            pre=_median(ya[max(0,i-8):i]); end=_median(ya[-min(5,n-j):])
            low=sum(x<b0+0.5*amp for x in ya[j:])
            if amp>=max(0.10,1.3*d) and abs(pre-b0)<max(d,0.35*amp) and end<b0+0.45*amp and low>=3:
                if best is None or amp>best[0]:best=(amp,i)
        i=j
    return None if best is None else best[1]


def _rise_onset(ta, ya, med5, c0, hinge, b0, d):
    """Onset for a sustained rise, guarded against a pre-onset shoulder.

    The global hinge fits one flat level + one slope over the whole
    series, so when the baseline already carries a mild elevation (a
    shoulder / temporary effect) before the real rise, it latches onto
    the shoulder start and reports an onset days too early (official
    dev-1: 31.89 vs true 42.09). The shoulder shows up as smoothed
    readings already well above the baseline in the 15 days before the
    hinge onset; a clean single rise never does (max 0.045 dex over 350
    synthetic ramps, vs 0.126 on dev-1). Only then, fall back to the
    local hinge onset, which fits a 30-day pre-window and is robust to
    the shoulder. Otherwise keep the global onset, which is far more
    accurate on ordinary ramps (335/350 within 4 days vs 182/350 local).
    """
    g=hinge[0]
    pre=[med5[i] for i in range(len(ta)) if g-15.0<=ta[i]<g]
    shoulder=(max(pre)-b0) if pre else 0.0
    if shoulder>max(0.06,0.6*d):
        return _hinge_onset(ta,ya,c0)
    return g


def classify(t,v):
    n=len(t)
    if n!=len(v) or any(not math.isfinite(x) for x in t) or any(not math.isfinite(x) or x<=0 for x in v):
        return ("insufficient_data",None)
    if n<4:return ("insufficient_data",None)
    y=[math.log10(x) for x in v];floor=_floor_split(y)
    active_idx=[i for i in range(n) if not floor[i]]
    is_glitch=[False]*n
    for i in range(n):
        if not floor[i]:continue
        pi=bisect.bisect_right(active_idx,i)-1;ni=bisect.bisect_left(active_idx,i)
        if pi>=0 and ni<len(active_idx) and (t[i]-t[active_idx[pi]]<=3.0) and (t[active_idx[ni]]-t[i]<=3.0):is_glitch[i]=True
    cnt_idx=[i for i in range(n) if (not floor[i]) or is_glitch[i]]
    if len(cnt_idx)<15:return ("insufficient_data",None)
    if t[cnt_idx[-1]]-t[cnt_idx[0]]<14:return ("insufficient_data",None)
    ta=[t[i] for i in active_idx];ya=[y[i] for i in active_idx];na=len(ya)
    if na<2:return ("insufficient_data",None)
    b0=_median(ya[:min(10,na)]);diffs=[abs(ya[k+1]-ya[k]) for k in range(min(12,na)-1)]
    s=max(0.012,1.4826*_median(diffs)/math.sqrt(2)) if diffs else 0.012
    d=max(0.055,3.5*s)
    med5=[_median(ya[max(0,i-2):min(na,i+3)]) for i in range(na)]
    bpeak=_quantile(med5,0.90);bend=_median(ya[-min(10,na):])
    # Rule C must run before smoothing can erase a 2-point tail.
    k=na
    tail_thr=b0+max(d,0.06)
    while k>0 and ya[k-1]>tail_thr:k-=1
    short_tail=False
    if 2<=na-k<=5 and k>0:
        tc=[t[i] for i in cnt_idx]
        before=bisect.bisect_left(tc,ta[k])-1
        if before>=0 and tc[-1]-(tc[before]+ta[k])/2<7.0:
            short_tail=True
    short_spike=_short_recovered_spike(ta,ya,b0,d)
    ps=[0.0]*(na+1)
    for i in range(na):ps[i+1]=ps[i]+med5[i]
    best_diff=0.0
    for k in range(6,na-6):
        m_pre=(ps[k]-ps[0])/k;m_post=(ps[na]-ps[k])/(na-k);dd=abs(m_post-m_pre)
        if dd>best_diff:best_diff=dd
    if best_diff<0.065 and (bpeak-b0)<d:
        return ("spike_recovery",ta[short_spike]) if short_spike is not None else (("insufficient_data",None) if short_tail else ("no_change",None))
    half_thr=b0+max(0.06,0.5*(bpeak-b0));c0=None;i=0
    while i<na:
        if med5[i]>half_thr:
            j=i
            while j+1<na and med5[j+1]>half_thr:j+=1
            run_len=j-i+1
            if run_len>=5 or (j==na-1 and run_len>=2):c0=i;break
            i=j+1
        else:i+=1
    if c0 is None:
        return ("spike_recovery",ta[short_spike]) if short_spike is not None else (("insufficient_data",None) if short_tail else ("no_change",None))
    amp=max(med5)-b0;peak_i=med5.index(max(med5));onset_idx=c0
    while onset_idx>0 and med5[onset_idx-1]>b0+0.5*d:onset_idx-=1
    recovered=(amp>=d) and (bend-b0<0.5*amp) and sum(1 for k in range(peak_i,na) if med5[k]<b0+0.5*amp)>=3
    if recovered and peak_i>=c0:return ("spike_recovery",ta[onset_idx])
    if short_spike is not None:
        return ("spike_recovery",ta[short_spike])
    if short_tail:
        return ("insufficient_data",None)
    if na-c0<=5:
        tail_elev=[k for k in range(c0,na) if ya[k]>b0+0.5*d]
        if 2<=len(tail_elev)<=5:
            tc=[t[i] for i in cnt_idx];t_first_tail=ta[tail_elev[0]];pre_times=[x for x in tc if x<t_first_tail];t_pre=pre_times[-1] if pre_times else tc[0]
            if (tc[-1]-(t_pre+t_first_tail)/2.0)<7.0:return ("insufficient_data",None)
    hinge=_global_hinge(ta,med5,c0)
    rise_onset=_rise_onset(ta,ya,med5,c0,hinge,b0,d) if hinge is not None else None
    strong_rise=(hinge is not None and hinge[1]<0.20 and hinge[1]<0.65*hinge[2] and hinge[3]*(ta[-1]-hinge[0])>=max(0.10,2*d))
    if strong_rise:
        rise_idx=bisect.bisect_left(ta,rise_onset);post_cnt=na-rise_idx;post_span=ta[-1]-ta[rise_idx]
        if post_cnt>=7 and post_span>=14:
            return ("sustained_rise",rise_onset)
    post_cnt=na-onset_idx;post_span=ta[-1]-ta[onset_idx]
    if post_cnt<7 or post_span<14:return ("insufficient_data",None)
    post_y=ya[c0:];m=len(post_y);third=max(1,m//3);early=_median(post_y[:third]);late=_median(post_y[-third:]);rise_gain=late-early;post_t=ta[c0:];mt=sum(post_t)/m;my=sum(post_y)/m;den=sum((x-mt)**2 for x in post_t)
    slope=sum((post_t[k]-mt)*(post_y[k]-my) for k in range(m))/den if den else 0.0
    if rise_gain>max(0.05,0.12*amp) or slope*post_span>max(0.08,0.15*amp):
        # A sharp level shift with a noisy plateau can have a positive
        # fitted slope; only override the old rule when the step fit wins
        # decisively on the same domain.
        if hinge is not None and hinge[2]<0.12 and hinge[2]<0.35*hinge[1]:
            return ("step_stable",ta[onset_idx])
        if hinge is not None and hinge[1]<0.35 and hinge[1]<0.8*hinge[2]:
            return ("sustained_rise",rise_onset)
        return ("sustained_rise",_hinge_onset(ta,ya,c0))
    return ("step_stable",ta[onset_idx])
def main():
    in_dir=os.environ.get("MAKEFUN_INPUT_DIR","/input");out_dir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(out_dir,exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):continue
        in_path=os.path.join(in_dir,name);out_path=os.path.join(out_dir,name[:-len(".in")]+".out")
        try:
            with open(in_path,"r",encoding="utf-8") as f:line=f.readline()
            data=json.loads(line);label,onset=classify(data["timestamps"],data["values"])
            if label not in ("no_change","insufficient_data"):
                onset=float(onset);onset=min(max(onset,data["timestamps"][0]),data["timestamps"][-1])
            else:onset=None
        except Exception:label,onset="insufficient_data",None
        with open(out_path,"w",encoding="utf-8") as f:f.write(json.dumps({"label":label,"onset_time":onset})+"\n")
    return 0
if __name__=="__main__":sys.exit(main())
