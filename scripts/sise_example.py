"""Example SISE analysis: S-ELFO satellite 1, two days of A1 + A2 data (USO clock, test consider sigmas), cutoff at the arc end,
24 h of prediction.

EXAMPLE ONLY: every sigma below is a test value, not a physical claim. Setup as the one-satellite Monte Carlo test of the
estimator (degree-20 filter model, 60 s grid, fixed 200 s integrator step, prior 3 cm and 3 um/s, clock prior 1 us and 1e-11,
consider sigmas srp 0.01, k2 0.01, lunar orientation 1 urad, Earth offset 1 m, stations 1 m, range biases 1 m, GNSS orbit 10 m, GNSS
clock 1e-8 s). Messages: Chebyshev (T = 1 h, N = 16), (T = 2 h, N = 20) and Keplerian (T = 1 h, T = 2 h) windows chained over the 24 h,
user clock convention. The 95th percentiles are the time-mixture percentiles of :mod:`lunar_odts.sise` per 1 h age bin (every second
epoch, 30 per bin) and pooled over the 24 h. Line of sight: 300 users in the south polar cap (latitude <= -80 degrees) and 2000 near-uniform
users on the sphere (Fibonacci lattice), 5 degree elevation mask, every second epoch. Prints markdown tables to standard output;
takes about 10 minutes on 10 cores. Deterministic: no random numbers except the documented restarts (seed 0).
"""
import sys
import time

import numpy as np

from lunar_odts import odts as O, consider as CG, clocks as C, reference_orbits as ro, ephemeris, frames, gnss, schedule, stations
from lunar_odts import message as MSG, sise as S, propagate as P, relativity as REL, constants as K
from lunar_odts.forces import ForceModel
from lunar_odts.gravity import GravityField

T0 = time.time(); log=lambda *a: print(f'[{time.time()-T0:7.1f}s]',*a,file=sys.stderr, flush=True)
DAY=86400.0
et0=ro.DEFAULT_ET0
field=GravityField.load(100)
force=ForceModel.from_spice(et0,et0+4*DAY,n_max=20,field=field.truncated(20))
t1=et0+15*DAY
ctx=schedule.Context(earth=ephemeris.EphemerisTable.build(399,et0,t1),itrf=frames.RotationTable.build("J2000","ITRF93",et0,t1),rot_pa=frames.RotationTable.build("J2000","MOON_PA",et0,t1),pa_to_me=frames.pa_to_me("de440"),constellation=gnss.GpsConstellation.nominal(et0),earth_stations=stations.default_earth_stations(),lunar_stations=stations.default_lunar_stations())
SIG=dict(srp=0.01,k2=0.01,pa_rot=1e-6,earth_off=1e-3,stn=1e-3,rbias=1e-3,gnss_orbit=1e-2,gnss_clock=1e-8)
et=et0+np.arange(0.0,3*DAY+1.0,60.0); nd=int(2*DAY/60)+1; kc=nd-1
x0=ro.reference_states("s_elfo")[0]
scale=0.003
sig_orb=np.array([0.01*scale]*3+[1e-6*scale]*3)
sat=O.Satellite("s1",x0,sig_orb,clock=C.CLOCK_CLASSES["uso"],sigma_clock=(1e-6,1e-11))
stn=[s.name for s in ctx.earth_stations]; slots=list(ctx.constellation.names)
groups=[CG.srp(SIG['srp']),CG.tide(SIG['k2']),CG.lunar_orientation(SIG['pa_rot']),CG.lunar_ephemeris(SIG['earth_off']),CG.stations(stn,SIG['stn']),CG.range_bias(stn,SIG['rbias']),CG.gnss_orbit(slots,SIG['gnss_orbit']),CG.gnss_clock(slots,SIG['gnss_clock'])]
ign={f"eop_rot_{a}":"not part of this example" for a in "xyz"}
def blocks(st):
    return O.build_blocks(ctx,et[:nd],{"s1":st["s1"][:nd]},["s1"],a1=True,a2=True)
t=time.time()
pb=O.OdProblem(force,et,[sat],blocks,(),groups,ign,fixed_step_s=200.0,allow_inert=True)
t_build=time.time()-t; log('problem built',t_build,pb.n,pb.n_c,pb.n_rows)
t=time.time(); res=pb.run(cutoffs=[kc],output=[kc]); t_run=time.time()-t
t=time.time(); pred=pb.predict(res.cutoff_estimators[kc],kc,a_max_s=DAY); t_pred=time.time()-t
log('run',t_run,'predict',t_pred,pred.P_con.shape)
snap=res.snapshots[0]
assert np.array_equal(pred.P_con[0],snap.P_con)
pos_rss=[pb.position_rss(pred.P_con[i],'s1')*1e3 for i in (0,60,360,720,1440)]
pos_rss_x=[pb.position_rss(pred.P_x[i],'s1')*1e3 for i in (0,60,360,720,1440)]
log('position rss con (m) at 0,1,6,12,24 h',pos_rss,' P_x',pos_rss_x)
# ---- message representation errors over the 24 h
etp=pred.et; ages=pred.ages
xc=pb.arcs['s1'].states[kc]
fine=etp[0]+np.arange(0,DAY+1,20.0)
Xf=P.propagate(xc,etp[0],fine,force,rtol=1e-12).states
tab=REL.proper_minus_tcl(etp[0],etp[0]+DAY,xc,force)
clk=tab(fine); rate=tab.rate(fine)
def delta_rep(kind,T,N=None,conv='user'):
    nT=int(T/20); out_dr=[];out_dv=[];out_c=[];out_cr=[];out_t=[]
    for w in range(int(DAY/T)):
        i0=w*nT; sl=slice(i0,i0+nT+1); ss=slice(i0,i0+nT+1,2)
        if kind=='cheb': msg=MSG.fit_chebyshev(fine[ss],Xf[ss,:3],fine[i0],T,N,clock=clk[ss],clock_convention=conv)
        else: msg=MSG.fit_keplerian(fine[ss],Xf[ss,:3],Xf[i0+nT//2],fine[i0],T,K.GM_MOON,clock=clk[ss],clock_convention=conv,restarts=8)
        e=MSG.representation_error(msg,fine[sl],Xf[sl],clk[sl],rate[sl])
        last=(w==int(DAY/T)-1)
        n=len(e.t) if last else len(e.t)-1
        out_dr.append(e.dr[:n]);out_dv.append(e.dv[:n]);out_c.append(e.dclock[:n]);out_cr.append(e.dclock_rate[:n]);out_t.append(e.t[:n])
    dr=np.concatenate(out_dr);dv=np.concatenate(out_dv);dc=np.concatenate(out_c);dcr=np.concatenate(out_cr)
    assert len(dr)==len(fine)
    ix=np.rint(ages/20.0).astype(int)
    c=S.C_M_S
    mean_pos=np.hstack([dr[ix]*1e3,(c*dc[ix])[:,None]]); mean_vel=np.hstack([dv[ix]*1e3,(c*dcr[ix])[:,None]])
    return mean_pos,mean_vel
variants={}
for name,args in (('cheb_1h_16',('cheb',3600.0,16)),('cheb_2h_20',('cheb',7200.0,20)),('kepl_1h',('kepl',3600.0)),('kepl_2h',('kepl',7200.0))):
    t=time.time(); variants[name]=delta_rep(*args); log('delta_rep',name,time.time()-t,
        'max |dr| m',np.abs(variants[name][0][:,:3]).max()*1,'max |c dt| m',np.abs(variants[name][0][:,3]).max())
variants_poly={}
variants_poly['cheb_2h_20_poly']=delta_rep('cheb',7200.0,20,conv='polynomial')
P4p = {w: pred.block4('s1', 'pos', w) for w in ('con', 'x')}
P4v = {w: pred.block4('s1', 'vel', w) for w in ('con', 'x')}
z4 = np.zeros((len(ages), 4))
NAMES = ["x", "con", "cheb_1h_16", "cheb_2h_20", "kepl_1h", "kepl_2h"]
nb = 24
BIN_IDX = [np.where((ages >= b * 3600) & (ages < (b + 1) * 3600))[0][::2] for b in range(nb)]
POOL_IDX = np.arange(0, len(ages) - 1, 15)


def _task(job):
    """95th percentile for (kind, variant name, epoch index array); module globals are inherited through fork."""
    kind, name, idx = job
    P4 = P4p if kind == 'pos' else P4v
    mi = 0 if kind == 'pos' else 1
    if name in ('x', 'con'):
        return S.mixture_quantile(0.95, P4[name][idx], z4[idx])
    return S.mixture_quantile(0.95, P4['con'][idx], variants[name][mi][idx])


import multiprocessing as mp
jobs = [(k, n, BIN_IDX[b]) for b in range(nb) for k in ('pos', 'vel') for n in NAMES]
jobs += [(k, n, POOL_IDX) for k in ('pos', 'vel') for n in NAMES]
with mp.get_context('fork').Pool(min(10, mp.cpu_count())) as pool:
    out = pool.map(_task, jobs, chunksize=1)
rows = []
k = 0
for b in range(nb):
    row = {'bin': b}
    for kind in ('pos', 'vel'):
        for n in NAMES:
            row[kind + '_' + n] = out[k]
            k += 1
    rows.append(row)
pooled = {}
for kind in ('pos', 'vel'):
    for n in NAMES:
        pooled[kind + '_' + n] = out[k]
        k += 1
log('quantiles done')
# ---- LOS
Rm=K.MOON_MEAN_RADIUS_KM
cap=S.south_polar_cap(300); glob=S.fibonacci_sphere(2000)
M=np.asarray(ctx.pa_to_me)
idxs=np.arange(0,len(ages),2)
Rpa=ctx.rot_pa(etp[idxs]); Rme=np.einsum('ij,njk->nik',M,Rpa)       # ICRF -> ME
sat_mci=Xf[np.rint(ages[idxs]/20.0).astype(int),:3]
los={}
for uname,U in (('cap',cap),('global',glob)):
    users=Rm*np.einsum('nji,uj->nui',Rme,U)                           # ME -> ICRF (transpose)
    ahat,elev,vis=S.los_geometry(sat_mci,users)
    los[uname]=(ahat,vis)
    log(uname,'visible fraction',vis.mean(),'epochs with any',vis.any(axis=1).mean())
los_rows=[]
for vname in ('cheb_1h_16','kepl_1h'):
    vv=variants[vname]
    for b in range(nb):
        sel=np.where((ages[idxs]>=b*3600)&(ages[idxs]<(b+1)*3600))[0]
        pos4=rows[b]['pos_'+vname]
        r={'variant':vname,'bin':b,'sise4':pos4}
        for uname in ('cap','global'):
            ahat,vis=los[uname]
            mu,sg=S.los_distribution(ahat[sel],P4p['con'][idxs][sel],vv[0][idxs][sel])
            if vis[sel].any():
                r[uname]=S.los_mixture_quantile(0.95,mu,sg,vis[sel])
                r[uname+'_epochmax_max']=np.nanmax(S.los_epoch_maximum(0.95,mu,sg,vis[sel]))
            else: r[uname]=np.nan; r[uname+'_epochmax_max']=np.nan
            r[uname+'_vis']=vis[sel].mean()
        los_rows.append(r)

print(f"problem {t_build:.1f} s, run {t_run:.2f} s, predict {t_pred:.2f} s (1441 ages)")
print("\n| age bin [h] | SISE_pos P_x only | P_con | Cheb 1h/16 | Cheb 2h/20 | Kepl 1h | Kepl 2h | SISE_vel P_x | P_con | Cheb 1h/16 | Cheb 2h/20 | Kepl 1h | Kepl 2h |")
print("|" + "---|" * 13)
names=["x","con","cheb_1h_16","cheb_2h_20","kepl_1h","kepl_2h"]
for r in rows:
    print(f"| {r['bin']}-{r['bin']+1} | " + " | ".join(f"{r['pos_'+n]:.2f}" for n in names) + " | " + " | ".join(f"{r['vel_'+n]*1e3:.3f}" for n in names) + " |")
print("| 24 h pooled | " + " | ".join(f"{pooled['pos_'+n]:.2f}" for n in names) + " | " + " | ".join(f"{pooled['vel_'+n]*1e3:.3f}" for n in names) + " |")
print("(position in m, velocity in mm/s)")
print("\n| variant | age bin | SISE_pos 95% [m] | LOS polar cap [m] | LOS global [m] | ratio cap | ratio global | max over users, cap [m] | visible fraction cap | global |")
print("|" + "---|" * 10)
for r in los_rows:
    print(f"| {r['variant']} | {r['bin']}-{r['bin']+1} | {r['sise4']:.2f} | {r['cap']:.2f} | {r['global']:.2f} | {r['cap']/r['sise4']:.3f} | {r['global']/r['sise4']:.3f} | {r['cap_epochmax_max']:.2f} | {r['cap_vis']:.2f} | {r['global_vis']:.2f} |")
log('done')
