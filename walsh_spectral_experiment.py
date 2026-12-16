"""Walsh-truncated QNN regression; exact NumPy training, Qiskit circuits, optional qBraid inference.
No paid/cloud jobs run unless --qbraid-device is explicitly supplied.
"""
import argparse, csv, json, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NQ=3; N=2**NQ; L=2; VAR_REPS=2
# integer twice-coefficients, so every eigenvalue difference is integer
A=np.array([0,2,1,1,.5,.5,.5,1],float)
TARGET={1:.5,3:.3,5:.2}
Z0=np.array([(-1)**(i&1) for i in range(N)])
W=np.array([[(-1)**((j&z).bit_count()) for z in range(N)] for j in range(N)])
RANKED=sorted(np.flatnonzero(A[1:])+1,key=lambda j:(-abs(A[j]),j))

def fwht(v):
    v=np.array(v,dtype=float,copy=True); n=len(v)
    if n==0 or n&(n-1): raise ValueError('Power of two required')
    h=1
    while h<n:
        t=v.reshape(-1,2*h); u=t[:,:h].copy(); w=t[:,h:].copy()
        t[:,:h]=u+w; t[:,h:]=u-w; h*=2
    return v

def walsh_coefficients(lam): return fwht(lam)/len(lam)
def target(x): return sum(a*np.sin(k*x) for k,a in TARGET.items())
def masks(m): return tuple(sorted(RANKED[:m]))
def truncated(subset):
    a=np.zeros(N); a[0]=A[0]; a[list(subset)]=A[list(subset)]; return a

def candidate_frequencies(a):
    twice=np.rint(2*fwht(a)).astype(int)
    assert np.allclose(twice,2*fwht(a))
    diff=twice[:,None]-twice[None,:]
    assert np.all(diff%2==0)
    gaps=set((diff//2).ravel().tolist()); omega={0}
    for _ in range(L): omega={i+j for i in omega for j in gaps}
    return np.array(sorted(omega))

def spectrum_check(a):
    lam=fwht(A); lt=fwht(a); delta=lam-lt
    # Ordered paths, including multiplicity, not deduplicated frequencies.
    sums=lambda v: np.array([sum(t) for t in itertools.product(v,repeat=L)])
    d=sums(lam)-sums(lt); freq_err=np.mean((d[:,None]-d[None,:])**2)
    tail=np.sum((A-a)**2); expected=2*L*np.sum((A[1:]-a[1:])**2)
    assert np.isclose(np.mean(delta**2),tail) and np.isclose(freq_err,expected)
    selection=(a!=0).astype(float); selection[0]=1
    proj=(W*selection[None,:])@W/N
    assert np.allclose(proj@proj,proj) and np.allclose(proj.T,proj) and np.allclose(proj@lam,lt)
    return tail,freq_err,expected

def floor(omega): return .5*sum(v*v for k,v in TARGET.items() if k not in omega)

def local(mat,q):
    out=np.array([[1]],complex)
    for i in reversed(range(NQ)): out=np.kron(out,mat if i==q else np.eye(2))
    return out

def cx(q,r):
    p=np.arange(N); dest=p^(((p>>q)&1)<<r); out=np.zeros((N,N),complex); out[dest,p]=1; return out

# Operation list shared by reference simulator and Qiskit builder.
def ops(subset, encoder_only=False):
    p=0; out=[]
    for stage in range(L+1):
        if not encoder_only:
            for rep in range(VAR_REPS):
                for q in range(NQ):
                    for kind in ('ry','rz'):
                        out.append((kind,q,p)); p+=1
                for q,r in ((0,1),(1,2)) if rep%2==0 else ((2,1),(1,0)):
                    out.append(('cx',q,r))
        if stage<L:
            for mask in subset: out.append(('phase',mask,float(A[mask])))
    return out,p

X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]],complex); Z=np.diag([1,-1]).astype(complex)
PAULI={(kind,q):local(P,q) for kind,P in [('ry',Y),('rz',Z)] for q in range(NQ)}
CX={(q,r):cx(q,r) for q,r in [(0,1),(1,2),(2,1),(1,0)]}
I=np.eye(N,dtype=complex)

def predict(theta,x,subset, y=None):
    x=np.asarray(x); state=np.zeros((len(x),N),complex); state[:,0]=1
    records=[]; operations,_=ops(subset)
    for kind,q,v in operations:
        if kind=='phase':
            phase=np.exp(-1j*np.outer(x,v*W[q])); state=state*phase
            if y is not None: records.append(('phase',phase,None,None))
        elif kind=='cx':
            g=CX[q,v]; state=state@g.T
            if y is not None: records.append(('cx',g,None,None))
        else:
            P=PAULI[kind,q]; g=np.cos(theta[v]/2)*I-1j*np.sin(theta[v]/2)*P
            state=state@g.T
            if y is not None: records.append(('rot',g,v,state))
    pred=(np.abs(state)**2)@Z0
    if y is None: return pred
    err=pred-y; adj=(2*err/len(x))[:,None]*state*Z0
    grad=np.zeros(len(theta))
    for (kind,g,p,s), op in zip(reversed(records),reversed(operations)):
        if kind=='phase': adj=adj*g.conj()
        else:
            if kind=='rot':
                ds=(-.5j)*(s@PAULI[op[0],op[1]].T)
                grad[p]=2*np.real(np.vdot(adj,ds))
            adj=adj@g.conj()
    return float(np.mean(err**2)),grad

def train(x,y,subset,starts,maxiter):
    fits=[minimize(predict,t,args=(x,subset,y),jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-7}) for t in starts]
    return min(fits,key=lambda r:r.fun),fits

def gate_list(subset,encoder_only=False):
    gates=[]
    for kind,q,v in ops(subset,encoder_only)[0]:
        if kind=='phase':
            bits=[i for i in range(NQ) if (q>>i)&1]; t=bits[-1]
            gates.extend(('cx',(i,t)) for i in bits[:-1]); gates.append(('rz',(t,)))
            gates.extend(('cx',(i,t)) for i in reversed(bits[:-1]))
        else: gates.append((kind,(q,v) if kind=='cx' else (q,)))
    return gates

def raw_resources(subset,encoder_only=False):
    gs=gate_list(subset,encoder_only); d=[0]*NQ
    for _,qs in gs:
        layer=1+max(d[q] for q in qs)
        for q in qs:d[q]=layer
    return len(gs),sum(g=='cx' for g,_ in gs),max(d)

def circuit(x,theta,subset,encoder_only=False,measure=False):
    from qiskit import QuantumCircuit
    qc=QuantumCircuit(NQ,1) if measure else QuantumCircuit(NQ)
    for kind,q,v in (ops(subset,encoder_only)[0][:len(subset)] if encoder_only else ops(subset)[0]):
        if kind=='phase':
            bits=[i for i in range(NQ) if (q>>i)&1]; t=bits[-1]
            for i in bits[:-1]:qc.cx(i,t)
            qc.rz(2*x*v,t) # exp(-i*x*a*Zmask)
            for i in reversed(bits[:-1]):qc.cx(i,t)
        elif kind=='cx':qc.cx(q,v)
        else:getattr(qc,kind)(float(theta[v]),q)
    if measure:qc.measure(0,0)
    return qc

def qiskit_check(theta,subset):
    from qiskit.quantum_info import Statevector
    from qiskit import transpile
    from qiskit.circuit import Parameter
    for x in [-1.23,.37,2.11]:
        s=Statevector.from_instruction(circuit(x,theta,subset)).data
        assert np.isclose(np.dot(np.abs(s)**2,Z0),predict(theta,[x],subset)[0],atol=1e-9)
    # Fixed symbolic encoder x prevents accidental gate cancellation at special x.
    xp=Parameter('x'); result=[]
    for enc in [True,False]:
        qc=circuit(xp,theta,subset,encoder_only=enc)
        tr=transpile(qc,basis_gates=['rz','sx','x','cx'],optimization_level=2,seed_transpiler=42)
        scale=L if enc else 1
        result.extend([scale*sum(tr.count_ops().values()),scale*tr.count_ops().get('cx',0),scale*tr.depth()])
    return result

def writecsv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot_fit_error(rows,out):
    fig,ax=plt.subplots(figsize=(7.2,4.3)); s=sorted(rows,key=lambda r:r['encoder_gate_fraction']); x=[r['encoder_gate_fraction'] for r in s]
    ax.plot(x,[r['test_mse'] for r in s],'o-',label='Held-out QNN MSE'); ax.plot(x,[r['missing_frequency_floor'] for r in s],'s--',label='Missing-frequency population lower bound')
    for r in s:ax.annotate(f"m={r['m']}",(r['encoder_gate_fraction'],r['test_mse']),xytext=(3,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Fraction of original encoder gates retained (raw)',ylabel='Mean squared error');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'fit_error_vs_gates.png',dpi=180);plt.close(fig)

def plot_representable_frequencies(rows,out):
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for r in rows:
        o=candidate_frequencies(truncated(masks(r['m'])));o=o[o>=0]
        ax.scatter(o,np.full(len(o),r['m']),s=19,label=None)
    for k in TARGET:ax.axvline(k,linestyle='--',alpha=.65,label=f'Target {k}')
    ax.set(xlabel='Nonnegative candidate angular frequency',ylabel='Retained nonidentity Walsh terms m',yticks=[r['m'] for r in rows]);ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'representable_frequencies.png',dpi=180);plt.close(fig)

def plot_predictions(rows,grid,preds,out):
    fig,ax=plt.subplots(figsize=(7.2,4.1));ax.plot(grid,target(grid),color='black',linewidth=2,label='Target')
    for m in [7,5,4,2]:
        if m in preds:ax.plot(grid,preds[m],label=f'm={m}')
    ax.set(xlabel='x (radians)',ylabel='Expectation of Z0');ax.legend(ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'regression_fits.png',dpi=180);plt.close(fig)

def plot_empirical(grid,preds,out):
    fig,ax=plt.subplots(figsize=(7.2,4.2)); fs=np.arange(max(max(candidate_frequencies(truncated(masks(m)))) for m in preds)+1)
    for m in [7,5,4,2]:
        if m in preds:
            amplitudes=2*np.abs(np.fft.rfft(preds[m])/len(grid)); amplitudes[0]/=2; ax.plot(fs,amplitudes[fs],'.-',label=f'm={m}')
    ax.scatter(list(TARGET),list(TARGET.values()),marker='x',s=70,color='black',label='Target amplitudes');ax.set(xlabel='Harmonic k',ylabel='One-sided amplitude',xticks=range(0,int(fs[-1])+1,2));ax.legend(ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'learned_spectra.png',dpi=180);plt.close(fig)

def qubit0_counts(counts):
    """Marginalize little-endian binary count keys onto classical bit 0."""
    n0 = n1 = 0
    for key, count in counts.items():
        bits = str(key).replace(' ', '')
        if not bits or any(bit not in '01' for bit in bits):
            raise ValueError(f'Unexpected binary measurement key: {key!r}')
        if count < 0 or int(count) != count:
            raise ValueError(f'Invalid shot count: {count!r}')
        if bits[-1] == '0':
            n0 += int(count)
        else:
            n1 += int(count)
    if n0+n1 <= 0:
        raise ValueError(f'No measurement shots returned: {counts}')
    return n0, n1

def qbraid_inference(args,params,out):
    from qbraid.runtime import QbraidProvider
    provider=QbraidProvider(); device=provider.get_device(args.qbraid_device)
    ms=[int(s) for s in args.hardware_keep.split(',')]; x=np.arange(args.hardware_grid)*2*np.pi/args.hardware_grid
    maxfreq=max(max(candidate_frequencies(truncated(masks(m)))) for m in ms)
    if len(x)<=2*maxfreq:raise ValueError(f'Use hardware-grid > {2*maxfreq} to avoid aliasing')
    print(f'Explicit cloud request: {len(ms)*len(x)} circuits, {args.shots} shots each, device={args.qbraid_device}')
    if not args.confirm_cloud:raise SystemExit('Review device pricing and add --confirm-cloud to submit.')
    records=[]; rows=[]; spectra=[]
    for m in ms:
        qc=[circuit(v,params[m],masks(m),measure=True) for v in x]; estimates=[]
        for start in range(0,len(qc),args.chunk_size):
            chunk=qc[start:start+args.chunk_size]
            if args.batch:
                if not getattr(device.profile,'batch_job_support',False):raise ValueError('Selected device does not advertise batch support')
                job=device.run(chunk,shots=args.shots,as_batch=True); result=job.result()
                if not result.success:raise RuntimeError(f'Batch failed: {job.id}')
                counts=result.data.get_counts(); ids=[str(job.id)]*len(chunk)
            else:
                jobs=device.run(chunk,shots=args.shots); jobs=jobs if isinstance(jobs,list) else [jobs]
                results=[j.result() for j in jobs]
                if not all(r.success for r in results):raise RuntimeError('Cloud circuit failed; inspect qBraid job dashboard')
                counts=[r.data.get_counts() for r in results]; ids=[str(j.id) for j in jobs]
            if len(counts)!=len(chunk):raise RuntimeError('Unexpected count list length')
            for i,(c,jid) in enumerate(zip(counts,ids)):
                n0,n1=qubit0_counts(c); ns=n0+n1
                est=(n0-n1)/ns; estimates.append(est); records.append({'device':args.qbraid_device,'m':m,'x':x[start+i],'job_id':jid,'n0':n0,'n1':n1,'estimate':est,'standard_error':np.sqrt(max(0,1-est**2)/ns)})
            writecsv(out/'qbraid_counts.csv',records)
            print(f"m={m}: collected {len(estimates)}/{len(x)} circuits", flush=True)
        est=np.array(estimates); ideal=predict(params[m],x,masks(m)); f=np.fft.rfft(est)/len(x); f0=np.fft.rfft(ideal)/len(x)
        for k,(v,u) in enumerate(zip(f,f0)):spectra.append({'m':m,'frequency':k,'measured_real':v.real,'measured_imag':v.imag,'measured_amplitude':abs(v)*(1 if k in (0,len(x)//2) else 2),'ideal_amplitude':abs(u)*(1 if k in (0,len(x)//2) else 2)})
        rows.append({'m':m,'measured_target_mse':np.mean((est-target(x))**2),'measured_vs_ideal_mse':np.mean((est-ideal)**2)})
    writecsv(out/'qbraid_metrics.csv',rows);writecsv(out/'qbraid_spectra.csv',spectra)
    fig,ax=plt.subplots(figsize=(7,4))
    for m in ms:
        ss=[r for r in spectra if r['m']==m]; ax.plot([r['frequency'] for r in ss],[r['measured_amplitude'] for r in ss],'.-',label=f'm={m} measured');ax.plot([r['frequency'] for r in ss],[r['ideal_amplitude'] for r in ss],'--',label=f'm={m} ideal')
    ax.set(xlabel='Harmonic',ylabel='Fourier amplitude');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'qbraid_spectra.png',dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='spectral_results');p.add_argument('--case',choices=['baseline','counterexample'],default='baseline');p.add_argument('--seed',type=int,default=42);p.add_argument('--restarts',type=int,default=3);p.add_argument('--maxiter',type=int,default=160);p.add_argument('--train-size',type=int,default=96);p.add_argument('--test-size',type=int,default=512);p.add_argument('--qiskit',action='store_true',help='Cross-check exact simulation and collect logical transpiled metrics');p.add_argument('--qbraid-device');p.add_argument('--hardware-keep',default='7,5');p.add_argument('--hardware-grid',type=int,default=64);p.add_argument('--shots',type=int,default=1024);p.add_argument('--chunk-size',type=int,default=16);p.add_argument('--batch',action='store_true');p.add_argument('--confirm-cloud',action='store_true');p.add_argument('--reuse',action='store_true',help='Load trained parameters and only run qBraid inference');args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    global A,RANKED
    if args.case=='counterexample': A=np.array([0,2,1,1,.5,.5,.5,.5],float)
    RANKED=sorted(np.flatnonzero(A[1:])+1,key=lambda j:(-abs(A[j]),j))
    if args.reuse:
        settings=json.loads((out/'settings.json').read_text())
        if settings['case']!=args.case:raise ValueError('Use same --case as training run')
        if not args.qbraid_device: p.error('--reuse requires --qbraid-device')
        loaded=np.load(out/'parameters.npz');qbraid_inference(args,{int(k[1:]):loaded[k] for k in loaded.files},out);return
    rng=np.random.default_rng(args.seed);x=rng.uniform(0,2*np.pi,args.train_size);y=target(x);xt=rng.uniform(0,2*np.pi,args.test_size);yt=target(xt);grid=np.arange(256)*2*np.pi/256
    assert np.allclose(walsh_coefficients(fwht(A)),A)
    _,num=ops(masks(7));starts=rng.uniform(-np.pi,np.pi,(args.restarts,num))
    # Independent finite difference check for the analytic gradient.
    t=starts[0]; _,gr=predict(t,x,masks(7),y); delta=np.eye(num)[0]*1e-6
    assert np.isclose(gr[0],(predict(t+delta,x,masks(7),y)[0]-predict(t-delta,x,masks(7),y)[0])/2e-6,atol=1e-7)
    rows=[];params={};preds={};freqrows=[];fitsrows=[];spectra=[];base=raw_resources(masks(7),True)[0];fullbase=raw_resources(masks(7))[0]
    for m in range(8):
        sub=masks(m);a=truncated(sub);omega=candidate_frequencies(a);tail,err,theory=spectrum_check(a);fit,fits=train(x,y,sub,starts,args.maxiter);theta=fit.x;params[m]=theta;preds[m]=predict(theta,grid,sub);test=float(np.mean((predict(theta,xt,sub)-yt)**2));population=float(np.mean((preds[m]-target(grid))**2)); enc,cx_e,depth=raw_resources(sub,True);full,cx_f,d_f=raw_resources(sub)
        fft=np.fft.fft(preds[m])/len(grid);ks=np.rint(np.fft.fftfreq(len(grid),d=1/len(grid))).astype(int);outside=float(np.sum(np.abs(fft[~np.isin(ks,omega)])**2));assert outside<1e-18
        lower=floor(omega);assert population+1e-10>=lower
        row=dict(m=m,retained_masks=' '.join(map(str,sub)),encoder_gates=enc,encoder_cx=cx_e,encoder_depth=depth,full_gates=full,full_cx=cx_f,full_depth=d_f,encoder_gate_fraction=enc/base,full_gate_fraction=full/fullbase,distinct_candidate_frequencies=len(omega),bandwidth=max(omega),target_frequencies_retained=sum(k in omega for k in TARGET),eigen_mse=tail,frequency_mse_empirical=err,frequency_mse_theorem=theory,missing_frequency_floor=lower,train_mse=float(fit.fun),test_mse=test,population_mse=population,outside_candidate_power=outside,optimizer_success=bool(fit.success),optimizer_iterations=fit.nit)
        if args.qiskit or args.qbraid_device:
            row.update(zip(['compiled_encoder_gates','compiled_encoder_cx','compiled_encoder_depth','compiled_full_gates','compiled_full_cx','compiled_full_depth'],qiskit_check(theta,sub)))
        rows.append(row);freqrows.extend({'m':m,'frequency':int(k)} for k in omega)
        for i,f in enumerate(fits):fitsrows.append({'m':m,'restart':i,'train_mse':float(f.fun),'iterations':f.nit,'success':f.success})
        for k in range(len(grid)//2+1):spectra.append({'m':m,'frequency':k,'real':fft[k].real,'imag':fft[k].imag,'amplitude':abs(fft[k])*(1 if k in (0,len(grid)//2) else 2)})
        print(f'm={m}: gates={enc}, |Omega|={len(omega)}, test MSE={test:.6g}, floor={lower:.6g}, theorem={theory:.6g}',flush=True)
    # Exhaustive frequency-preserving subset selection, independent of training labels.
    allsub=[]
    for m in range(8):
        for sub in itertools.combinations(RANKED,m):
            o=candidate_frequencies(truncated(sub)); g,c,d=raw_resources(tuple(sorted(sub)),True); allsub.append({'m':m,'masks':' '.join(map(str,sorted(sub))),'gates':g,'cx':c,'depth':d,'bandwidth':max(o),'all_target_frequencies':all(k in o for k in TARGET),'missing_frequency_floor':floor(o),'discarded_energy':float(np.sum((A-truncated(sub))**2))})
    feasible=sorted((r for r in allsub if r['all_target_frequencies']),key=lambda r:(r['gates'],r['discarded_energy'],r['masks']));print('Cheapest candidate-frequency-preserving subset:',feasible[0]);writecsv(out/'all_subsets.csv',allsub)
    selected=tuple(map(int,feasible[0]['masks'].split())); opt,_=train(x,y,selected,starts,args.maxiter); chosen_test=float(np.mean((predict(opt.x,xt,selected)-yt)**2)); print('Frequency-aware subset test MSE:',chosen_test);writecsv(out/'frequency_aware_fit.csv',[dict(feasible[0],train_mse=float(opt.fun),test_mse=chosen_test,population_mse=float(np.mean((predict(opt.x,grid,selected)-target(grid))**2)))])
    writecsv(out/'summary.csv',rows);writecsv(out/'candidate_frequencies.csv',freqrows);writecsv(out/'optimizer_restarts.csv',fitsrows);writecsv(out/'learned_spectra.csv',spectra);writecsv(out/'predictions.csv',[{'m':m,'x':v,'target':target(v),'prediction':preds[m][i]} for m in preds for i,v in enumerate(grid)]);np.savez(out/'parameters.npz',**{f'm{m}':t for m,t in params.items()});np.savez(out/'dataset.npz',x_train=x,y_train=y,x_test=xt,y_test=yt);(out/'settings.json').write_text(json.dumps(vars(args),indent=2));plot_fit_error(rows,out);plot_representable_frequencies(rows,out);plot_predictions(rows,grid,preds,out);plot_empirical(grid,preds,out)
    if args.qbraid_device:qbraid_inference(args,params,out)

if __name__=='__main__':
    main()
