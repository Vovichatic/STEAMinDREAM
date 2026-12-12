"""Test waveform augmentation using fluctuations learned from external pulses."""

import argparse
import json

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from competition_external import (
    DATA, OUT, SEED, common, compare, external_data, rank, test_data, v3_models,
)
from competition_refine import amplitude_and_scope, match_caen, read_sources
from competition_submission import features, model_for, predict, sha256, write_json


METHODS = ('course_residuals', 'maedgen_residuals', 'ne213a_residuals', 'organic_residuals')


def source_residuals(source, target, amplitude_bin):
    source = uniform_filter1d(source, 3, axis=1)
    target = uniform_filter1d(target, 3, axis=1)
    center = np.median(source, axis=0)
    source_quartiles = np.quantile(source, [.25,.75], axis=0)
    target_quartiles = np.quantile(target, [.25,.75], axis=0)
    relative_spread = np.clip(np.diff(target_quartiles,axis=0)[0] /
                              np.maximum(np.diff(source_quartiles,axis=0)[0],.006),.25,2)
    if amplitude_bin == 0:
        relative_spread = np.minimum(relative_spread,1)
    return (source-center)*relative_spread


def edges(x):
    return np.quantile(x,[1/3,2/3])


def synthesize(raw,y,donors,external,method,seed):
    rng = np.random.default_rng(seed)
    template = match_caen(raw,donors,seed)
    clean_pulse = np.median(raw[:,:80],axis=1)[:,None]-raw
    peak = 90+uniform_filter1d(clean_pulse[:,90:116],3,axis=1).argmax(axis=1)
    amplitude = clean_pulse.max(axis=1)
    _, local = common(raw)
    offsets = np.arange(-10,160)
    coordinates = peak[:,None]+offsets
    taper = np.clip((offsets+10)/8,0,1)*np.clip((160-offsets)/32,0,1)
    # Keep the trigger, peak amplitude and original background of each course waveform.
    taper *= np.clip((np.abs(offsets)-2)/4,0,1)
    trusted = (external['split']==0)|(external['split']==1)
    for cls in (0,1):
        lookup=np.flatnonzero(y==cls)
        caen_band=np.searchsorted(edges(amplitude[lookup]),amplitude[lookup])
        if method=='course_residuals':
            source=local[lookup]
            groups=caen_band
        else:
            group=external['group']
            domain_keep = (group<=1 if method=='organic_residuals' else
                           (group==1 if method=='maedgen_residuals' else group==0))
            source_mask=trusted & domain_keep & (external['y']==cls)
            source=external['wave'][source_mask]
            ext_snr=external['snr'][source_mask]
            groups=np.searchsorted(edges(ext_snr),ext_snr)
        for band in range(3):
            selected=lookup[caen_band==band]
            src=source[groups==band]
            calibrated=source_residuals(src,local[selected],band)
            indices=rng.integers(len(calibrated),size=len(selected))
            delta=np.clip(calibrated[indices],-.16,.16)*taper*.45
            template[selected[:,None],coordinates[selected]] -= delta*amplitude[selected,None]
    return template


def measure(models,waves,labels,threads):
    baseline, shifted, learners = models
    fx=features(waves)['full']
    base=baseline.classes_[predict(baseline,fx).argmax(axis=1)]
    amp,scope=amplitude_and_scope(waves,base)
    p_shifted=predict(shifted,fx)[:,1:]
    score=p_shifted[:,1]/np.maximum(p_shifted.sum(axis=1),1e-12)
    category=np.where(scope,score>=.5,base)
    results={'v3':compare(category,category,labels,amp)}
    for name,model in learners.items():
        p=predict(model,fx)[:,1:]
        alternate=p[:,1]/np.maximum(p.sum(axis=1),1e-12)
        for mode,keeper in (('blend',scope),('weak',scope&(amp<=900))):
            projected=np.where(keeper,(score+alternate)>=1,category)
            results[name+'/'+mode]=compare(projected,category,labels,amp)
    return results


def fold(waves, labels, train, evaluation, train_donors, eval_donors, external, threads, methods, noise_seeds):
    baseline,shifted,_,_=v3_models(waves,labels,train,train_donors,threads)
    clean=features(waves[train])['full']
    use=train[(labels[train]>=0)&(waves[train].min(axis=1)>160)]
    normal=features(match_caen(waves[use],train_donors,SEED+2))['full']
    y=np.r_[labels[train],labels[use],labels[use]]
    learners={}
    for name in methods:
        synth=synthesize(waves[use],labels[use],train_donors,external,name,SEED+13)
        converted=features(synth)['full']
        model=model_for('lightgbm_full',threads,SEED)
        model.fit(np.concatenate((clean,normal,converted)),y)
        learners[name]=model
        print('Trained',name,'with',len(use),'added waveforms',flush=True)
    models=(baseline,shifted,learners)
    suites={'clean':waves[evaluation]}
    suites.update({f'stress_{seed}':match_caen(waves[evaluation],eval_donors,seed) for seed in noise_seeds})
    results={name:measure(models,raw,labels[evaluation],threads) for name,raw in suites.items()}
    for condition,row in results.items():
        print('Test',condition,{k:v['correct']-row['v3']['correct'] for k,v in row.items()},flush=True)
    return results


def run(args):
    with threadpool_limits(limits=args.threads):
        waves, labels, datar, members=read_sources()
        external=external_data()
        target=test_data()
        donors=target['donors']
        order=np.random.default_rng(SEED).permutation(len(donors))
        train_donors,eval_donors=donors[order[::2]],donors[order[1::2]]
        report=dict(status='screening',fold={}, source_sha256=sha256(DATA),
                    approach='Add regularized external within-class pulse deviations to CAEN-shaped course events.')
        path=OUT/'competition_external_residuals.json'
        if args.resume:
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['status'] != 'screening' or saved['source_sha256'] != report['source_sha256']:
                raise ValueError('Saved report cannot be resumed')
            report = saved
        elif path.exists():
            raise FileExistsError(path)
        for number,(train,test) in enumerate(((members[0],members[1]),(members[1],members[0])),1):
            if str(number) in report['fold']:
                continue
            training=np.flatnonzero(train&~datar)
            evaluation=np.flatnonzero(test&~train&~datar&(labels>=0))
            print('Source fold',number,len(training),len(evaluation),flush=True)
            report['fold'][str(number)]=fold(waves,labels,training,evaluation,train_donors,eval_donors,
                                             external,args.threads,METHODS,(100+number,200+number))
            write_json(path,report)
        report['rank']=rank(report['fold'])
        ranking=sorted((name for name in report['rank'] if name!='v3' and not name.startswith('course_residuals')),
                       key=lambda name:(report['rank'][name]['stress_total'],report['rank'][name]['clean_total']),
                       reverse=True)
        finalist=ranking[0].split('/')[0]
        report['datar_finalist']=finalist
        training=np.flatnonzero(~datar)
        evaluation=np.flatnonzero(datar&(labels>=0))
        report['datar']=fold(waves,labels,training,evaluation,train_donors,eval_donors,external,
                             args.threads,('course_residuals',finalist),(112,212,312))
        report['status']='finished'
        write_json(path,report)
        print('Final report',path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args())
