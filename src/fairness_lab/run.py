"""Run and save reproducible experiment and evidence artifacts."""
import argparse, hashlib, json, platform, sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from importlib.metadata import version
from sklearn.base import clone
from .data import load_data, split_data, FEATURES
from .pipeline import make_pipeline, weights_for_training
from .metrics import evaluate, training_spd

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_ARTIFACTS = (
    'experiment_console.txt', 'fairness_comparison.png', 'group_counts.csv',
    'group_metrics.csv', 'metrics.json', 'metrics_comparison.csv',
    'performance_comparison.png',
)
OPTIONAL_ARTIFACTS = ('interpretation.md',)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def run(seed=42, test_size=.30, output_dir=ROOT/'results'):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    data_path = ROOT/'data/raw/german.data'
    df = load_data(data_path); train,test = split_data(df,seed,test_size)
    original,weighted = weights_for_training(train)
    w=weighted.instance_weights
    if not (np.isfinite(w).all() and (w>0).all() and np.ptp(w)>0): raise ValueError('Invalid reweighing weights')
    models={}; groups=[]; ids={}
    for name in ('baseline','mitigated'):
        model=clone(make_pipeline(seed))
        kwargs = {'model__sample_weight':w} if name=='mitigated' else {}
        model.fit(train[FEATURES],train.label,**kwargs)
        prob=model.predict_proba(test[FEATURES])[:,1]; pred=(prob>=.5).astype(int)
        metrics,rows=evaluate(test,pred,prob); models[name]=metrics
        groups += [dict(model=name,**r) for r in rows]; ids[name]=test.index.tolist()
    assert ids['baseline']==ids['mitigated']
    counts=pd.concat([x.assign(partition=n).groupby(['partition','age_group','label']).size().rename('count').reset_index() for n,x in [('train',train),('test',test)]],ignore_index=True)
    counts.to_csv(out/'group_counts.csv',index=False); pd.DataFrame(groups).to_csv(out/'group_metrics.csv',index=False)
    keys=[k for k in models['baseline'] if k!='confusion_matrix']
    table=pd.DataFrame([{'metric':k,'baseline':models['baseline'][k],'mitigated':models['mitigated'][k], 'delta':(models['mitigated'][k]-models['baseline'][k]) if models['baseline'][k] is not None and models['mitigated'][k] is not None else None} for k in keys])
    table.to_csv(out/'metrics_comparison.csv',index=False)
    training={'unweighted_SPD':training_spd(original),'reweighted_SPD':training_spd(weighted)}
    metadata=json.loads((ROOT/'data/provenance.json').read_text()) if (ROOT/'data/provenance.json').exists() else {'url':'offline copy, provenance not recorded'}
    result={'dataset':{**metadata,'sha256':sha(data_path),'records':len(df)},'seed':seed,'test_size':test_size,'group_definition':'unprivileged age < 25 (0); privileged age >= 25 (1)','label_definition':'raw 1 -> favorable 1; raw 2 -> unfavorable 0','versions':{'python':sys.version,'machine':platform.machine(),**{p:version(p) for p in ['aif360','scikit-learn','numpy','pandas','matplotlib']}},'features':FEATURES,'model':'LogisticRegression(max_iter=2000, random_state=seed); threshold 0.5', 'counts':counts.to_dict('records'),'train_ids':train.index.tolist(),'test_ids':ids,'training_label_disparity':training,'models':models,'groups':groups}
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for filename,ks,ideals,title in [('fairness_comparison.png',['SPD','DI','EOD','AOD'],[0,1,0,0],'Group fairness (test set)'),('performance_comparison.png',['accuracy','balanced_accuracy','precision','recall','F1','ROC_AUC'],None,'Predictive performance (test set)')]:
        fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(ks)); width=.35
        for offset,name in [(-width/2,'baseline'),(width/2,'mitigated')]: ax.bar(x+offset,[models[name][k] if models[name][k] is not None else np.nan for k in ks],width,label=name)
        if ideals is not None:
            for i,ideal in enumerate(ideals): ax.plot([i-.42,i+.42],[ideal,ideal],color='black',linestyle='--',linewidth=1.4,label='Parity ideal' if i==0 else None)
        ax.set_xticks(x,ks); ax.set_ylabel('Metric value'); ax.set_title(title); ax.axhline(0,color='grey',linewidth=.5); ax.legend(loc='upper left', bbox_to_anchor=(1.01,1)); fig.tight_layout(); fig.savefig(out/filename,dpi=160); plt.close(fig)
    lines=['# Interpretation','',f'Test set: {len(test)} records. Age <25 is unprivileged; age >=25 is privileged. Raw good-credit labels are historical, not validated truth.', '',f"Training label SPD changed from {training['unweighted_SPD']:.4f} to {training['reweighted_SPD']:.4f} after weighting. This measures weighted training labels, not test predictions.",'', 'For test predictions, differences are unprivileged minus privileged; DI is unprivileged divided by privileged.']
    for k,ideal in [('SPD',0),('DI',1),('EOD',0),('AOD',0)]:
        a,b=models['baseline'][k],models['mitigated'][k]
        if a is None or b is None: lines.append(f'- {k}: N/A due to an undefined denominator.')
        else:
            change='closer to' if abs(b-ideal)<abs(a-ideal) else ('farther from' if abs(b-ideal)>abs(a-ideal) else 'equally close to')
            lines.append(f'- {k}: {a:.4f} to {b:.4f}, {change} its parity ideal of {ideal}.')
    younger = {row['model']: row for row in groups if row['group'] == 'under_25'}
    fpr_before, fpr_after = younger['baseline']['FPR'], younger['mitigated']['FPR']
    fpr_text = (f'{fpr_before:.4f} to {fpr_after:.4f}'
                if fpr_before is not None and fpr_after is not None else 'N/A')
    lines += ['', f"Accuracy: {models['baseline']['accuracy']:.4f} to {models['mitigated']['accuracy']:.4f}; see metrics_comparison.csv for all predictive metrics.", f'Under-25 false-positive rate: {fpr_text}.', '', 'Small subgroup counts can make rates unstable. Proxy features remain, and omitting age and personal status does not ensure fairness. Metric ideals can conflict. The age cutoff is a design choice; one historical dataset and one split cannot establish ethical or legal fairness. This is educational research, not a production lending system.']
    (out/'interpretation.md').write_text('\n'.join(lines)+'\n')
    print('Dataset SHA-256:',sha(data_path)); print('Train/test counts:'); print(counts.to_string(index=False)); print('\nMetrics:'); print(table.to_string(index=False)); print('\nTraining label SPD:', training); print('\nGroup metrics:'); print(pd.DataFrame(groups).to_string(index=False)); print('\nConfusion matrices (rows true [0,1], columns predicted [0,1]):', {k:v['confusion_matrix'] for k,v in models.items()})
    return result

def manifest(out):
    """Hash required outputs and the optional, ignored local interpretation.

    Call only after the console file is fully written. The CLI does this itself;
    do not redirect or tee its output into experiment_console.txt concurrently.
    """
    out = Path(out)
    missing = [name for name in REQUIRED_ARTIFACTS if not (out/name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {', '.join(missing)}")
    data = {
        'schema_version': 1,
        'required': {name: sha(out/name) for name in REQUIRED_ARTIFACTS},
        'optional': {name: sha(out/name) if (out/name).is_file() else None
                     for name in OPTIONAL_ARTIFACTS},
    }
    (out/'experiment_manifest.json').write_text(json.dumps(data, indent=2)+'\n')

def verify_manifest(out):
    """Return errors; optional absence is allowed but present files are checked."""
    out = Path(out)
    data = json.loads((out/'experiment_manifest.json').read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        return ['Unsupported manifest schema']
    required, optional = data.get('required'), data.get('optional')
    if not isinstance(required, dict) or not isinstance(optional, dict):
        return ['Manifest must contain required and optional artifact maps']
    if set(required) != set(REQUIRED_ARTIFACTS) or set(optional) != set(OPTIONAL_ARTIFACTS):
        return ['Manifest artifact list does not match the expected policy']
    errors = []
    for name, expected in required.items():
        if not (out/name).is_file():
            errors.append(f'Missing required artifact: {name}')
        elif not isinstance(expected, str) or sha(out/name) != expected:
            errors.append(f'Hash mismatch: {name}')
    for name, expected in optional.items():
        if (out/name).is_file() and (not isinstance(expected, str) or sha(out/name) != expected):
            errors.append(f'Hash mismatch or missing recorded hash: {name}')
    return errors

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=42); parser.add_argument('--test-size',type=float,default=.3); parser.add_argument('--output-dir',type=Path,default=ROOT/'results')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--verify-manifest',action='store_true',help='Verify required files and any present optional files')
    actions.add_argument('--refresh-manifest',action='store_true',help='Hash existing outputs after all writers have finished')
    args=parser.parse_args()
    if args.verify_manifest:
        errors=verify_manifest(args.output_dir)
        if errors:
            print('\n'.join(errors),file=sys.stderr); sys.exit(1)
        print('Manifest verified: required artifacts and present optional artifacts match.')
    elif args.refresh_manifest:
        manifest(args.output_dir)
    else:
        output=StringIO()
        with redirect_stdout(output):
            run(args.seed,args.test_size,args.output_dir)
        console=output.getvalue()
        (args.output_dir/'experiment_console.txt').write_text(console)
        print(console,end='')
        manifest(args.output_dir)
