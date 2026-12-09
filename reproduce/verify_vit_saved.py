"""Recheck saved ViT pooling and batch/single-image label parity; no neural inference."""
from __future__ import annotations
import argparse, hashlib, importlib.util, itertools, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def main(args):
    start=time.monotonic();root=args.root.resolve()
    stage=root/'archive_extracted/gpu_consolidated/ijcv_reprise/stage8_natural_context_audit'
    audit=stage/'postprocessing/kaggle_gpu_v2/supplement_audit_v1'
    reader_mod=load_module('saved_vit_reader',audit/'supplement_reader.py')
    plans=json.loads((stage/'sampling_plans.json').read_text())['plans']
    selection=json.loads((stage/'selected_sources.json').read_text())
    archive_names=('IJCV_GPU_V2_AUDIT_SUPPLEMENT_001.zip','IJCV_GPU_V2_AUDIT_SUPPLEMENT_002.zip','IJCV_GPU_V2_AUDIT_SUPPLEMENT_INDEX.zip','IJCV_GPU_V2_LIGHT(2).zip')
    hashes={n:sha(root/'archives'/n) for n in archive_names}
    counts={kind:Counter() for kind in ('main','replay')};rows=[]
    subsets=tuple(itertools.combinations(range(6),3));sublookup={s:i for i,s in enumerate(subsets)}
    geometry=np.array([sublookup[tuple(sorted(p[:3]))] for p in itertools.permutations(range(6))])
    with reader_mod.SupplementReader(upload_root=root/'archives',light_root=root/'archive_extracted/gpu_light',evidence_root=stage/'postprocessing/kaggle_gpu_v2/reproducibility/available_audit_v1') as reader:
        for kind,ordinals in [('main',range(400)),('replay',selection['replay_ordinals'])]:
            for ordinal in ordinals:
                base=f'{kind}/{ordinal:03d}';marker=reader.read_json(base+'/COMPLETE.json');c=counts[kind];c['sources']+=1
                if not marker['eligible']:
                    c['ineligible']+=1;continue
                c['eligible']+=1
                pair_arrays=[]
                for phase in ('audit','exhaustive'):
                    prep=reader.read_npz(base+'/'+phase+'/preparation.npz')
                    assert prep['embeddings'].dtype==np.dtype('<f4') and prep['token_pairs'].shape==(20,2,768)
                    patch_keys=[np.ascontiguousarray(p).tobytes() for p in prep['patches_rgb']]
                    assert len(set(patch_keys))==6
                    means={}
                    for subset in subsets:
                        order=sorted(subset,key=patch_keys.__getitem__)
                        m=np.divide(np.add(np.add(prep['embeddings'][order[0]],prep['embeddings'][order[1]],dtype=np.float32),prep['embeddings'][order[2]],dtype=np.float32),np.float32(3),dtype=np.float32)
                        m[m==np.float32(0)]=np.float32(0);means[subset]=m
                    pairs=np.asarray([[means[s],means[tuple(i for i in range(6) if i not in s)]] for s in subsets],dtype='<f4')
                    assert pairs.tobytes()==np.ascontiguousarray(prep['token_pairs']).tobytes()
                    assert len(set(p.tobytes() for p in pairs))==20
                    assert prep['fibre_to_representation'].tolist()==list(range(20))
                    assert np.array_equal(prep['representation_ids'],geometry)
                    pair_arrays.append(pairs.tobytes());c['pooling_preparations_checked']+=1
                assert pair_arrays[0]==pair_arrays[1]
                calls_a=reader.read_json(base+'/audit/calls.json')['records']
                calls_b=reader.read_json(base+'/exhaustive/calls.json')['records']
                phase_a=reader.read_json(base+'/audit/phase.json');phase_b=reader.read_json(base+'/exhaustive/phase.json')
                assert phase_a['batch_size']==phase_b['batch_size']==32 and phase_a['adaptive_batch_size']==phase_b['adaptive_batch_size']==1
                prefix=len(plans[ordinal]['plan']['unique_prefix_indices'])
                b_by_index={r['index']:r for r in calls_b};assert len(b_by_index)==720
                max_delta=0.;different_hash=0
                for pos,a in enumerate(calls_a):
                    b=b_by_index[a['index']]
                    assert a['label']==b['label']
                    assert a['top2_indices']==b['top2_indices']
                    delta=max(abs(x-y) for x,y in zip(a['top2_logits'],b['top2_logits']))
                    assert delta<0.005
                    max_delta=max(max_delta,delta);different_hash+=a['logits_sha256']!=b['logits_sha256']
                    c['paired_labels_checked']+=1
                    c['singleton_vs_batch_labels_checked' if pos>=prefix else 'prefix_batch_vs_batch_labels_checked']+=1
                c['different_full_logit_hashes']+=different_hash
                c['exhaustive_labels']+=720
                rows.append(dict(kind=kind,ordinal=ordinal,prefix=prefix,paid=len(calls_a),singletons=len(calls_a)-prefix,max_top2_difference=max_delta,different_full_logit_hashes=different_hash))
                if (ordinal+1)%50==0:print(json.dumps({'progress':kind,'ordinal':ordinal}),flush=True)
    report={'status':'PASS_SAVED_VIT_FLOAT32_FIBRES_AND_LABEL_PARITY','new_neural_calls':0,'archive_sha256':hashes,'counts':{k:dict(v) for k,v in counts.items()},'max_top2_difference':max(r['max_top2_difference'] for r in rows),'all_eligible_families_exactly_20_float32_byte_keys':True,'exact_class_label_equality_all_paid_queries':True,'full_logits_bitwise_equal':False,'scope':'Recomputed pooling from saved six-patch embeddings and compared saved queried labels against exhaustive journals; no checkpoint re-inference or absent full-logit NPY rehash. Batch32 is the maximum batch size, with a shorter final batch.','sources':rows,'elapsed_seconds':time.monotonic()-start}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='sources'},indent=2))

def cli():
    import tempfile
    from types import SimpleNamespace
    from prepare_pr_evidence import safe_extract
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=Path('archives'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    archives = args.archives.resolve()
    with tempfile.TemporaryDirectory(prefix='pr-vit-trace-check-') as name:
        root = Path(name)
        (root/'archives').symlink_to(archives, target_is_directory=True)
        for archive, folder in [('IJCV_GPU_V2_Audit_Consolide_Preuves_et_Code_2026_12_08.zip', 'gpu_consolidated'), ('IJCV_GPU_V2_LIGHT(2).zip', 'gpu_light')]:
            safe_extract(archives/archive, root/'archive_extracted'/folder)
        main(SimpleNamespace(root=root, output=args.out.resolve()))

if __name__ == '__main__':
    cli()
