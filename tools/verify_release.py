"""Verify release weights, standalone imports and frozen validation endpoints."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils import save_json, resolve_device, seed_everything
from utils.engine import (inference_config,validate_checkpoint,make_dataset,
                          make_loader,make_model,execution_identity)
from utils.checkpoint import load_model_weights, load_checkpoint
from utils.paths import DEFAULT_TRUST_MANIFEST
from utils.optim import configure_runtime
from utils.progress import evaluate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='auto')
    p.add_argument('--output',required=True)
    p.add_argument('--load-only',action='store_true')
    p.add_argument('--manifest', default=str(DEFAULT_TRUST_MANIFEST),
                   help='Previously audited trusted manifest; never create one for an untrusted pickle')
    a = p.parse_args(argv)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    device = resolve_device(a.device)
    manifest_path = Path(a.manifest).expanduser().resolve()
    if not manifest_path.is_file():
        p.error('Trusted weights manifest is absent. Supply an independently audited manifest using --manifest or SAGE_CD_TRUST_MANIFEST; weights are not bundled with the source checkout.')
    manifest = json.loads(manifest_path.read_text())
    records=[]
    for entry in manifest['checkpoints']:
        if 'local_file' not in entry:
            continue
        state = load_checkpoint(ROOT/entry['local_file'], trust_manifest=manifest_path)
        config = inference_config(state)
        config['training']['device'] = str(device)
        seed_everything(config['training']['seed'])
        configure_runtime(config,device)
        validate_checkpoint(state,config,verify_data=not a.load_only)
        model = load_model_weights(make_model(config,device),state).eval()
        record=dict(seed=entry['seed'],selected_epoch=state['epoch'],
                    sha256=state['_checkpoint_sha256'],strict_load=True,
                    parameters=sum(p.numel() for p in model.parameters()))
        if not a.load_only:
            data=make_dataset(config,'val')
            result=evaluate(model,make_loader(config,data),device)
            expected=state['history'][-1]['validation']
            for key in ('unique_pixel','patch','events','event_macro','evaluated_samples','complete'):
                if result[key]!=expected[key]:
                    raise AssertionError(f"Frozen validation mismatch: seed{entry['seed']} {key}")
            record.update(validation=result,exact_frozen_validation=True)
        records.append(record)
        print(f"seed{entry['seed']}: strict load OK; exact validation={record.get('exact_frozen_validation','not requested')}",flush=True)
        del model,state
    modules={}
    for name,module in list(sys.modules.items()):
        if name.split('.')[0] in ('models','datasets','losses','metrics','utils','compare','third_party'):
            file=getattr(module,'__file__',None)
            if file:
                location=Path(file).resolve()
                if not location.is_relative_to(ROOT):
                    raise AssertionError('External project dependency: '+str(location))
                modules[name]=str(location.relative_to(ROOT))
    report=dict(model='SAGE-CD',standalone_imports=True,modules=modules,
                trusted_checkpoint_count=len(manifest['checkpoints']),
                local_weight_count=len(records),
                external_weight_count=sum('external_file' in x for x in manifest['checkpoints']),
                full_validation=not a.load_only,runs=records,
                execution=execution_identity(device,False),training_performed=False,
                test_evaluation_performed=False)
    save_json(a.output,report)
    print('Release verification passed: '+a.output,flush=True)
    return report

if __name__=='__main__':
    main()
