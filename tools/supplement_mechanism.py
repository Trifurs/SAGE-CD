"""Export actual full-model mechanism maps without fitting or plotting.

The exporter uses the original coupled SAGE-CD forward path. Ground truth is
used only to freeze case selection by rank quantiles and to describe reporting
support; it is never passed to the model. Graph operations remain unmasked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from models import SAGECD, SAGECDStudy, PRIOR_CENTER
from models.components import (EDGE_OFFSETS, edge_endpoints, scatter_endpoints,
                               graph_degree, graph_message, local_common_decomposition)
from models.sage_cd import local_rbf_prior_basis
from utils import resolve_device, save_json, seed_everything
from utils.checkpoint import load_checkpoint, load_model_weights, canonical_architecture
from utils.engine import inference_config, validate_checkpoint, make_model, make_dataset
from utils.optim import configure_runtime
from utils.paths import DEFAULT_DATA_ROOT
from predict import atomic_output_directory

EDGE_NAMES = ('horizontal', 'vertical', 'diagonal_down_right', 'diagonal_down_left')
ROUTE_NAMES = ('unary', 'precision') + tuple(name + '_edge' for name in EDGE_NAMES)


def digest_json(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def select_cases(dataset):
    """Freeze three rank quantiles per event using only valid reference labels."""
    events = {}
    for row in dataset.rows:
        valid = dataset.read(row,'valid')[0].astype(bool)
        label = dataset.read(row,'label')[0]
        n = int(valid.sum())
        if not n:
            raise ValueError('A selection candidate has no valid observation domain')
        positive = int(np.count_nonzero((label==1)&valid))
        events.setdefault(row['event'],[]).append({
            'id':row['id'],'event':row['event'],'row':row['row'],'col':row['col'],
            'valid_pixels':n,'positive_valid_pixels':positive,'gt_fraction':positive/n})
    selected=[];counts={}
    for ei,event in enumerate(sorted(events),1):
        ordered=sorted(events[event],key=lambda item:(item['gt_fraction'],item['id']))
        if len(ordered)<3:
            raise ValueError('Three case quantiles require at least three patches per event')
        counts[event]=len(ordered)
        used=set()
        for q in (.25,.5,.75):
            requested_rank=int(np.rint(q*(len(ordered)-1)))
            rank=min((index for index in range(len(ordered)) if index not in used),
                     key=lambda index:(abs(index-requested_rank),index))
            used.add(rank)
            selected.append(dict(ordered[rank],case_id=f'E{ei:02d}_Q{int(q*100):02d}',
                                 rank_quantile=q,requested_zero_based_rank=requested_rank,
                                 zero_based_rank=rank,candidates_in_event=len(ordered)))
    if len({item['id'] for item in selected}) != len(selected):
        raise ValueError('Quantile selection produced duplicate patch IDs')
    registry={'schema_version':1,'split':dataset.split,
              'selection':'Sort all split patches within each event by valid-domain GT fraction, then sample ID; target round(q*(n-1)) for q=0.25,0.5,0.75, using the nearest unused rank (lower rank on ties) if necessary. No prediction-based selection.',
              'prediction_or_seed_used_for_selection':False,'candidate_count':len(dataset.rows),
              'event_candidate_counts':counts,'cases':selected}
    registry['digest']=digest_json(registry)
    return registry


def _numpy(tensor):
    value=tensor.detach().float().cpu().numpy()
    # This worker handles one patch at a time; retain all feature channels.
    return np.ascontiguousarray(value[0])


def _energy_density(state,unary,precision,weights):
    """Allocate each original undirected edge energy equally to its endpoints."""
    result=.5*precision*(state-unary).square()
    for weight,offset in zip(weights,EDGE_OFFSETS):
        first,second=edge_endpoints(state,offset)
        half_edge=.25*weight*(first-second).square()
        result=result+scatter_endpoints(half_edge,half_edge,offset)
    return result


def _trace_statistics(state,unary,precision,weights,valid):
    residual=precision*(state-unary)+graph_degree(weights)*state-graph_message(state,weights)
    energy=_energy_density(state,unary,precision,weights)
    support=valid.reshape(1,1,*valid.shape)
    selected=residual[support].double()
    return {'energy_valid_node_allocation':float(energy[support].double().sum().cpu()),
            'residual_l2_valid':float(selected.square().sum().sqrt().cpu()),
            'residual_rms_valid':float(selected.square().mean().sqrt().cpu()),
            'residual_linf_valid':float(selected.abs().max().cpu())}


def check_model(model):
    if (type(model) not in (SAGECD, SAGECDStudy) or model.core_modules != SAGECD.core_modules
            or any(module.training for module in model.modules())):
        raise ValueError('Mechanism export requires a full SAGE-CD in eval mode')
    if model.oagi.steps < 1 or model.oagi.steps != model.napm.steps or model.oagi.neighbors not in (4,8):
        raise ValueError('Mechanism export requires consistent positive graph steps and a 4- or 8-neighbor graph')


@torch.inference_mode()
def capture_mechanism(model,x,valid):
    """Capture the actual forward, reconstruct its recurrence, and verify parity.

    Return numeric maps plus descriptive metadata. No model weights, input
    masks or labels are altered. Neutral input verification is a separate
    same-weight intervention, not an independently retrained neutral result.
    """
    check_model(model)
    steps = model.oagi.steps
    neighbors = model.oagi.neighbors
    basis_count = model.napm.basis_count
    if (x.ndim!=4 or tuple(x.shape[:2])!=(1,13) or min(x.shape[-2:])<32
            or any(size%16 for size in x.shape[-2:])):
        raise ValueError('Expected one 13-channel full patch on a grid divisible by 16')
    valid=torch.as_tensor(valid,dtype=torch.bool,device=x.device)
    if tuple(valid.shape)!=tuple(x.shape[-2:]) or not valid.any():
        raise ValueError('Expected a nonempty aligned external valid mask')
    captured={};maps={};handles=[]

    def stage_hook(index):
        def hook(module,inputs,output):
            first,second=output.split(1,0)
            common=(first+second)*.5;difference=second-first
            correction=model.jdr.common_regression[index]
            innovation,aligned=local_common_decomposition(
                common.float(),difference.float(),F.softplus(correction.ridge_raw.float())+1e-4,
                correction.window)
            for name,field in [('common',common),('difference',difference),
                               ('aligned',aligned),('innovation',innovation)]:
                maps[f'jdr_s{index+1}_{name}_channel_mean']=_numpy(field.float().mean(1,keepdim=True))[0]
                maps[f'jdr_s{index+1}_{name}_channel_rms']=_numpy(field.float().square().mean(1,keepdim=True).sqrt())[0]
        return hook

    def save_output(name):
        def hook(module,inputs,output):
            captured[name]=output
        return hook

    def save_prior(module,inputs,output):
        captured['prior_inputs']=inputs;captured['prior_outputs']=output

    for index,stage in enumerate(model.jdr.encoder):
        handles.append(stage.register_forward_hook(stage_hook(index)))
    handles += [model.jdr.register_forward_hook(save_output('jdr_outputs')),
                model.oagi.key.register_forward_hook(save_output('key_coarse')),
                model.oagi.detail_key.register_forward_hook(save_output('key_detail')),
                model.napm.coefficients.register_forward_hook(save_output('coefficients_coarse')),
                model.napm.register_forward_hook(save_prior)]
    try:
        actual=model(x)
    finally:
        for handle in handles:handle.remove()
    unary,decoded,precision,weights,offset,present=captured['prior_inputs']
    original_base,original_correction=captured['prior_outputs']
    shape=unary.shape[-2:]
    key=F.interpolate(captured['key_coarse'],size=shape,mode='bilinear',align_corners=False)
    key=F.normalize(torch.cat((key,captured['key_detail']),1).float(),dim=1,eps=1e-4)
    coefficients=F.interpolate(captured['coefficients_coarse'],size=shape,mode='bilinear',align_corners=False).float()
    basis=local_rbf_prior_basis(offset,present,basis_count,model.napm.bandwidth)
    potentials=(coefficients.reshape(1,6,basis_count,*shape)*basis[:,None]).sum(2)/basis_count
    strength=2*model.napm.unary_strength_raw.float().sigmoid()
    du=strength*potentials[:,:1].tanh()
    da=.5*precision*potentials[:,1:2].tanh()
    dw=[]
    for index,(weight,edge) in enumerate(zip(weights,EDGE_OFFSETS)):
        first,second=edge_endpoints(potentials[:,index+2:index+3],edge)
        dw.append(.75*weight*((first+second)*.5).tanh())
    degree=graph_degree(weights);degree_shift=graph_degree(dw)
    denominator=precision+degree;denominator_shift=da+degree_shift
    shifted_precision=precision+da;shifted_weights=tuple(w+delta for w,delta in zip(weights,dw))
    state,difference=unary.float(),du
    base_iterates=[state];difference_iterates=[difference]
    for _ in range(steps):
        next_state=(precision*unary.float()+graph_message(state,weights))/denominator
        changed_numerator=(da*unary.float()+shifted_precision*du
                           +graph_message(state,dw)+graph_message(difference,shifted_weights))
        difference=(changed_numerator-denominator_shift*next_state)/(denominator+denominator_shift)
        state=next_state
        base_iterates.append(state);difference_iterates.append(difference)
    reconstructed=state+difference
    if not (torch.equal(state,original_base) and torch.equal(difference,original_correction)
            and torch.equal(reconstructed,actual)):
        raise AssertionError('Mechanism reconstruction differs from the original coupled forward')
    perturbed_iterates=[base+delta for base,delta in zip(base_iterates,difference_iterates)]
    optical_stats=[dict(step=index,**_trace_statistics(z,unary,precision,weights,valid))
                   for index,z in enumerate(base_iterates)]
    perturbed_stats=[dict(step=index,**_trace_statistics(z,unary+du,shifted_precision,shifted_weights,valid))
                     for index,z in enumerate(perturbed_iterates)]
    maps.update({
        'external_valid':valid.cpu().numpy().astype(np.uint8),
        'optical_presence_hint':_numpy(present)[0].astype(np.uint8),
        'relative_susceptibility':_numpy(x[:,12:13])[0],
        'graph_normalized_key_16':_numpy(key),'graph_precision':_numpy(precision)[0],
        f'lrbp_basis_{basis_count}':_numpy(basis),f'lrbp_coefficients_{6*basis_count}':_numpy(coefficients),
        'lrbp_potentials_6':_numpy(potentials),
        'lrbp_unary_shift':_numpy(du)[0],'lrbp_precision_shift':_numpy(da)[0],
        'unary':_numpy(unary)[0],'base':_numpy(state)[0],
        'prior_correction':_numpy(difference)[0],'output_logit':_numpy(actual)[0],
        f'base_iterates_0_{steps}':_numpy(torch.stack(base_iterates,1))[:,0],
        f'prior_difference_iterates_0_{steps}':_numpy(torch.stack(difference_iterates,1))[:,0],
        f'perturbed_iterates_0_{steps}':_numpy(torch.stack(perturbed_iterates,1))[:,0],
    })
    for name,weight,delta in zip(EDGE_NAMES,weights,dw):
        maps['graph_weight_'+name]=_numpy(weight)[0]
        maps['lrbp_edge_shift_'+name]=_numpy(delta)[0]
    # A second forward changes only the input P slot. Hooks above are removed,
    # so the actual observed maps remain those captured on the first forward.
    neutral=x.clone();neutral[:,12:13]=valid[None,None]*PRIOR_CENTER
    neutral_capture={}
    def neutral_hook(module,inputs,output):
        neutral_capture['base'],neutral_capture['correction']=output
    handle=model.napm.register_forward_hook(neutral_hook)
    try:
        neutral_output=model(neutral)
    finally:
        handle.remove()
    if (neutral_capture['correction'].count_nonzero() or
            not torch.equal(neutral_capture['base'],original_base) or
            not torch.equal(neutral_output,original_base)):
        raise AssertionError('Same-weight neutral input failed exact zero-correction verification')
    meta={
        'original_forward_exact_parity':True,'forward_max_abs_difference':0.0,
        'neutral_correction_exact_zero':True,'neutral_optical_base_exact_parity':True,
        'neutral_intervention':'Same weights and optical inputs, P=c0 on the external valid domain and zero outside; not an independently retrained neutral endpoint.',
        'external_valid_pixels':int(valid.sum().cpu()),
        'graph_steps':steps,'graph_neighbors':neighbors,
        'graph_offsets':{name:list(edge) for name,edge in zip(EDGE_NAMES,EDGE_OFFSETS)},
        'active_edge_families':list(EDGE_NAMES[:neighbors//2]),
        'lrbp_route_order':list(ROUTE_NAMES),'lrbp_basis_count':basis_count,'lrbp_bandwidth':model.napm.bandwidth,
        'lrbp_coefficient_route_layout':f'{6*basis_count} channels reshape as [6 routes,{basis_count} bases,H,W]',
        'jdr_summary_definitions':{
            'common':'(F_after+F_before)/2, signed learned feature units',
            'difference':'F_after-F_before, signed learned feature units',
            'aligned':'Local common-aligned component n; not labelled illumination or nuisance',
            'innovation':'difference-aligned, signed learned feature units; not pure landslide evidence',
            'channel_mean':'Mean over channels at each feature-grid location; retains sign',
            'channel_rms':'sqrt(mean(channel values squared)); nonnegative, does not retain sign'},
        'graph_math_domain':'Original full graph, including all nodes and edges; external valid does not remove or reweight graph edges.',
        'trace_reporting_domain':'Residual norms and energy summaries use only external-valid node locations. Each original edge energy is allocated equally to its endpoints; valid-node allocation is not the energy of a masked graph.',
        'optical_trace':optical_stats,'perturbed_trace':perturbed_stats,
        'trace_interpretation':f'{steps+1} actual states (initialization plus {steps} finite updates); no exact-solve, convergence or per-step monotonic-energy claim.',
        'maps':{name:{'shape':list(value.shape),'dtype':str(value.dtype)} for name,value in maps.items()},
    }
    return maps,meta


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--data-root',default=str(DEFAULT_DATA_ROOT))
    parser.add_argument('--split',choices=['train','val','test'],default='test')
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--trust-manifest',help='Independently audited manifest for legacy weights; never register an untrusted pickle')
    args=parser.parse_args(argv)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    checkpoint=load_checkpoint(args.checkpoint,trust_manifest=args.trust_manifest)
    architecture=canonical_architecture(checkpoint['architecture'])
    if architecture['name']!='sage_cd' or architecture['in_channels']!=13:
        raise ValueError('Mechanism export requires the full 13-channel SAGE-CD architecture')
    if (checkpoint.get('incomplete_smoke') or checkpoint.get('selection_run',{}).get('status')!='complete'
            or checkpoint['epoch']!=checkpoint['selection_run'].get('best_epoch')):
        raise ValueError('Use a completed validation-selected best checkpoint')
    config=inference_config(checkpoint)
    config['data']['root']=str(Path(args.data_root).expanduser().resolve())
    if config['data'].get('susceptibility_exposure')!='observed':
        raise ValueError('Mechanism case export expects the observed main-model exposure')
    device=resolve_device(args.device);config['training']['device']=str(device)
    seed_everything(config['training']['seed']);configure_runtime(config,device)
    validate_checkpoint(checkpoint,config)
    model=load_model_weights(make_model(config,device),checkpoint).eval()
    check_model(model)
    dataset=make_dataset(config,args.split)
    registry=select_cases(dataset)
    indices={row['id']:index for index,row in enumerate(dataset.rows)}
    output=Path(args.output).expanduser().resolve()
    records=[]
    with atomic_output_directory(output) as staging:
        save_json(staging/'case_registry.json',registry)
        for case in registry['cases']:
            sample=dataset[indices[case['id']]]
            x=sample['image'].unsqueeze(0).to(device)
            maps,meta=capture_mechanism(model,x,sample['valid'])
            # Reference is exported for downstream alignment, never as an input.
            maps['reference_label']=sample['label'].cpu().numpy().astype(np.int16)
            meta['maps']['reference_label']={'shape':list(maps['reference_label'].shape),
                                            'dtype':str(maps['reference_label'].dtype)}
            path=staging/(case['case_id']+'.npz')
            np.savez_compressed(path,**maps)
            meta.update(case=case,checkpoint_sha256=checkpoint['_checkpoint_sha256'],
                        seed=config['training']['seed'],registry_digest=registry['digest'],
                        npz=path.name,npz_sha256=file_sha(path))
            save_json(staging/(case['case_id']+'.json'),meta)
            records.append({'case_id':case['case_id'],'sample_id':case['id'],
                            'npz':path.name,'sha256':meta['npz_sha256'],
                            'original_forward_exact_parity':True,'neutral_correction_exact_zero':True})
            print(f"seed{config['training']['seed']} {case['case_id']} {case['id']}: exact forward / neutral checks passed",flush=True)
        source_files=['tools/supplement_mechanism.py','models/components.py','models/sage_cd.py','models/ablations.py',
                      'datasets/landslide_dataset.py','utils/checkpoint.py','utils/engine.py']
        report={'schema_version':1,'kind':'actual_full_sage_cd_mechanism_maps','status':'complete',
                'checkpoint_sha256':checkpoint['_checkpoint_sha256'],
                'checkpoint_format':checkpoint['_checkpoint_format'],'architecture':architecture,
                'graph_steps':model.oagi.steps,'graph_neighbors':model.oagi.neighbors,
                'selected_epoch':checkpoint['epoch'],'seed':config['training']['seed'],'split':args.split,
                'registry_digest':registry['digest'],'case_count':len(records),'cases':records,
                'source_sha256':{name:file_sha(PROJECT_ROOT/name) for name in source_files},
                'inference_backend':'original_coupled','device':str(device),'forward_dtype':'float32',
                'tf32_allowed':bool(config['training'].get('performance',{}).get('tf32',False)),
                'training_performed':False,'plotting_performed':False,
                'experimental_metric_ranking_or_threshold_selection':False,
                'prediction_based_case_selection':False,'graph_masked':False}
        save_json(staging/'manifest.json',report)
    return report


if __name__=='__main__':
    main()
