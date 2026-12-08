import hashlib,json
from pathlib import Path
import numpy as np
import pydicom
from .inventory import inspect_patient
from .geometry import GeometryError,select_series,validate_series
from .masks import build_masks
from .sampling import sample_indices
from .ct_duplicates import collapse_ct_copies

def write_json(path, value):
    from Functions.common import write
    write(path,value)


def process(folder, patient, output, channels, config):
    entry,ct,structs=inspect_patient(folder,patient)
    result={'patient':patient,'status':'excluded','reason':'','ct_slices':entry['ct_slices'],
            'ct_series':entry['ct_series'],'roi_names':entry['roi_names'],'samples_2d':0,'samples_2_5d':0}
    if not ct or not structs:
        result['reason']='no CT' if not ct else 'no RTSTRUCT'
        return result
    if len(structs)!=1:
        result['reason']='multiple RTSTRUCTs require annotation selection'
        return result
    rt_path,rt=structs[0]
    try:
        series,items=select_series(ct,rt)
        guard=config.get('patient_identity_guards',{}).get(patient)
        if guard:
            actual={'rtstruct_sha256':hashlib.sha256(rt_path.read_bytes()).hexdigest(),
                    'series_uid_sha256':hashlib.sha256(series.encode()).hexdigest(),
                    'frame_uid_sha256':hashlib.sha256(str(items[0][1].FrameOfReferenceUID).encode()).hexdigest()}
            if actual!=guard:raise GeometryError('patient/acquisition identity guard differs from reviewed source')
        items,duplicate_audit=collapse_ct_copies(items,config.get('ct_duplicate_policy','reject'))
        result['byte_identical_CT_copies_collapsed']=sum(a['copies_collapsed'] for a in duplicate_audit)
        items,geometry=validate_series(items,config['spacing_tolerance_mm'])
        slices=[d for _,d in items]
        audit=[]
        masks,quality,points=build_masks(rt,slices,channels,config|{'_patient':patient,'other_series_uids':[str(d.SOPInstanceUID) for key,items_other in ct.items() if key!=series for _,d in items_other]},audit)
        for a in audit: a['patient']=patient
        private_dir=output/'audit_private'; private_dir.mkdir(exist_ok=True); private_dir.chmod(0o700)
        write_json(private_dir/f'{patient}_CT_duplicates.json',duplicate_audit)
        (private_dir/f'{patient}_CT_duplicates.json').chmod(0o600)
        write_json(private_dir/f'{patient}_contours.json',audit)
        (private_dir/f'{patient}_contours.json').chmod(0o600)
        result['association_counts']={method:sum(a['method']==method and a['selected'] for a in audit) for method in ['uid','geometry','unresolved']}
        centers,contexts,rejected=sample_indices(masks,quality,channels,geometry,config)
        result.update(geometry=geometry,quality=quality,point_annotations=points,
                      selected_ct_slices=len(items),samples_2d=len(centers),samples_2_5d=len(contexts),
                      rejected_contexts=rejected)
        if not centers:
            result['reason']='no positive reliable ROI of interest'
            return result
        volume=np.empty(tuple(geometry['shape']),np.float32)
        for z,(path,header) in enumerate(items):
            ds=pydicom.dcmread(path)
            if not hasattr(ds,'RescaleSlope') or not hasattr(ds,'RescaleIntercept'):
                raise GeometryError('missing HU rescale parameters')
            if getattr(ds,'RescaleType','HU')!='HU' or hasattr(ds,'ModalityLUTSequence'):
                raise GeometryError('unsupported CT intensity transform')
            slope=float(ds.RescaleSlope); intercept=float(ds.RescaleIntercept)
            if not np.isfinite([slope,intercept]).all() or slope==0:
                raise GeometryError('invalid HU rescale parameters')
            volume[z]=ds.pixel_array.astype(np.float32)*slope+intercept
        if not np.isfinite(volume).all():
            raise GeometryError('nonfinite HU')
        destination=output/'patients'/patient
        destination.mkdir(parents=True,exist_ok=False)
        np.save(destination/'ct.npy',volume)
        np.save(destination/'masks.npy',masks)
        loss_valid=[q['reliable'] for q in quality]
        slice_valid=[[q['slice_loss_valid'][z] for q in quality] for z in range(len(items))]
        slice_states=[[q['slice_states'][z] for q in quality] for z in range(len(items))]
        context_details={str(z):{'central_index':z,'left_index':ns[0],'right_index':ns[-1],
             'central_sop_uid':str(slices[z].SOPInstanceUID),
             'left_sop_uid':str(slices[ns[0]].SOPInstanceUID),'right_sop_uid':str(slices[ns[-1]].SOPInstanceUID),
             'left_offset_mm':geometry['positions_mm'][ns[0]]-geometry['positions_mm'][z],
             'right_offset_mm':geometry['positions_mm'][ns[-1]]-geometry['positions_mm'][z],
             'reason':'accepted nearest compatible physical neighbors'} for z,ns in contexts.items()}
        write_json(private_dir/f'{patient}_contexts.json',context_details)
        (private_dir/f'{patient}_contexts.json').chmod(0o600)
        meta={'patient':patient,'channels':channels,'geometry':geometry,'quality':quality,
              'point_annotations':points,'loss_valid':loss_valid,'slice_loss_valid':slice_valid,'slice_channel_states':slice_states,
              'context_details':{z:{k:v for k,v in d.items() if 'uid' not in k} for z,d in context_details.items()},
              'context_order':'increasing dot(ImagePositionPatient, cross(IOP[:3],IOP[3:])); not necessarily anatomical inferior-superior',
              'hu_range':[float(volume.min()),float(volume.max())],
              'rescale_per_slice':[[float(d.RescaleSlope),float(d.RescaleIntercept)] for _,d in items],
              'central_indices':centers,'contexts':contexts,'rejected_contexts':rejected,
              'config_version':config['version'],'visual_review':'pending',
              'slice_review_status':[[q.get('slice_review_status',['requires_review']*len(items))[z] for q in quality] for z in range(len(items))],
              'review_policy':config.get('review_policy','automatic geometry checks; human review pending')}
        write_json(destination/'metadata.json',meta)
        # Explicit local, restricted traceability; no UIDs in public reports or figures.
        source={'patient':patient,'source_folder':folder.name,'rtstruct_file':rt_path.name,
                'rtstruct_sha256':hashlib.sha256(rt_path.read_bytes()).hexdigest(),
                'series_uid':series,'frame_uid':str(slices[0].FrameOfReferenceUID),
                'ct_files':[{'file':p.relative_to(folder).as_posix(),'sop_uid':str(d.SOPInstanceUID),
                             'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p,d in items]}
        write_json(destination/'source_private.json',source)
        (destination/'source_private.json').chmod(0o600)
        warnings=any(q['available'] and not q['reliable'] for q in quality) or bool(geometry['abnormal_edges'])
        result['review_status']='research_reviewed' if any(q.get('review_status')=='research_reviewed' for q in quality) else 'requires_review' if warnings else 'automatically_verified'
        result.update(status='warning' if warnings else 'validated',reason='',hu_range=meta['hu_range'],
                      centers=centers,contexts=contexts,loss_valid=loss_valid)
        return result
    except (GeometryError,AttributeError,KeyError,ValueError,NotImplementedError) as exc:
        result['samples_2d']=0; result['samples_2_5d']=0
        result['reason']=str(exc) if isinstance(exc,GeometryError) else 'invalid or unsupported DICOM; see error category'
        result['error_category']=type(exc).__name__
        return result

