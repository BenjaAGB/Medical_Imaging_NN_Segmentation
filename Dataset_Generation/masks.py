"""ROI masks and conservative, explicitly localized channel/slice completeness."""
from collections import defaultdict, Counter
import numpy as np
from .rasterization import contour_points_to_mask
from .geometry import GeometryError, resolve_contour
from .roi_review_policy import roi_mapping,nested_approval


def build_masks(rt, slices, channels, config, audit_log=None):
    """Preserve verified positives; never promote an unresolved label to background.

    Geometric recovery remains quarantined pending visual review. A failed contour
    poisons all physically possible planes and its existing explicit references.
    If its location cannot be bounded (malformed points/frame), poison the channel.
    Negative slices are verified only for an entirely complete annotation channel.
    """
    config=config|{'roi_mapping':roi_mapping(config)}
    masks=np.zeros((len(channels),len(slices),int(slices[0].Rows),int(slices[0].Columns)),np.uint8)
    quality=[{'status':'absent','present':False,'available':False,'reliable':False,'contours':0,
              'valid_contours':0,'issues':[],'max_plane_residual_mm':0.,
              'slice_loss_valid':[False]*len(slices),'slice_states':['absent']*len(slices)} for _ in channels]
    audit_log=[] if audit_log is None else audit_log
    roi_by_num={int(r.ROINumber):r for r in rt.StructureSetROISequence}
    if len(roi_by_num)!=len(rt.StructureSetROISequence): raise GeometryError('duplicate ROI number')
    contours=defaultdict(list)
    for rc in getattr(rt,'ROIContourSequence',[]):
        n=int(rc.ReferencedROINumber)
        if n not in roi_by_num: raise GeometryError('contour references unknown ROI number')
        contours[n].extend(getattr(rc,'ContourSequence',[]))
    name_counts=Counter(config['roi_mapping'].get(str(r.ROIName),str(r.ROIName)) for r in roi_by_num.values())
    points=[]
    for number,roi in roi_by_num.items():
        name=config['roi_mapping'].get(str(roi.ROIName),str(roi.ROIName))
        cs=contours[number]; types={str(c.ContourGeometricType) for c in cs}
        if types=={'POINT'}:
            points.append({'roi':name,'count':len(cs),'status':'point_annotation_not_area_mask'})
        logs=[]
        for ci,c in enumerate(cs):
            a=resolve_contour(c,slices,getattr(roi,'ReferencedFrameOfReferenceUID',''),config['plane_tolerance_mm'])
            if any(uid in config.get('other_series_uids',[]) for uid in a['reference_uids']):
                a.update(method='unresolved',result='excluded',reason='explicit reference belongs to another CT series')
            a.update(roi=name,source_roi=str(roi.ROIName),roi_number=number,contour_index=ci,selected=name in channels)
            if name not in channels: a['result']='excluded_roi'
            logs.append(a); audit_log.append(a)
        if name not in channels or types=={'POINT'}: continue
        k=channels.index(name); q=quality[k]
        q.update(present=True,available=True,contours=len(cs))
        blocked=set(); global_unknown=False; planes=defaultdict(list); source_planes=defaultdict(list); exact_closed_planar={}
        if name_counts[name]>1:
            q['issues'].append('multiple ROIs map to same channel; merge not authorized'); global_unknown=True
        if not cs:
            q['issues'].append('ROI present without contours'); global_unknown=True
        if types-{'CLOSED_PLANAR','CLOSEDPLANAR_XOR'} or len(types)>1:
            q['issues'].append('unsupported or mixed contour types'); global_unknown=True
        for c,a in zip(cs,logs):
            z=a['index']
            usable=a['method']=='uid' and a['result']=='matched' and not global_unknown
            if not usable:
                reason=a['reason'] if a['method']!='geometry' else 'geometry recovery pending visual review'
                q['issues'].append(reason)
                blocked.update(a['candidate_indices'])
                blocked.update(i for i,d in enumerate(slices) if str(d.SOPInstanceUID) in a['reference_uids'])
                if a['plane_distance_mm'] is None or 'frame' in reason or 'malformed' in reason or 'invalid contour' in reason:
                    global_unknown=True
                a['result']='pending_review' if a['method']=='geometry' else 'excluded'
                continue
            plane=contour_points_to_mask(np.asarray(c.ContourData,float).reshape(-1,3),slices[z])
            if not plane.any():
                blocked.add(z); q['issues'].append('contour rasterizes to zero pixels'); a.update(result='excluded',reason='zero pixels'); continue
            source_planes[z].append(c)
            # Exact source-coordinate duplicates in CLOSED_PLANAR are idempotent
            # under union. Do not confuse them with distinct nested boundaries.
            # Never deduplicate XOR contours: their parity is semantically relevant.
            duplicate_key=(z,tuple(map(float,c.ContourData)))
            if types=={'CLOSED_PLANAR'} and duplicate_key in exact_closed_planar:
                a.update(result='accepted',reason='exact duplicate CLOSED_PLANAR; idempotent union',
                         duplicate_of_contour_index=exact_closed_planar[duplicate_key])
                q['valid_contours']+=1
                q['duplicate_contours']=q.get('duplicate_contours',0)+1
                continue
            exact_closed_planar[duplicate_key]=a['contour_index']
            planes[z].append(plane); q['valid_contours']+=1
            q['max_plane_residual_mm']=max(q['max_plane_residual_mm'],a['plane_distance_mm'])
            a['result']='accepted'
        for z,polygons in planes.items():
            if types=={'CLOSEDPLANAR_XOR'}:
                for plane in polygons: masks[k,z]^=plane
            else:
                nested=False
                for i,a in enumerate(polygons):
                    for b in polygons[:i]:
                        if np.any(a&b) and (np.all(a<=b) or np.all(b<=a)):
                            nested=True
                if nested:
                    approval=nested_approval(config,name,z,slices[z],source_planes[z])
                    if approval:
                        q.setdefault('nested_research_reviews',[]).append(approval)
                    else:
                        blocked.add(z); q['issues'].append('nested CLOSED_PLANAR polygons: hole semantics require review')
                for plane in polygons: masks[k,z]|=plane
        if global_unknown: blocked.update(range(len(slices)))
        for z in blocked: masks[k,z]=0
        complete=not q['issues'] and bool(masks[k].any())
        valid=[complete or (z in planes and z not in blocked and bool(masks[k,z].any())) for z in range(len(slices))]
        q['slice_loss_valid']=valid
        q['slice_states']=['positive' if valid[z] and masks[k,z].any() else 'negative_verified' if valid[z]
                           else 'incomplete' if z in blocked else 'unknown' for z in range(len(slices))]
        q['issues']=sorted(set(q['issues'])); q['reliable']=complete
        q['status']='validated' if complete else 'incomplete_unverifiable'
        q['positive_slices']=np.flatnonzero(masks[k].any(axis=(1,2))).tolist(); q['voxels']=int(masks[k].sum())
    for k,name in enumerate(channels):
        q=quality[k]
        q['source_roi_names']=[str(r.ROIName) for r in roi_by_num.values()
            if config['roi_mapping'].get(str(r.ROIName),str(r.ROIName))==name]
        q['review_status']='automatically_verified' if q['reliable'] else 'requires_review' if q['available'] else 'excluded'
        q['slice_review_status']=['automatically_verified' if v else 'requires_review' if q['available'] else 'excluded' for v in q['slice_loss_valid']]
        q['rasterization_method']='CLOSEDPLANAR_XOR' if any('XOR' in str(c.ContourGeometricType) for n,r in roi_by_num.items() if config['roi_mapping'].get(str(r.ROIName),str(r.ROIName))==name for c in contours[n]) else 'CLOSED_PLANAR_union_with_ambiguous_nested_planes_excluded'
        reviewed=config.get('research_roi_review',{}).get(config.get('_patient'),{}).get(name)
        if reviewed:
            q['research_review_evidence']=reviewed
            q['review_status']='research_reviewed' if q['reliable'] else q['review_status']
            q['slice_review_status']=['research_reviewed' if v else state for v,state in zip(q['slice_loss_valid'],q['slice_review_status'])]
        if q.get('nested_research_reviews'):
            q['review_status']='research_reviewed' if q['reliable'] else q['review_status']
            q['slice_review_status']=['research_reviewed' if v else state for v,state in zip(q['slice_loss_valid'],q['slice_review_status'])]
            q['rasterization_method']='CLOSED_PLANAR_union_with_explicit_source_sealed_research_approval'
    return masks,quality,points
