import csv,hashlib,json
from pathlib import Path
import numpy as np
import pydicom
from skimage.draw import polygon
from .dataset import load_sample
from .independent_affine import source_affines,candidates as affine_candidates

def verify(output, input_root=None):
    output=Path(output)
    splits=json.loads((output/'splits.json').read_text())
    groups=[set(ps) for ps in splits.values()]
    assert not any(groups[i]&groups[j] for i in range(len(groups)) for j in range(i)),'patient leakage'
    info=json.loads((output/'dataset_info.json').read_text())
    assert set.union(*groups)=={p.name for p in (output/'patients').iterdir()},'partition does not match saved patients'
    split_for={p:s for s,ps in splits.items() for p in ps}
    cache={}; checked_hu=0; checked_hashes=0; checked_samples={}; checked_contours=0
    for p in split_for:
        folder=output/'patients'/p
        ct=np.load(folder/'ct.npy',mmap_mode='r'); masks=np.load(folder/'masks.npy',mmap_mode='r')
        meta=json.loads((folder/'metadata.json').read_text())
        assert ct.dtype==np.float32 and masks.dtype==np.uint8
        assert list(ct.shape)==meta['geometry']['shape']
        assert masks.shape==(len(info['channels']),*ct.shape)
        assert meta['channels']==info['channels']
        assert np.isfinite(ct).all() and np.isin(masks,[0,1]).all()
        valid=np.asarray(meta['loss_valid'],bool)
        slice_valid=np.asarray(meta.get('slice_loss_valid',[meta['loss_valid']]*len(ct)),bool).T
        assert not masks[~slice_valid].any(),'unknown channel/slice has stored positive pixels'
        for k,q in enumerate(meta['quality']):
            assert q['reliable']==bool(valid[k])
            assert q.get('positive_slices',[])==np.flatnonzero(masks[k].any(axis=(1,2))).tolist()
        cache[p]=(meta,ct,masks)
        if input_root:
            source=json.loads((folder/'source_private.json').read_text())
            root=Path(input_root)/source['source_folder']
            assert hashlib.sha256((root/source['rtstruct_file']).read_bytes()).hexdigest()==source['rtstruct_sha256']
            checked_hashes+=1
            original_slices=[]
            for z,s in enumerate(source['ct_files']):
                path=root/s['file']; assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256']
                checked_hashes+=1
                d=pydicom.dcmread(path)
                original_slices.append(d)
                expected=d.pixel_array.astype(np.float32)*float(d.RescaleSlope)+float(d.RescaleIntercept)
                np.testing.assert_array_equal(ct[z],expected)
                checked_hu+=1
            rt=pydicom.dcmread(root/source['rtstruct_file'])
            from .roi_review_policy import roi_mapping
            mapping=roi_mapping(info['config'],p)
            names={int(r.ROINumber):mapping.get(str(r.ROIName),str(r.ROIName))
                   for r in rt.StructureSetROISequence}
            by_uid={str(d.SOPInstanceUID):z for z,d in enumerate(original_slices)}
            audit_path=output/'audit_private'/f'{p}_contours.json'
            if audit_path.exists():
                audits=json.loads(audit_path.read_text())
                rois={int(r.ROINumber):r for r in rt.StructureSetROISequence}
                grouped={}
                for rc in rt.ROIContourSequence:
                    grouped.setdefault(int(rc.ReferencedROINumber),[]).extend(getattr(rc,'ContourSequence',[]))
                affines=source_affines(original_slices)
                for a in audits:
                    if a['method'] not in ['uid','geometry']: continue
                    c=grouped[a['roi_number']][a['contour_index']]
                    pts=np.asarray(c.ContourData,float).reshape(-1,3)
                    candidates=affine_candidates(pts,affines,info['config']['plane_tolerance_mm'])
                    assert candidates==[a['index']]
                    assert a['used_ct_uid']==str(original_slices[a['index']].SOPInstanceUID)
                    assert str(rois[a['roi_number']].ReferencedFrameOfReferenceUID)==str(original_slices[0].FrameOfReferenceUID)
                    if a['method']=='geometry':
                        assert a['result'] in ['pending_review','excluded_roi']
                        if a['selected']:
                            kk=info['channels'].index(a['roi'])
                            assert not slice_valid[kk,a['index']], 'geometric recovery unexpectedly used as label'

            for rc in rt.ROIContourSequence:
                name=names[int(rc.ReferencedROINumber)]
                if name not in info['channels']: continue
                k=info['channels'].index(name)
                if not slice_valid[k].any(): continue
                rebuilt=np.zeros(ct.shape,np.uint8)
                for contour in rc.ContourSequence:
                    refs=list(getattr(contour,'ContourImageSequence',[]))
                    if len(refs)!=1 or str(refs[0].ReferencedSOPInstanceUID) not in by_uid: continue
                    z=by_uid[str(refs[0].ReferencedSOPInstanceUID)]
                    if not slice_valid[k,z]: continue
                    ds=original_slices[z]
                    iop=np.asarray(ds.ImageOrientationPatient,float)
                    # Solve affine physical coordinates independently of production dot products.
                    basis=np.column_stack((iop[:3]*float(ds.PixelSpacing[1]),
                                           iop[3:]*float(ds.PixelSpacing[0]),np.cross(iop[:3],iop[3:])))
                    points=np.asarray(contour.ContourData,float).reshape(-1,3)
                    pixels=np.linalg.solve(basis,(points-np.asarray(ds.ImagePositionPatient,float)).T).T
                    assert np.max(np.abs(pixels[:,2]))<=info['config']['plane_tolerance_mm']
                    rr,cc=polygon(pixels[:,1],pixels[:,0],shape=ct.shape[-2:])
                    plane=np.zeros(ct.shape[-2:],np.uint8); plane[rr,cc]=1
                    if str(contour.ContourGeometricType)=='CLOSEDPLANAR_XOR': rebuilt[z]^=plane
                    else: rebuilt[z]|=plane
                    checked_contours+=1
                np.testing.assert_array_equal(rebuilt,masks[k],err_msg=f'mask geometry mismatch {p} channel {k}')
    for mode,name in [('2d','samples_2d.csv'),('2_5d','samples_2_5d.csv')]:
        count=0; identities=set()
        with (output/name).open() as f:
            for row in csv.DictReader(f):
                p=row['patient']; z=int(row['central_index']); meta,ct,masks=cache[p]
                assert row['split']==split_for[p]
                for key in ['ct_path','masks_path','metadata_path']: assert (output/row[key]).is_file()
                assert (p,z) not in identities; identities.add((p,z))
                neighbors=json.loads(row['neighbor_indices']); valid=json.loads(row['loss_valid'])
                assert valid==meta.get('slice_loss_valid',[meta['loss_valid']]*len(ct))[z]
                assert json.loads(row['channel_states'])==meta['slice_channel_states'][z]
                selected=[k for k,c in enumerate(info['channels']) if valid[k] and c not in info['config']['exclude_selection_rois']
                          and (info['config']['selected_rois'] is None or c in info['config']['selected_rois'])]
                assert masks[selected,z].any(),'central sample has no valid ROI of interest'
                image,target,loss_valid=load_sample(output,row,mode)
                assert target.shape==masks[:,z].shape
                np.testing.assert_array_equal(target,masks[:,z])
                assert image.shape[0]==(1 if mode=='2d' else info['config']['context_slices'])
                if mode=='2d': assert neighbors==[z]
                else:
                    assert len(neighbors)==3 and neighbors[1]==z and len(set(neighbors))==3
                    assert min(neighbors)>=0 and max(neighbors)<len(ct)
                    positions=np.asarray(meta['geometry']['positions_mm'])
                    left=positions[z]-positions[neighbors[0]]; right=positions[neighbors[-1]]-positions[z]
                    assert 0<left<=info['config'].get('max_neighbor_distance_mm',5.0)
                    assert 0<right<=info['config'].get('max_neighbor_distance_mm',5.0)
                    assert not np.any((positions<positions[z])&(positions>positions[neighbors[0]]))
                    assert not np.any((positions>positions[z])&(positions<positions[neighbors[-1]]))
                    assert np.isclose(float(row['left_offset_mm']),-left)
                    assert np.isclose(float(row['right_offset_mm']),right)
                    np.testing.assert_array_equal(image,ct[neighbors])
                count+=1
        checked_samples[mode]=count
    assert checked_samples['2d']==info['samples_2d'] and checked_samples['2_5d']==info['samples_2_5d']
    result={'status':'passed','patients':len(cache),'samples_checked':checked_samples,
            'HU_slices_compared_to_original':checked_hu,'original_hashes_checked':checked_hashes,
            'contours_independently_rasterized':checked_contours,
            'checks':['shapes','dtypes','binary_masks','finite_HU','patient_disjoint_partitions',
            'index_files_exist','central_positive_ROI','unknown_channel_loss_disabled','sample_loader',
            'physical_context_separation','channel_states','original_hashes','exact_HU_transform',
            'independent_affine_contour_rasterization'],
            'human_visual_review':'pending','clinical_validation':'not_performed'}
    (output/'validation.json').write_text(json.dumps(result,indent=2))
    # Report writes are owned by the public validation wrapper.
    print(json.dumps(result,indent=2))
    return result

