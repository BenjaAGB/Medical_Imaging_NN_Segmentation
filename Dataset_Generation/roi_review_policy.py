"""Explicit global authorizations and patient-scoped spelling corrections."""
GLOBAL_ALIASES={'BULBO PENEANO':'BULBO','BULO':'BULBO','vs':'VS','RECTIO':'RECTO'}
SCOPED_ALIASES={
 'P068':{'vejiga':'VEJIGA','recto':'RECTO','bulbo':'BULBO','femur der':'FEMUR DER','femur izq':'FEMUR IZQ'},
 'P098':{'Vejiga':'VEJIGA','Recto':'RECTO','Bulbo':'BULBO','Femur der':'FEMUR DER','Femur izq':'FEMUR IZQ','Vesiculas Seminales':'VS'},
 'P088':{'FERMUR DER':'FEMUR DER'},
}

def roi_mapping(config,patient=None):
    mapping=dict(config.get('roi_mapping',{}))
    mapping.update(config.get('roi_mapping_by_patient',{}).get(patient or config.get('_patient'),{}))
    return mapping


def contour_signature(contours):
    import hashlib,json
    records=[{'type':str(c.ContourGeometricType),'data':list(map(float,c.ContourData)),
              'refs':sorted(str(r.ReferencedSOPInstanceUID) for r in getattr(c,'ContourImageSequence',[]))} for c in contours]
    records=sorted(records,key=lambda x:json.dumps(x,sort_keys=True))
    return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def nested_approval(config,name,index,slice_ds,contours):
    import hashlib
    patient=config.get('_patient')
    entries=[x for x in config.get('nested_contour_approvals',[]) if x['patient']==patient and x['roi']==name and x['slice_index']==index]
    if not entries:return None
    if len(entries)!=1:raise ValueError('Conflicting nested contour approvals')
    approval=entries[0]
    if approval['method']!='union' or approval['review_status']!='research_reviewed':raise ValueError('Unsupported/unapproved nested interpretation')
    if approval['sop_uid_sha256']!=hashlib.sha256(str(slice_ds.SOPInstanceUID).encode()).hexdigest() or approval['contour_signature_sha256']!=contour_signature(contours):
        raise ValueError('Nested approval does not match the source slice/contours')
    return approval
