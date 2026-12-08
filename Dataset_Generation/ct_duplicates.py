"""Optional, auditable removal of byte-identical copies of the same CT object."""
import hashlib
from collections import defaultdict
from .geometry import GeometryError


def collapse_ct_copies(items, policy='reject'):
    if policy not in ['reject','collapse_byte_identical']:raise ValueError('Unknown CT duplicate policy')
    if policy=='reject':return items,[]
    groups=defaultdict(list)
    for path,ds in items:groups[str(ds.SOPInstanceUID)].append((path,ds))
    chosen=[];audit=[]
    for uid,group in groups.items():
        group=sorted(group,key=lambda item:str(item[0]))
        if len(group)>1:
            digests=[hashlib.sha256(path.read_bytes()).hexdigest() for path,_ in group]
            if len(set(digests))!=1:raise GeometryError('conflicting duplicate CT SOP UID; files are not byte-identical')
            audit.append({'sop_uid':uid,'kept_file':str(group[0][0]),'copy_files':[str(p) for p,_ in group[1:]],'sha256':digests[0],'copies_collapsed':len(group)-1,'reason':'same SOP object; byte-identical copies only; no original modified'})
        chosen.append(group[0])
    return chosen,audit
