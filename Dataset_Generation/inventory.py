"""Read-only DICOM inventory; identifiers stay in a local traceability file."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import pydicom


def inspect_patient(folder, patient):
    ct = defaultdict(list)
    structs = []
    modalities = Counter()
    unreadable = []
    for path in sorted(folder.rglob('*')):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            unreadable.append(path.relative_to(folder).as_posix())
            continue
        modality = str(getattr(ds, 'Modality', 'UNKNOWN'))
        modalities[modality] += 1
        if modality == 'CT':
            ct[str(ds.SeriesInstanceUID)].append((path, ds))
        elif modality == 'RTSTRUCT':
            structs.append((path, ds))
    entry = {'patient': patient, 'modalities': dict(modalities), 'ct_series': len(ct),
             'ct_slices': sum(map(len, ct.values())), 'rtstructs': len(structs),
             'non_dicom_files': len(unreadable), 'roi_names': [], 'contour_types': {},
             'missing_contour_references': 0, 'spacing_mm': []}
    uids = {str(d.SOPInstanceUID) for series in ct.values() for _, d in series}
    types = Counter()
    for _, rt in structs:
        entry['roi_names'].extend(str(r.ROIName) for r in getattr(rt, 'StructureSetROISequence', []))
        for r in getattr(rt, 'ROIContourSequence', []):
            for c in getattr(r, 'ContourSequence', []):
                types[str(c.ContourGeometricType)] += 1
                for ref in getattr(c, 'ContourImageSequence', []):
                    entry['missing_contour_references'] += str(ref.ReferencedSOPInstanceUID) not in uids
    entry['contour_types'] = dict(types)
    return entry, ct, structs


def inventory(root, report):
    rows = []
    trace = {}
    for i, folder in enumerate(sorted(p for p in root.iterdir() if p.is_dir()), 1):
        patient = f'P{i:03d}'
        entry, _, _ = inspect_patient(folder, patient)
        rows.append(entry)
        trace[patient] = folder.relative_to(root).as_posix()
    report.mkdir(parents=True, exist_ok=True)
    (report/'inventory.json').write_text(json.dumps(rows, indent=2))
    (report/'traceability_private.json').write_text(json.dumps(trace, indent=2))
    (report/'traceability_private.json').chmod(0o600)
    return rows, trace

