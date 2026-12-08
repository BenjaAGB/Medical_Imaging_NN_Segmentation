"""DICOM physical geometry checks; never repair or interpolate original grids."""
from collections import Counter
import numpy as np


class GeometryError(ValueError):
    """Unsafe geometry prevents processing the series."""


def referenced_series(rt):
    result = set()
    for frame in getattr(rt, 'ReferencedFrameOfReferenceSequence', []):
        for study in getattr(frame, 'RTReferencedStudySequence', []):
            for series in getattr(study, 'RTReferencedSeriesSequence', []):
                result.add(str(series.SeriesInstanceUID))
    return result


def select_series(ct, rt):
    declared = referenced_series(rt)
    if len(declared) != 1:
        raise GeometryError('RTSTRUCT must reference exactly one CT series')
    key = next(iter(declared))
    if key not in ct:
        raise GeometryError('referenced CT series absent')
    frames={str(f.FrameOfReferenceUID) for f in getattr(rt,'ReferencedFrameOfReferenceSequence',[])}
    if frames!={str(ct[key][0][1].FrameOfReferenceUID)}:
        raise GeometryError('RTSTRUCT referenced frame mismatch')
    return key, ct[key]


def validate_series(items, tolerance=0.05):
    if not items:
        raise GeometryError('empty CT series')
    first = items[0][1]
    iop = np.asarray(first.ImageOrientationPatient, float)
    u, v = iop[:3], iop[3:]
    spacing = np.asarray(first.PixelSpacing, float)
    if not np.isfinite(iop).all() or not np.allclose([u@u, v@v, u@v], [1, 1, 0], atol=1e-5):
        raise GeometryError('invalid direction cosines')
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise GeometryError('invalid pixel spacing')
    normal = np.cross(u, v)
    items = sorted(items, key=lambda item: np.asarray(item[1].ImagePositionPatient, float)@normal)
    origin = np.asarray(items[0][1].ImagePositionPatient, float)
    positions = []
    for _, d in items:
        if (d.SeriesInstanceUID != first.SeriesInstanceUID or d.FrameOfReferenceUID != first.FrameOfReferenceUID
                or (d.Rows, d.Columns) != (first.Rows, first.Columns)
                or not np.allclose(d.ImageOrientationPatient, iop, atol=1e-5)
                or not np.allclose(d.PixelSpacing, spacing, atol=1e-5)):
            raise GeometryError('inconsistent CT frame, orientation, dimensions or spacing')
        delta = np.asarray(d.ImagePositionPatient, float)-origin
        if not np.isfinite(delta).all():
            raise GeometryError('nonfinite CT position')
        z = float(delta@normal)
        if np.linalg.norm(delta-z*normal)>tolerance:
            raise GeometryError('in-plane CT displacement / tilted acquisition')
        positions.append(z)
    if len({str(d.SOPInstanceUID) for _, d in items}) != len(items):
        raise GeometryError('duplicate SOP instance UID')
    gaps = np.diff(positions)
    if np.any(gaps <= tolerance):
        raise GeometryError('duplicate or near-duplicate CT planes')
    # Modal separation resists isolated missing slices. Median within rounded modal bin.
    if len(gaps):
        mode = Counter(np.round(gaps, 2)).most_common(1)[0][0]
        expected = float(np.median(gaps[np.abs(gaps-mode)<=tolerance]))
    else:
        expected = None
    edges = np.isclose(gaps, expected, atol=tolerance, rtol=0.01) if expected is not None else np.zeros(0,bool)
    metadata = {'shape': [len(items), int(first.Rows), int(first.Columns)],
                'orientation': iop.tolist(), 'origin_lps_mm': origin.tolist(),
                'pixel_spacing_mm': spacing.tolist(), 'normal': normal.tolist(),
                'positions_mm': positions, 'gaps_mm': gaps.tolist(),
                'expected_gap_mm': expected, 'valid_context_edges': edges.tolist(),
                'abnormal_edges': np.flatnonzero(~edges).tolist()}
    return items, metadata


def contour_pixels(c, d, plane_tolerance=0.1):
    p = np.asarray(c.ContourData, float).reshape(-1, 3)
    if len(p)!=int(c.NumberOfContourPoints) or len(p)<3 or not np.isfinite(p).all():
        raise GeometryError('invalid contour point count or coordinates')
    iop = np.asarray(d.ImageOrientationPatient, float)
    delta = p-np.asarray(d.ImagePositionPatient, float)
    residual = float(np.max(np.abs(delta@np.cross(iop[:3],iop[3:]))))
    if residual > plane_tolerance:
        raise GeometryError('contour off referenced CT plane')
    x = delta@iop[:3]/float(d.PixelSpacing[1])
    y = delta@iop[3:]/float(d.PixelSpacing[0])
    if x.min() < -0.5 or y.min() < -0.5 or x.max()>d.Columns-0.5 or y.max()>d.Rows-0.5:
        raise GeometryError('contour outside CT field of view')
    return y, x, residual


def resolve_contour(contour, slices, frame_uid, tolerance=0.1):
    """UID first; unique full physical-plane fallback only in a validated CT grid.

    Explicit existing references that fail geometry are never silently replaced.
    Returns private audit information, including UIDs (never use these in figures).
    """
    refs=[str(r.ReferencedSOPInstanceUID) for r in getattr(contour,'ContourImageSequence',[])]
    audit={'reference_uids':refs,'used_ct_uid':None,'method':'unresolved',
           'plane_distance_mm':None,'index':None,'candidate_indices':[],
           'reference_disagrees':False,'result':'excluded','reason':''}
    try:
        validate_series([(None,d) for d in slices])
        if str(frame_uid)!=str(slices[0].FrameOfReferenceUID):
            raise GeometryError('ROI frame mismatch')
        points=np.asarray(contour.ContourData,float).reshape(-1,3)
        if len(points)<3 or len(points)!=int(contour.NumberOfContourPoints) or not np.isfinite(points).all():
            raise GeometryError('invalid contour point count or coordinates')
        normal=np.cross(np.asarray(slices[0].ImageOrientationPatient[:3],float),
                        np.asarray(slices[0].ImageOrientationPatient[3:],float))
        projected=points@normal
        if float(np.ptp(projected))>tolerance:
            raise GeometryError('noncoplanar contour; location cannot be trusted')
        # All physically touched planes are retained to invalidate a partial same-slice label.
        distances=[float(np.max(np.abs((points-np.asarray(d.ImagePositionPatient,float))@normal))) for d in slices]
        audit['plane_distance_mm']=min(distances)
        audit['candidate_indices']=[z for z,r in enumerate(distances) if r<=tolerance]
        candidates=[]
        for z in audit['candidate_indices']:
            try:
                contour_pixels(contour,slices[z],tolerance)
                candidates.append(z)
            except GeometryError:
                pass
        matches=[z for z,d in enumerate(slices) if str(d.SOPInstanceUID) in refs]
        if len(refs)==1 and len(matches)==1:
            z=matches[0]
            audit['reference_disagrees']=candidates!=[z]
            contour_pixels(contour,slices[z],tolerance)
            if candidates!=[z]: raise GeometryError('ambiguous physical CT candidates')
            audit['method']='uid'
        else:
            if len(candidates)!=1:
                raise GeometryError('ambiguous physical CT candidates' if len(candidates)>1 else 'no compatible physical CT plane')
            z=candidates[0]
            audit['method']='geometry'
            audit['reference_disagrees']=bool(refs) and str(slices[z].SOPInstanceUID) not in refs
        audit.update(index=z,used_ct_uid=str(slices[z].SOPInstanceUID),plane_distance_mm=distances[z],
                     result='matched',reason='verified UID and geometry' if audit['method']=='uid' else 'unique geometry; visual review required')
    except (ValueError,AttributeError,IndexError,TypeError) as exc:
        audit['reason']=str(exc) if isinstance(exc,GeometryError) else 'malformed contour data'
    return audit
