import numpy as np
from skimage.draw import polygon

def contour_points_to_mask(points_xyz, ct_ds):
    ## Posicion del primer pixel de la imagen ##
    ipp = np.array(ct_ds.ImagePositionPatient, dtype=float)

    ## Direcciones de los ejes de la imagen ##
    iop = np.array(ct_ds.ImageOrientationPatient, dtype=float)

    col_direction = iop[:3]
    row_direction = iop[3:]

    ## Tamaño de pixel en mm ##
    row_spacing = float(ct_ds.PixelSpacing[0])
    col_spacing = float(ct_ds.PixelSpacing[1])

    ## Posicion relativa de los puntos respecto al primer pixel ##
    vec = points_xyz - ipp

    ## Convertir coordenadas físicas a coordenadas de pixel ##
    cols = np.dot(vec, col_direction) / col_spacing
    rows = np.dot(vec, row_direction) / row_spacing

    ## Conectar los puntos para formar un polígono y rellenarlo ##
    rr, cc = polygon(rows, cols, shape=(int(ct_ds.Rows), int(ct_ds.Columns)))

    ## Crear máscara binaria 2D ##
    mask = np.zeros((int(ct_ds.Rows), int(ct_ds.Columns)), dtype=np.uint8)
    mask[rr, cc] = 1

    return mask

