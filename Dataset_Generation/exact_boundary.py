import numpy as np

def boundary_distance(point,xy):
    a=xy;b=np.roll(xy,-1,axis=0);v=b-a;den=np.sum(v*v,axis=1)
    t=np.divide(np.sum((point-a)*v,axis=1),den,out=np.zeros(len(a)),where=den>0);t=np.clip(t,0,1)
    return float(np.min(np.linalg.norm(point-(a+t[:,None]*v),axis=1)))
