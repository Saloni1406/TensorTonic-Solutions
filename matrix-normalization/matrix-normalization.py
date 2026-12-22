import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    values = np.asarray(matrix, dtype = float)
    result = 0

    if axis==0:
      #Column
      if norm_type == "l1":
          #L1 Norm
          norm = np.sum(values,axis=0)
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
      elif norm_type == "l2":
          #L2 Norm
          norm = np.sqrt(np.sum(values**2, axis = 0, keepdims = True))
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
      elif norm_type == "max":
          norm = np.max(values,axis=0)
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
    elif axis==1:
        #row
        if norm_type == "l1":
          #L1 Norm
          norm = np.sum(values, axis=-1, keepdims = True)
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
        elif norm_type == "l2":
          #L2 Norm
          norm = np.sqrt(np.sum(values**2, axis=-1, keepdims=True))
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
    
        elif norm_type == "max":
          norm = np.max(values,axis=-1, keepdims = True)
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
    else:
        if norm_type == "l1":
          norm = np.sum(values)
          result = np.divide(values,norm,out=np.zeros_like(values),where=norm != 0)
        elif norm_type == "l2":
          norm = np.sqrt(np.sum(values**2))
          result = np.divide(values,norm, out=np.zeros_like(values),where=norm != 0)
        elif norm_type == 'max':
          norm = np.max(values,keepdims = True)
          result = np.divide(values,norm, out=np.zeros_like(values),where=norm != 0)
    return result

  
