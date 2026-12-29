import numpy as np

def feature_scale(X: list, method: str = "minmax") -> list:
    ##converting X into float64 array
    X = np.array(X, dtype = np.float64)
    if method == "minmax":
        mini = X.min(axis=0) 
        maxi = X.max(axis=0)
        range = maxi - mini
        range = np.where(range == 0 , 1, range)
        x = (X - mini)/range
        
    elif method == "standard":
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std == 0, 1, std)
        x = (X - mean)/std
        
    return x.tolist()
    
    
