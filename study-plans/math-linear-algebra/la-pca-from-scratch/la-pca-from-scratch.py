import numpy as np

def pca_project(X: list, n_components: int) -> np.ndarray:
    """
    Returns the projected samples as a float64 array.
    """
    ##compare the mean
    X = np.array(X)
    
    mean = np.mean(X, axis = 0)
    ## calculate the centred matrix
    X_c = X - mean
    ## cal the covariance matrix
    n = X.shape[0]
    X_cov = (X_c.T@X_c )/ (n-1)

    ##eigen values and eigen vectors composition
    eigen_vals , eigen_vect = np.linalg.eigh(X_cov)

    ##sort the eigen values in descending order
    idx = np.argsort(eigen_vals)[::-1]

    eigen_vals = eigen_vals[idx]
    eigen_vect = eigen_vect[:, idx]

    ##select top principle compotents
    components = eigen_vect[:, :n_components]

    ##project data onto selected components
    Z = X_c@components

    return Z.astype(np.float64)


    