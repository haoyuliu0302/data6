"""Compact numeric version of the stimulus matrix distributed for the paper."""
from new_data import S,C
import numpy as np,zipfile
with zipfile.ZipFile(S/'paz.zip') as z:
    root=z.namelist()[0]
    word=z.read(root+'Modeling/CMR2/wasnorm_wordpool.txt').decode('utf8').splitlines()
    assert np.array_equal(word,np.load(C/'ext_metrics.npz')['words'])
    W=np.loadtxt(z.open(root+'Modeling/CMR2/w2v.txt')).astype('float32')
    assert W.shape==(1638,1638)and np.isfinite(W).all()
    # Save complete dot products for cutoffs without requiring the full archive to re-score.
    np.savez_compressed(C/'extension_vectors.npz',W=W)
