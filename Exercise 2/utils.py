import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import differential_evolution

def parity_plot(Ytrain, Ytest, Ytrain_pred, Ytest_pred):

  s = np.vstack((Ytrain, Ytest, Ytrain_pred, Ytest_pred))
  bounds = np.hstack((s.min(axis=0).reshape(-1,1),
                      s.max(axis=0).reshape(-1,1)))

  fig, ax = plt.subplots(1, Ytrain.shape[1], figsize=(20,4))
  for k in range(Ytrain.shape[1]):
    ax[k].plot(Ytest[:,k], Ytest_pred[:,k], '.', label = 'Test set')
    ax[k].plot(Ytrain[:,k], Ytrain_pred[:,k], '.', alpha = 0.2, label = 'Train set')
    ax[k].plot(bounds[k], bounds[k], '--', color = 'red', label = 'Ideal prediction')
    ax[k].set_xlabel('Experimental value')
    ax[k].set_ylabel('Predicted value')
  ax[-1].legend()
  plt.tight_layout()
  plt.show()