"""The sigmoid calibration class the training code uses.

_SC is sklearn's private _SigmoidCalibration. aer.ml.models fits it on pooled out-of-fold LightGBM probabilities
(_fit_platt_calibrator); no calibrator is fitted in this module.
"""

try:
    from sklearn.calibration import _SigmoidCalibration as _SC  # private API - sklearn 1.8 verified
except ImportError:
    _SC = None  # guard against future sklearn API removal
