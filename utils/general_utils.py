from typing import Union, Optional
import numpy as np
from scipy import stats


def angular_difference(
    angle1: Union[float, np.ndarray], 
    angle2: Union[float, np.ndarray], 
):
    diff = angle1 - angle2
    diff = np.mod(diff + np.pi, 2*np.pi) - np.pi
    
    return diff