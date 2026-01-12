import numpy as np
sizes=[2,3,2]
print("printing no")
bias=[np.random.randn(y, 1) for y in sizes[1:]]
print(bias)