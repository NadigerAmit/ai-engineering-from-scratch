import numpy as np

# 3 houses (rows) described by 3 features (columns): size, bedrooms, age
X = np.array([[120, 3, 10],
              [ 80, 2, 25],
              [200, 5,  2]])
print(X.shape)        # (3, 3)
print(X)        # (3, 3)

# A tiny 3x3 grey-scale "image": 0 = black, 255 = white
image = np.array([[  0, 128, 255],
                  [ 64, 128, 192],
                  [255, 128,   0]])
print(image[0, 2])    # 255  (row 0, column 2)

# Turn each house into a made-up price estimate: 2 per m2, 10 per bedroom, -1 per year of age
w = np.array([2.0, 10.0, -1.0])
print(X @ w)          # [260. 155. 448.]


A = np.zeros((2, 3))   # 2 rows, 3 columns
B = np.zeros((3, 4))
print(A)
print(B)
print((A @ B).shape)   # (2, 4)
print((A @ B))
