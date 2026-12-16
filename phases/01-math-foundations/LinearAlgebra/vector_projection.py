import numpy as np

# =====================================================
# Step 1: Define two vectors
# =====================================================

# Vector A is the vector we want to project.
A = np.array([3.0, 4.0])

# Vector B defines the projection direction.
B = np.array([1.0, 0.0])

# =====================================================
# Step 2: Calculate dot products
# =====================================================

# Dot product of A and B.
dot_AB = np.dot(A, B)

# Dot product of B with itself.
dot_BB = np.dot(B, B)

# =====================================================
# Step 3: Validate the direction vector
# =====================================================

# Projection is undefined if B is a zero vector.
if dot_BB == 0:
    raise ValueError("Cannot project onto a zero vector")

# =====================================================
# Step 4: Calculate vector projection
# =====================================================

projection = (dot_AB / dot_BB) * B

# =====================================================
# Step 5: Calculate scalar projection
# =====================================================

scalar_projection = dot_AB / np.linalg.norm(B)

# =====================================================
# Step 6: Calculate cosine similarity
# =====================================================

magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)

if magnitude_A == 0:
    raise ValueError("Cosine similarity is undefined for A=0")

cosine_similarity = dot_AB / (magnitude_A * magnitude_B)

# =====================================================
# Step 7: Display results
# =====================================================

print("Original vector A:", A)
print("Direction vector B:", B)

print("Dot product:", dot_AB)

print("Scalar projection:", scalar_projection)

print("Vector projection:", projection)

print("Cosine similarity:", cosine_similarity)
