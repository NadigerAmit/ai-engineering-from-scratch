import numpy as np

# --------------------------------------------------
# Step 1: Define the matrix
# --------------------------------------------------

A = np.array([
    [4.0, 2.0],
    [1.0, 3.0]
])

# --------------------------------------------------
# Step 2: Calculate eigenvalues and eigenvectors
# --------------------------------------------------

eigenvalues, eigenvectors = np.linalg.eig(A)

# --------------------------------------------------
# Step 3: Display results
# --------------------------------------------------

print("Original Matrix:")
print(A)

print("\nEigenvalues:")
print(eigenvalues)

print("\nEigenvectors:")
print(eigenvectors)

# --------------------------------------------------
# Step 4: Verify Av = lambda*v
# --------------------------------------------------

for i in range(len(eigenvalues)):

    eigenvalue = eigenvalues[i]

    # NumPy stores eigenvectors as COLUMNS.
    eigenvector = eigenvectors[:, i]

    left = A @ eigenvector

    right = eigenvalue * eigenvector

    print(f"\nEigenvalue: {eigenvalue}")

    print("Eigenvector:", eigenvector)

    print("A @ v:", left)

    print("lambda * v:", right)

    print(
        "Verified:",
        np.allclose(left, right)
    )
