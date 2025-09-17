# Implementing regularized Non-negative Matrix Factorization using Regularized Gradient Descent
import sys
import numpy as np
import codecs
from numpy import linalg as LA

# Build movie dictionary: maps actual movieId -> index
def build_movies_dict(movies_file):
    movie_id_dict = {}
    with codecs.open(movies_file, 'r', 'latin-1') as f:
        next(f)  # skip header
        for i, line in enumerate(f):
            movieId, title, genres = line.strip().split(',', 2)
            movie_id_dict[int(movieId)] = i
    return movie_id_dict

# Read ratings file and return user-item matrix
def read_data(input_file, movies_dict):
    users = 0
    movies = len(movies_dict)
    
    # First, get max userId to size the matrix
    with open(input_file, 'r') as f:
        next(f)
        for line in f:
            user, _, _, _ = line.strip().split(',', 3)
            users = max(users, int(user))
    
    X = np.zeros((users, movies))
    
    with open(input_file, 'r') as f:
        next(f)
        for line in f:
            user, movie_id, rating, timestamp = line.strip().split(',', 3)
            movie_index = movies_dict.get(int(movie_id))
            if movie_index is not None:
                X[int(user)-1, movie_index] = float(rating)
    return X

# Matrix factorization with regularization
def matrix_factorization(X, P, Q, K, steps=5000, alpha=0.0002, beta=0.02):
    Q = Q.T
    for step in range(steps):
        print(f"Step {step+1}/{steps}")
        for i in range(X.shape[0]):   # users
            for j in range(X.shape[1]):  # items
                if X[i][j] > 0:
                    eij = X[i][j] - np.dot(P[i, :], Q[:, j])
                    reg_term = LA.norm(P) + LA.norm(Q)
                    eij += (beta/2) * reg_term
                    for k in range(K):
                        P[i][k] += alpha * (2 * eij * Q[k][j] - beta * P[i][k])
                        Q[k][j] += alpha * (2 * eij * P[i][k] - beta * Q[k][j])

        # Compute total error
        error = 0
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if X[i][j] > 0:
                    error += (X[i][j] - np.dot(P[i, :], Q[:, j])) ** 2
        if error < 0.001:
            break
    return P, Q.T

# Main function
def main(ratings_file, no_of_features, movies_mapping_file):
    movies_dict = build_movies_dict(movies_mapping_file)
    X = read_data(ratings_file, movies_dict)

    N, M = X.shape
    P = np.random.rand(N, no_of_features)
    Q = np.random.rand(M, no_of_features)

    estimated_P, estimated_Q = matrix_factorization(X, P, Q, no_of_features)
    modeled_X = np.dot(estimated_P, estimated_Q.T)
    
    np.savetxt('mf_result.csv', modeled_X, delimiter=',')
    print("Matrix factorization complete! Results saved to mf_result.csv")

if __name__ == '__main__':
    if len(sys.argv) == 4:
        ratings_file = sys.argv[1]
        no_of_features = int(sys.argv[2])
        movies_mapping_file = sys.argv[3]
        main(ratings_file, no_of_features, movies_mapping_file)
    else:
        print("Usage: python MatrixFactorization.py <ratings_file> <no_of_features> <movies_file>")
