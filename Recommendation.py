# This script reads the Predicted Matrix for users and movie ratings
# and recommends top 25 movies for each user based on their unrated movies.

import sys
import numpy as np
import codecs
import operator

# Function to return movie dictionaries:
# - movies_names_dict: {actual_movie_id -> movie_name}
# - movies_id_dict: {actual_movie_id -> numpy_index}
def dict_with_movie_and_id(movies_file):
    movies_names_dict = {}
    movies_id_dict = {}
    with codecs.open(movies_file, 'r', 'latin-1') as f:
        next(f)  # skip header
        for i, line in enumerate(f):
            parts = line.strip().split(',', 2)
            if len(parts) >= 2:
                movie_id = int(parts[0])
                movie_name = parts[1]
                movies_names_dict[movie_id] = movie_name
                movies_id_dict[movie_id] = i
    return movies_names_dict, movies_id_dict

# Function to return a dictionary with users and their unrated movies
def dict_with_user_unrated_movies(rating_file, movie_mapping_id):
    users = 0
    with open(rating_file, 'r') as f:
        next(f)
        for line in f:
            user, _, _, _ = line.strip().split(',', 3)
            users = max(users, int(user))

    movies = len(movie_mapping_id)
    X = np.zeros((users, movies))

    with open(rating_file, 'r') as f:
        next(f)
        for line in f:
            user, movie, rating, timestamp = line.strip().split(',', 3)
            idx = movie_mapping_id[int(movie)]
            X[int(user)-1, idx] = float(rating)

    dict_with_unrated_movies_users = {}
    for row in range(X.shape[0]):
        unrated_movie_ids = list(np.where(X[row] == 0)[0])
        dict_with_unrated_movies_users[row+1] = unrated_movie_ids
    return dict_with_unrated_movies_users

# Build predicted numpy array from saved predictions file
def build_predicted_numpy_array(pred_file):
    data = []
    with open(pred_file, 'r') as f:
        for line in f:
            ratings = list(map(float, line.strip().split(',')))
            data.append(ratings)
    return np.array(data)

# Recommend top 25 movies per user
def top_25_recommended_movies(pred_rating_file, users, unrated_movies_per_user, movies_mapping_names, movie_mapping_id):
    reverse_movie_id_mapping = {v: k for k, v in movie_mapping_id.items()}

    for user in users:
        user = int(user)
        dict_pred_unrated_movies = {}
        unrated_movies = unrated_movies_per_user[user]
        for unrated_movie in unrated_movies:
            dict_pred_unrated_movies[unrated_movie] = pred_rating_file[user-1][unrated_movie]

        # Sort by predicted rating
        sorted_movies = sorted(dict_pred_unrated_movies.items(), key=operator.itemgetter(1), reverse=True)

        print(f"\nTop 25 movies recommendation for User {user}:")
        count = 0
        for movie_idx, rating in sorted_movies[:25]:
            actual_movie_id = reverse_movie_id_mapping[movie_idx]
            movie_name = movies_mapping_names[actual_movie_id]
            if rating >= 3.5:
                print(f"  {movie_name}  (Predicted rating: {rating:.2f})")
                count += 1
        if count == 0:
            print("  No strong recommendations (all below threshold).")

# Main method
def recommend_movies_for_users(orig_rating_file, pred_rating_file, movies_file, users):
    movies_mapping_names, movie_mapping_id = dict_with_movie_and_id(movies_file)
    predicted_rating_numpy_array = build_predicted_numpy_array(pred_rating_file)
    dict_with_unrated_movies_users = dict_with_user_unrated_movies(orig_rating_file, movie_mapping_id)
    top_25_recommended_movies(predicted_rating_numpy_array, users, dict_with_unrated_movies_users, movies_mapping_names, movie_mapping_id)

if __name__ == '__main__':
    if len(sys.argv) == 5:
        orig_rating_file = sys.argv[1]
        pred_rating_file = sys.argv[2]
        movies_file = sys.argv[3]
        list_of_users = sys.argv[4]
        with open(list_of_users, 'r') as f:
            users = f.readline().strip().split(',')
        recommend_movies_for_users(orig_rating_file, pred_rating_file, movies_file, users)
    else:
        print("Usage: python RecommendMovies.py <ratings_file> <predictions_file> <movies_file> <users_list_file>")
