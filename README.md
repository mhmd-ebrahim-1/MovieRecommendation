
# 🎬 Movie Recommendation System  

This project implements a **Regularized Non-negative Matrix Factorization (NMF)** approach using Gradient Descent for movie recommendations.  

## 📌 Features  
- Matrix Factorization with Regularization  
- Gradient Descent optimization  
- Predicts user ratings for movies  
- Saves the predicted ratings in `mf_result.txt`  

## 🚀 How to Run  
```bash
python MatrixFactorization.py <ratings_file> <num_features> <movies_mapping_file>
```

Example:  
```bash
python MatrixFactorization.py ratings.csv 20 movies.csv
```

## Method
The model learns latent factors for users and movies by minimizing regularized squared error between observed and predicted ratings with gradient descent. Non-negativity keeps the factors interpretable, and the regularization term reduces overfitting on sparse rating data.

## Repository Contents
| File | Purpose |
| --- | --- |
| `MatrixFactorization.py` | Regularized NMF training and rating prediction |
| `Recommendation.py` | Recommendation helpers |
| `ratings.csv` / `movies.csv` | Input ratings and movie mapping |
| `run.txt` | Example run notes |

## Output
Predicted ratings are written to `mf_result.txt`, which can be ranked per user to produce top-N movie recommendations.

## 🛠 Requirements  
- Python 3.x  
- NumPy  

## 👤 Author  
Maintained by **Mohamed Ebrahim**  

🔗 [GitHub](https://github.com/mhmd-ebrahim-1)  
🔗 [LinkedIn](https://www.linkedin.com/in/mhmd-ebrahim1/)  

## License
MIT — see [LICENSE](LICENSE).
