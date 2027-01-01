"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X_T = X.copy().T
    for j in range(len(X_T)):
        cnt = 0
        currSum = 0
        for i in range(len(X_T[j])):
            if not np.isnan(X_T[j][i]):
                currSum += X_T[j][i]
                cnt+=1
            else:
                continue
        
        for i in range(len(X_T[j])):
            if np.isnan(X_T[j][i]):
                if cnt == 0:
                    X_T[j][i] = 0
                else:
                    X_T[j][i] = currSum / cnt

    return X_T.T

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    X_T = X.copy().T
    ans = []
    for row in range(len(X_T)):
        arr = []
        for col in range(len(X_T[row])):
            arr.append(X_T[row][col])
        q1 = np.percentile(arr, 25)
        q3 = np.percentile(arr, 75)
        iqr = q3-q1
        ans.append([q1 - k *iqr, q3 + k*iqr])
    return tuple(np.array(ans).T)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    X_copy = X.copy().T
    for row in range(len(X_copy)):
        for col in range(len(X_copy[row])):
            if X_copy[row][col] < lower[row]:
                X_copy[row][col] = lower[row]
            elif X_copy[row][col] > upper[row]:
                X_copy[row][col] = upper[row]
            else:
                continue
    return X_copy.T

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    ratio = []
    for i in range(len(numerator)):
        ratio.append(numerator[i] / (denominator[i] + eps))
    return np.array(ratio)

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    X_copy = X.copy().tolist()
    for i in range(len(col)):
        X_copy[i].append(col[i])
    
    return np.array(X_copy)

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    hash_set = set(labels)
    unique_labels = sorted(hash_set)

    hash_map = {label: i for i, label in enumerate(unique_labels)}

    arr = []
    for label in labels:
        row = [0.0] * len(unique_labels)
        row[hash_map[label]] = 1.0
        arr.append(row)

    return np.array(arr, dtype=float)

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    X_T = X.copy().T
    mean = [0] * len(X_T)
    std = [0] * len(X_T)
    for row in range(len(X_T)):
        mean[row] = np.mean(X_T[row])
        std[row] = np.std(X_T[row])
    for i in range(len(std)):
        if std[i] == 0:
            std[i] = 1.0
    return np.array(mean, dtype = float), np.array(std, dtype = float)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    X_copy = X.copy()
    for i in range(len(X_copy)): 
        X_copy[i] = (X_copy[i] - mean)
        X_copy[i] /= std
    return X_copy

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    return np.column_stack(
        (
            np.ones(X.shape[0]), 
            X
        )
    )

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.default_rng(seed)
    return rng.permutation(n_samples)

# Step 11 - partition_indices
from math import floor
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    x = floor(train_ratio * len(indices))
    y = floor(val_ratio * len(indices)) + x
    train, validation, test = [], [], []

    train = indices[ : x]
    validation = indices[x : y]
    test = indices[y: ]

    return train, validation, test

# Step 12 - subset_xy
import numpy as np
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X_sub = []
    y_sub = []

    for i in range(len(indices)):
        X_sub.append(X[indices[i]])
        y_sub.append(y[indices[i]])
    return np.array(X_sub), np.array(y_sub)

# Step 13 - ols_fit
def ols_fit(X, y):
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    return X @ theta

# Step 15 - mean_absolute_error
import numpy as np
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    diff_arr= []
    for i in range(len(y_true)):
        error = y_true - y_pred
        diff_arr.append(abs(error))
    return np.mean(diff_arr)

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    errors = np.array(y_true)- np.array(y_pred)
    sq_errors = np.linalg.norm(errors) ** 2
    return (sq_errors / len(y_pred)) ** 0.5

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    residuals = y_true - y_pred
    mean = np.mean(y_true)
    ss_tot = 0
    ss_res = 0
    for i in range(len(y_true)):
        ss_tot +=((y_true[i] - mean) ** 2)
        ss_res += ((y_true[i] - y_pred[i])) ** 2
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    res = y_true - y_pred 
    res_abs = [i if i > 0 else -i for i in res]    
    return {
        'mean' : np.mean(res), 
        'std' : np.std(res),
        'median_abs' : np.median(res_abs)
    }

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X = impute_nan_with_mean(X)
    bounds = compute_iqr_bounds(X, iqr_k)
    X = clip_columns(X, bounds[0], bounds[1])
    return X

# Step 20 - assemble_feature_matrix
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    ratio_feat = make_ratio_feature(X_num.T[ratio_num_idx], X_num.T[ratio_den_idx])
    # print(ratio_feat)
    X_num = append_column(X_num, ratio_feat)
    if cat_labels is not None:
        encoding = one_hot_encode(cat_labels)
        for col in range(len(encoding.T)):
            X_num = append_column(X_num, encoding.T[col])
    return X_num

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    N, F = X.shape
    shuffle = make_shuffled_indices(N, seed)
    train, validation, test = partition_indices(shuffle, train_ratio, val_ratio)
    X_train, y_train = subset_xy(X, y, train)
    X_test, y_test = subset_xy(X, y, test)
    X_validation, y_validation = subset_xy(X, y, validation)
    return {
        'X_train' : X_train, 
        'X_val' : X_validation, 
        'X_test' : X_test, 
        'y_train' : y_train, 
        'y_test': y_test, 
        'y_val' : y_validation
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # TODO: Fit standardizer on train, transform all splits, prepend bias...
    mean_splits = {}
    std_splits = {}
    stdiz_splits = {}
    mean = []
    std = []
    fin = {}
    for split, _ in splits.items():
        if split == 'X_train':
            mean, std = fit_standardizer(splits[split])
        if split == 'X_train' or split == 'X_test' or split =='X_val':
            stdiz_splits[split] = apply_standardizer(splits[split], mean, std)
            fin[split]= add_bias_column(stdiz_splits[split])
        else:
            fin[split] = splits[split]
    return fin, mean, std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r_sq = r_squared(y_true, y_pred)
    r_summ = residual_summary(y_true, y_pred)

    return {
        'mae': mae,
        'rmse' : rmse, 
        'r2' : r_sq,
        'residual_summary' : r_summ
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    X_clean = prepare_cleaned_features(X, iqr_k)
    X_feat = assemble_feature_matrix(X_clean, ratio_num_idx, ratio_den_idx, cat_labels)
    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)
    fits, mean, std = standardize_and_add_bias(splits)
    
    theta = ols_fit(fits['X_train'], fits['y_train'])
    
    y_val_pred = ols_predict(fits['X_val'], theta)
    y_test_pred = ols_predict(fits['X_test'], theta)

    val_metrics = evaluate_predictions(fits['y_val'], y_val_pred)
    test_metrics = evaluate_predictions(fits['y_test'], y_test_pred)
    
    return {
        'theta': theta,
        'y_test': fits['y_test'],
        'y_test_pred': y_test_pred,
        'test_metrics': test_metrics,
        'val_metrics': val_metrics,
    }

def ols_fit(X, y):
    y = y.reshape((-1,1))
    w = np.linalg.inv(X.T @ X) @ (X.T @ y)
    return w

