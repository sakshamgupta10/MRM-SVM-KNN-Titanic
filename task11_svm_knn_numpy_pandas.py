import numpy as np
import pandas as pd

data = pd.read_csv("titanic.csv")

print("Dataset shape:", data.shape)
print(data.head())

# Survived is the target:
# 0 = Did not survive
# 1 = Survived

features = data[["Pclass", "Sex", "Age", "SibSp",
                 "Parch", "Fare", "Embarked"]].copy()

target = data["Survived"].copy()


np.random.seed(42)

survived_indices = np.where(target.to_numpy() == 1)[0]
not_survived_indices = np.where(target.to_numpy() == 0)[0]

np.random.shuffle(survived_indices)
np.random.shuffle(not_survived_indices)

survived_split = int(0.8 * len(survived_indices))
not_survived_split = int(0.8 * len(not_survived_indices))

train_indices = np.concatenate((
    survived_indices[:survived_split],
    not_survived_indices[:not_survived_split]
))

test_indices = np.concatenate((
    survived_indices[survived_split:],
    not_survived_indices[not_survived_split:]
))

np.random.shuffle(train_indices)
np.random.shuffle(test_indices)

X_train_df = features.iloc[train_indices].copy()
X_test_df = features.iloc[test_indices].copy()

y_train = target.iloc[train_indices].to_numpy()
y_test = target.iloc[test_indices].to_numpy()

print("\nTraining rows:", len(X_train_df))
print("Testing rows:", len(X_test_df))


# Fill missing numerical values using TRAINING medians.
# We use training medians so information from the test set does not influence training.

numerical_columns = ["Pclass", "Age", "SibSp", "Parch", "Fare"]

for column in numerical_columns:
    median_value = X_train_df[column].median()
    X_train_df[column] = X_train_df[column].fillna(median_value)
    X_test_df[column] = X_test_df[column].fillna(median_value)

# Fill missing Embarked values using the TRAINING mode.
embarked_mode = X_train_df["Embarked"].mode()[0]

X_train_df["Embarked"] = X_train_df["Embarked"].fillna(embarked_mode)
X_test_df["Embarked"] = X_test_df["Embarked"].fillna(embarked_mode)

# Convert Sex into numbers.
X_train_df["Sex"] = X_train_df["Sex"].map({"male": 0, "female": 1})
X_test_df["Sex"] = X_test_df["Sex"].map({"male": 0, "female": 1})

# Convert Embarked into separate binary columns.
X_train_df = pd.get_dummies(X_train_df, columns=["Embarked"], dtype=int)
X_test_df = pd.get_dummies(X_test_df, columns=["Embarked"], dtype=int)

# Make sure train and test have exactly the same feature columns.
X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0)

# Convert pandas DataFrames into NumPy arrays for calculations.
X_train = X_train_df.to_numpy(dtype=float)
X_test = X_test_df.to_numpy(dtype=float)

mean_values = np.mean(X_train, axis=0)
std_values = np.std(X_train, axis=0)

std_values[std_values == 0] = 1

X_train = (X_train - mean_values) / std_values
X_test = (X_test - mean_values) / std_values

print("\nNumber of input features:", X_train.shape[1])


# SVM uses labels -1 and +1.
# Original labels are 0 and 1, so convert them.
y_train_svm = np.where(y_train == 0, -1, 1)

number_of_rows = X_train.shape[0]
number_of_features = X_train.shape[1]

weights = np.zeros(number_of_features)
bias = 0.0

learning_rate = 0.01
regularization = 1.0
epochs = 3000

for epoch in range(epochs):

    # Calculate the decision score for every training row.
    scores = np.dot(X_train, weights) + bias

    # Hinge loss=max(0, 1 - y * score).
    margins = y_train_svm * scores
    incorrect_or_inside_margin = margins < 1

    gradient_weights = weights.copy()

    # Add the hinge-loss gradient for rows with margin < 1.
    if np.any(incorrect_or_inside_margin):
        gradient_weights = gradient_weights - (
            regularization / number_of_rows
        ) * np.dot(
            X_train[incorrect_or_inside_margin].T,
            y_train_svm[incorrect_or_inside_margin]
        )

        gradient_bias = -(
            regularization / number_of_rows
        ) * np.sum(y_train_svm[incorrect_or_inside_margin])
    else:
        gradient_bias = 0.0

    weights = weights - learning_rate * gradient_weights
    bias = bias - learning_rate * gradient_bias

# Predict using the sign of the SVM decision score.
svm_scores = np.dot(X_test, weights) + bias
svm_predictions = np.where(svm_scores >= 0, 1, 0)


# KNN does not build a weight-based model.
# It compares each test passenger with training passengers.

k = 5
knn_predictions = []

for test_row in X_test:

    differences = X_train - test_row

    # Euclidean distance for every training row.
    distances = np.sqrt(np.sum(differences ** 2, axis=1))

    # Indices of the k smallest distances.
    nearest_indices = np.argsort(distances)[:k]

    # Labels of the nearest neighbors.
    nearest_labels = y_train[nearest_indices]

    # Majority vote.
    prediction = np.bincount(nearest_labels).argmax()
    knn_predictions.append(prediction)

knn_predictions = np.array(knn_predictions)


def evaluate_model(actual, predicted, model_name):

    # Confusion matrix values for binary classification.
    true_positive = np.sum((actual == 1) & (predicted == 1))
    true_negative = np.sum((actual == 0) & (predicted == 0))
    false_positive = np.sum((actual == 0) & (predicted == 1))
    false_negative = np.sum((actual == 1) & (predicted == 0))

    accuracy = (true_positive + true_negative) / len(actual)

    if true_positive + false_positive == 0:
        precision = 0
    else:
        precision = true_positive / (true_positive + false_positive)

    if true_positive + false_negative == 0:
        recall = 0
    else:
        recall = true_positive / (true_positive + false_negative)

    if precision + recall == 0:
        f1_score = 0
    else:
        f1_score = 2 * precision * recall / (precision + recall)

    print("\n", model_name)
    print("------------------------------")
    print("Confusion Matrix:")
    print("                 Predicted 0   Predicted 1")
    print("Actual 0             ", true_negative, "          ", false_positive)
    print("Actual 1             ", false_negative, "          ", true_positive)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-score :", round(f1_score, 4))

    return accuracy, precision, recall, f1_score


svm_results = evaluate_model(y_test, svm_predictions, "LINEAR SVM")
knn_results = evaluate_model(y_test, knn_predictions, "KNN (k = 5)")



comparison = pd.DataFrame(
    [svm_results, knn_results],
    columns=["Accuracy", "Precision", "Recall", "F1-score"],
    index=["Linear SVM", "KNN (k=5)"]
)

print("\nFINAL MODEL COMPARISON")
print(comparison.round(4))

print("\nTask completed.")
