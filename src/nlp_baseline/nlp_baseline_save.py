from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import pandas as pd
import os

os.makedirs("models", exist_ok=True)

def get_metrics(y_true, y_pred):
    classes = range(20)
    confusion_matrix = (pd.crosstab(y_true, y_pred,
                                    rownames=["true"], colnames=["predicted"])
                        .reindex(index=classes, columns=classes, fill_value=0))
    macro_f1 = 0
    weight_f1 = 0
    weight_support = 0
    for i in range(len(confusion_matrix)):
        tp = confusion_matrix.loc[i, i]
        fn = confusion_matrix.loc[i, :].sum() - tp
        fp = confusion_matrix.loc[:, i].sum() - tp
        support = tp + fn
        if tp + fp == 0:
            precision = 0
        else:
            precision = tp / (tp + fp)
        if tp + fn == 0:
            recall = 0
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        macro_f1 += f1
        weight_f1 += f1 * support
        weight_support += support

    macro_f1 /= len(confusion_matrix)
    weight_f1 /= weight_support

    return confusion_matrix, macro_f1, weight_f1


def get_model_tfidf(ds):
    Y = ds.target

    tfidf_vectorizer = TfidfVectorizer()

    X = tfidf_vectorizer.fit_transform(ds.data)
    clf = LogisticRegression(max_iter=1000).fit(X, Y)
    return tfidf_vectorizer, clf


def get_model_count(ds):
    Y = ds.target

    count_vectorizer = CountVectorizer()

    X = count_vectorizer.fit_transform(ds.data)
    clf = LogisticRegression(max_iter=1000).fit(X, Y)
    return count_vectorizer, clf


def get_most_frequent_errors(confusion_matrix, count_of_errors=5):
    errors = []
    rows, cols = confusion_matrix.shape
    for i in range(rows):
        for j in range(cols):
            if i == j: continue
            value = confusion_matrix.loc[i, j]
            errors.append((value, i, j))
    errors = sorted(errors, key=lambda x: x[0], reverse=True)

    return errors[:count_of_errors]


def show_error_examples(test_ds, y_true, y_pred, true_class, pred_class, count=3, max_chars=1000):
    found = 0

    for i in range(len(y_true)):
        if y_true[i] == true_class and y_pred[i] == pred_class:
            print("=" * 80)
            print(f"Example #{found + 1}")
            print(f"True:      {true_class} — {test_ds.target_names[true_class]}")
            print(f"Predicted: {pred_class} — {test_ds.target_names[pred_class]}")
            print("-" * 80)
            print(test_ds.data[i][:max_chars])

            found += 1

            if found >= count:
                break


train_ds = fetch_20newsgroups(subset='train', shuffle=True, random_state=42)
test_ds = fetch_20newsgroups(subset='test')

vectorizer, clf = get_model_count(train_ds)

X_test = vectorizer.transform(test_ds.data)
Y_test = test_ds.target
print(clf.score(X_test, Y_test))
y_test_predict = clf.predict(X_test)
confusion_matrix, macro_f1, weight_f1 = get_metrics(Y_test, y_test_predict)
print(macro_f1, weight_f1)

vectorizer_tfidf, clf_tfidf = get_model_tfidf(train_ds)
X_test_tfidf = vectorizer_tfidf.transform(test_ds.data)
print(clf_tfidf.score(X_test_tfidf, Y_test))
y_test_predict_tfidf = clf_tfidf.predict(X_test_tfidf)
confusion_matrix_tfidf, macro_f1_tfidf, weight_f1_tfidf = get_metrics(Y_test, y_test_predict_tfidf)
print(macro_f1_tfidf, weight_f1_tfidf)

top_5_of_most_errors = get_most_frequent_errors(confusion_matrix_tfidf)
print('count_of_errors: true_class - pred_class')
for value, true_class, pred_class in top_5_of_most_errors:
    print(
        f"{value}: "
        f"{test_ds.target_names[true_class]} → "
        f"{test_ds.target_names[pred_class]}"
    )
value, true_class, pred_class = top_5_of_most_errors[0]

show_error_examples(
    test_ds,
    Y_test,
    y_test_predict_tfidf,
    true_class=true_class,
    pred_class=pred_class,
    count=3
)

artifact = {
    "vectorizer": vectorizer_tfidf,
    "model": clf_tfidf,
    "target_names": train_ds.target_names,
    "metrics": {
        "accuracy": clf_tfidf.score(X_test_tfidf, Y_test),
        "macro_f1": macro_f1_tfidf,
        "weighted_f1": weight_f1_tfidf,
    },
    "model_name": "tfidf_logreg_20newsgroups",
}

joblib.dump(artifact, "models/tfidf_logreg_20newsgroups.joblib")