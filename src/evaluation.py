
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


#scoring functions

def classification_metrics(y_true, y_pred):
    #calculate four different scores to see how well the model performed
    scores = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),  #every class gets equal importance
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return scores


def evaluate_predictions(y_true, y_pred):
    scores = {}

    #first score the entire chord, so both the root and quality have to be correct
    for name, value in classification_metrics(y_true, y_pred).items():
        scores["chord_" + name] = value

    #split the chord names apart to look at the root and quality individually
    true_root = [chord.split(":", 1)[0] for chord in y_true]
    pred_root = [chord.split(":", 1)[0] for chord in y_pred]
    true_quality = [chord.split(":", 1)[1].split("/", 1)[0] for chord in y_true]  #ignore the bass note when scoring quality
    pred_quality = [chord.split(":", 1)[1].split("/", 1)[0] for chord in y_pred]

    #this helps show whether the model struggles more with roots or chord types
    for name, value in classification_metrics(true_root, pred_root).items():
        scores["root_" + name] = value

    for name, value in classification_metrics(true_quality, pred_quality).items():
        scores["quality_" + name] = value

    return scores


#cross validation

def evaluate_cross_validation(X, labels, make_model, condition, training_style="joint",
                              feature_set="features", model_name="model", n_splits=5):

    if training_style not in ["joint", "separate"]:
        raise ValueError("training_style must be 'joint' or 'separate'")

    #combine the root and quality into one label, e.g. "c:maj"
    chords = (labels["root"].astype(str) + ":" + labels["quality"].astype(str)).to_numpy()

    #decide how the data should be split depending on the evaluation condition
    if condition == "seen":
        #keep clips with the same instrument and chord together to avoid very similar recordings in both sets
        groups = (labels["instrument"].astype(str) + "|" + labels["harte"].astype(str)).to_numpy()

    elif condition == "unseen":
        #each instrument is its own group, so the test instruments aren't used during training
        groups = labels["instrument"].to_numpy()

    else:
        raise ValueError("condition must be 'seen' or 'unseen'")

    if condition == "seen":
        #try to keep the class balance similar between folds while keeping groups together
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        #keep each instrument entirely within one fold
        splitter = GroupKFold(n_splits=n_splits)

    rows = []

    #go through each fold, training on one part and testing on the other
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, chords, groups), start=1):

        if training_style == "joint":
            #one model predicts the entire chord, e.g. "c:maj"
            model = make_model()  #create a fresh model for each fold
            model.fit(X[train_idx], chords[train_idx])
            prediction = model.predict(X[test_idx])

        else:
            #use two models instead, one for the root and one for the quality
            roots = labels["root"].astype(str).to_numpy()
            qualities = labels["quality"].astype(str).to_numpy()

            root_model = make_model()
            quality_model = make_model()

            root_model.fit(X[train_idx], roots[train_idx])
            quality_model.fit(X[train_idx], qualities[train_idx])

            root_prediction = root_model.predict(X[test_idx])
            quality_prediction = quality_model.predict(X[test_idx])

            #put the predictions back together so they can be scored like a joint model
            prediction = [str(r) + ":" + str(q) for r, q in zip(root_prediction, quality_prediction)]

        scores = evaluate_predictions(chords[test_idx], prediction)

        row = {
            "model": model_name,
            "feature_set": feature_set,
            "condition": condition,
            "training_style": training_style,
            "fold": fold,
        }
        row.update(scores)
        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_model_matrix(feature_sets, labels, model_factories, output_dir="results", n_splits=5):
    #run every combination so all models can be compared using the same setup
    all_results = []

    for feature_name, X in feature_sets.items():
        for model_name, make_model in model_factories.items():
            for condition in ["seen", "unseen"]:
                for training_style in ["joint", "separate"]:
                    result = evaluate_cross_validation(
                        X, labels, make_model, condition, training_style,
                        feature_name, model_name, n_splits,
                    )
                    all_results.append(result)

    detailed = pd.concat(all_results, ignore_index=True)
    save_results(detailed, output_dir)
    return detailed


def save_results(fold_results, output_dir="results"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)  #create the folder if it doesn't already exist

    fold_path = output_dir / "model_scores_by_fold.csv"
    summary_path = output_dir / "model_scores_summary.csv"

    #calculate the average and standard deviation across the folds
    group_columns = ["model", "feature_set", "condition", "training_style"]
    score_columns = ["chord_accuracy", "chord_precision", "chord_recall", "chord_f1",
                     "root_accuracy", "quality_accuracy"]

    summary = fold_results.groupby(group_columns)[score_columns].mean().reset_index()
    standard_deviation = fold_results.groupby(group_columns)[score_columns].std().reset_index()

    #format the results as mean +/- standard deviation for the report
    for column in score_columns:
        summary[column] = (
            summary[column].round(3).astype(str)
            + " +/- "
            + standard_deviation[column].round(3).astype(str)
        )

    fold_results.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    return fold_path, summary_path


#hyperparameter sweep


def validation_sweep(values, make_model, X_train, y_train, X_validation, y_validation,
                     parameter_name, output_dir="results", filename="hyperparameter_sweep"):

    rows = []

    #try each parameter value and see how it affects the model's performance
    for value in values:
        model = make_model(value)
        model.fit(X_train, y_train)
        prediction = model.predict(X_validation)

        scores = classification_metrics(y_validation, prediction)
        scores[parameter_name] = value  #keep track of which value these scores came from
        rows.append(scores)

    result = pd.DataFrame(rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result.to_csv(output_dir / (filename + ".csv"), index=False)

    #plot accuracy and f1 to see how changing the parameter affects performance
    plt.figure(figsize=(7, 4))
    plt.plot(result[parameter_name], result["accuracy"], marker="o", label="accuracy")
    plt.plot(result[parameter_name], result["f1"], marker="o", label="f1")
    plt.xlabel(parameter_name)
    plt.ylabel("score")
    plt.ylim(0, 1)
    plt.title("validation scores for different " + parameter_name + " values")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / (filename + ".png"), dpi=180)
    plt.close()

    return result


#in short, this code has functions for evaluating our models using cross validation, classification metrics, and hyperparameter sweeps
#it saves the results to a simple csv file and does a graph to visualise how changing hyperparamters effects perforamce 