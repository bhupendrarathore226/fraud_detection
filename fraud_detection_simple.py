# fraud_detection_simple.py — Fraud Detection with H2O AutoML (beginner-friendly)
# Every section has plain-English comments explaining WHAT and WHY.
import os, datetime, warnings
warnings.filterwarnings("ignore")  # Silence noisy library warnings

# --- Data libraries ---
import pandas as pd                                   # Load and reshape tabular data
from sklearn.model_selection import train_test_split  # Split rows into train / test sets
# --- H2O libraries ---
import h2o                        # Core H2O framework
from h2o.automl import H2OAutoML  # AutoML: automatically tries many different models

# STEP 1 — SETUP: all settings live here so you only change values in one place
CONFIG = {
    "data_path":        r"E:\AI Project\fraud_detection\fraud_data\fraud_detection_h2o.csv",
    "target":           "label",   # Column to predict — 0 = legit, 1 = fraud
    "test_size":        0.2,       # Hold back 20% for testing, train on the other 80%
    "max_models":       10,        # How many algorithms AutoML should try before stopping
    "max_runtime_secs": 120,       # Hard stop: quit training after 2 minutes
    "random_seed":      42,        # Fixed seed so results are identical every run
    "output_dir":       "outputs/" # Folder for the saved model and summary report
}

# ID columns have a unique value for every row, so the model cannot learn any
# real pattern from them — including them would cause "data leakage" (cheating).
# timestamp is dropped because hour_of_day, day_of_week, and is_weekend already
# capture all useful time information in cleaner numeric columns.
COLUMNS_TO_DROP = ["transaction_id", "account_id", "card_id", "merchant_id", "timestamp"]

# Module-level variable so predict_fraud() can reach the best model without
# needing it passed as an argument every time.
automl_trainer = None


# STEP 2 — LOAD DATA
def load_data(file_path):
    """Load the CSV and print shape, class balance, and sample rows.
    Args: file_path (str) — absolute path to the CSV.
    Returns: pd.DataFrame — the raw, unmodified dataset."""
    fraud_df = pd.read_csv(file_path)
    rows, cols = fraud_df.shape
    counts = fraud_df[CONFIG["target"]].value_counts()
    fraud_pct = 100 * counts.get(1, 0) / rows
    print(f"✅ Data loaded successfully — {rows:,} rows, {cols} columns")
    print(f"   Fraud: {counts.get(1,0):,} ({fraud_pct:.1f}%)  |  Legit: {counts.get(0,0):,}")

    # Showing real rows helps you understand what the raw data actually looks like
    print("\n   --- 3 sample FRAUD rows (label = 1) ---")
    print(fraud_df[fraud_df[CONFIG["target"]] == 1].head(3).to_string())
    print("\n   --- 3 sample LEGIT rows (label = 0) ---")
    print(fraud_df[fraud_df[CONFIG["target"]] == 0].head(3).to_string())
    return fraud_df


# STEP 3 — BASIC CLEANING
def clean_data(raw_df):
    """Drop ID columns and fill missing values with safe defaults.
    Args: raw_df (pd.DataFrame) — raw dataset from load_data().
    Returns: pd.DataFrame — cleaned dataset ready for modelling."""
    # Drop only columns that actually exist (protects us if the CSV ever changes)
    to_drop = [c for c in COLUMNS_TO_DROP if c in raw_df.columns]
    cleaned = raw_df.drop(columns=to_drop)
    missing_before = raw_df.isnull().sum().sum()

    # Fill missing NUMBERS with 0 — for count/flag columns, zero means
    # "this event didn't happen," which is a sensible neutral default.
    num_cols = cleaned.select_dtypes(include="number").columns
    cleaned[num_cols] = cleaned[num_cols].fillna(0)

    # Fill missing TEXT with "unknown" — H2O treats it as its own category,
    # so the model can learn that missing data itself might be a fraud signal.
    txt_cols = cleaned.select_dtypes(include="object").columns
    cleaned[txt_cols] = cleaned[txt_cols].fillna("unknown")

    missing_after = cleaned.isnull().sum().sum()
    print(f"\n✅ Dropped {len(to_drop)} ID/timestamp columns: {to_drop}")
    print(f"   Missing values: {missing_before} before → {missing_after} after cleaning")
    return cleaned


# STEP 4 — TRAIN / TEST SPLIT
def split_data(cleaned_df):
    """Split data 80/20 while preserving the fraud ratio in both halves.
    Args: cleaned_df (pd.DataFrame) — cleaned dataset from clean_data().
    Returns: tuple — (train_df, test_df) as pandas DataFrames."""
    target   = CONFIG["target"]
    features = cleaned_df.drop(columns=[target])
    labels   = cleaned_df[target]

    # stratify=labels is the key argument: it guarantees that if 1.4% of the
    # full data is fraud, then BOTH the train set AND test set are also 1.4% fraud.
    # Without this, one set could accidentally contain almost all the fraud.
    tr_x, te_x, tr_y, te_y = train_test_split(
        features, labels,
        test_size=CONFIG["test_size"],
        stratify=labels,
        random_state=CONFIG["random_seed"]
    )
    train_df = pd.concat([tr_x, tr_y], axis=1)
    test_df  = pd.concat([te_x, te_y], axis=1)
    print(f"\n✅ Split done — Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")
    print(f"   Fraud % → Train: {100*tr_y.mean():.2f}%  |  Test: {100*te_y.mean():.2f}%  ✓")
    return train_df, test_df


# STEP 5 — H2O SETUP
def setup_h2o(train_df, test_df):
    """Start H2O and convert pandas DataFrames into H2OFrames.
    Args: train_df, test_df (pd.DataFrame) — train and test splits.
    Returns: tuple — (train_h2o, test_h2o, feature_columns)."""
    h2o.init()  # Launches a local Java server that handles all the heavy computation
    print("\n✅ H2O initialized — local cluster running")
    train_h2o = h2o.H2OFrame(train_df)
    test_h2o  = h2o.H2OFrame(test_df)
    target    = CONFIG["target"]

    # Convert the label column to a "factor" (like a pandas category).
    # H2O needs this to know we want CLASSIFICATION (fraud vs. legit),
    # not REGRESSION (predicting a continuous number like 0.73).
    train_h2o[target] = train_h2o[target].asfactor()
    test_h2o[target]  = test_h2o[target].asfactor()

    feature_columns = [c for c in train_h2o.columns if c != target]
    print(f"   {len(feature_columns)} feature columns ready for training")
    return train_h2o, test_h2o, feature_columns


# STEP 6 — TRAIN MODEL (H2O AutoML)
def train_automl(train_h2o, feature_columns):
    """Run H2O AutoML to try many models and return the best one.
    Args: train_h2o (H2OFrame) — training data; feature_columns (list) — input names.
    Returns: H2OAutoML — trained object; .leader is the best model found."""
    aml = H2OAutoML(
        max_models=CONFIG["max_models"],
        max_runtime_secs=CONFIG["max_runtime_secs"],
        # balance_classes=True stops the model from cheating: without it, predicting
        # "legit" for every transaction looks 98.6% accurate but catches zero fraud.
        balance_classes=True,
        seed=CONFIG["random_seed"]
    )
    print("\n🚀 Training models, please wait... (up to 2 minutes)")
    aml.train(x=feature_columns, y=CONFIG["target"], training_frame=train_h2o)
    print("\n✅ Training complete! Top 5 models by AUC:")
    print(aml.leaderboard.head(5).as_data_frame().to_string(index=False))
    return aml


# STEP 7 — EVALUATE
def evaluate_model(best_model, test_h2o):
    """Score the best model on the test set and print 5 key metrics.
    Args: best_model — H2O leader model; test_h2o (H2OFrame) — unseen test data.
    Returns: dict — metric name → value."""
    perf = best_model.model_performance(test_h2o)

    # AUC: overall ranking quality — 1.0 = perfect, 0.5 = random coin flip
    auc_score = perf.auc()

    # F1, Precision, and Recall all depend on a decision threshold.
    # We find the threshold that gives the best F1, then read the other two at
    # the SAME threshold so all three numbers tell a consistent story.
    f1_pairs        = perf.F1()
    best_idx        = max(range(len(f1_pairs)), key=lambda i: f1_pairs[i][1])
    f1_score        = f1_pairs[best_idx][1]
    precision_score = perf.precision()[best_idx][1]
    recall_score    = perf.recall()[best_idx][1]

    print("\n✅ Evaluation results on held-out test set:")
    print(f"   AUC       : {auc_score:.4f}  → How well we rank fraud vs legit (higher = better)")
    print(f"   F1 Score  : {f1_score:.4f}  → Balance of catching fraud vs false alarms")
    print(f"   Precision : {precision_score:.4f}  → Of flagged transactions, how many were real fraud")
    print(f"   Recall    : {recall_score:.4f}  → Of all real fraud, how many did we catch")

    # Confusion matrix: 2×2 grid — rows = actual label, columns = what we predicted
    print("\n   Confusion Matrix (rows = actual, columns = predicted):")
    print(perf.confusion_matrix())
    return {"AUC": auc_score, "F1 Score": f1_score,
            "Precision": precision_score, "Recall": recall_score}


# STEP 8 — SAVE MODEL
def save_model_and_summary(aml, metrics):
    """Save the best model binary and write a plain-text summary report.
    Args: aml (H2OAutoML) — trained AutoML object; metrics (dict) — evaluation scores."""
    model_dir = os.path.join(CONFIG["output_dir"], "model")
    os.makedirs(model_dir, exist_ok=True)  # Create folder if it doesn't exist yet

    # Save the trained model so it can be reloaded later without retraining
    saved_path = h2o.save_model(model=aml.leader, path=model_dir, force=True)
    print(f"\n✅ Best model saved to: {saved_path}")

    # Stacked Ensemble (a common AutoML winner) does not expose feature importance,
    # so we catch that gracefully instead of letting the whole script crash.
    try:
        top_features = aml.leader.varimp(use_pandas=True)["variable"].head(5).tolist()
    except Exception:
        top_features = ["Not available for Stacked Ensemble — inspect base models"]

    summary_path = os.path.join(CONFIG["output_dir"], "model_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== Fraud Detection Model Summary ===\n\n")
        f.write(f"Date trained  : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"AUC score     : {metrics['AUC']:.4f}\n")
        f.write(f"F1 Score      : {metrics['F1 Score']:.4f}\n")
        f.write(f"Models tried  : {CONFIG['max_models']}\n")
        f.write(f"Best model    : {aml.leader.algo}\n")
        f.write("\nTop 5 features:\n")
        for rank, name in enumerate(top_features, start=1):
            f.write(f"  {rank}. {name}\n")
    print(f"✅ Model summary saved to: {summary_path}")


# STEP 9 — PREDICT FUNCTION
def predict_fraud(new_data_df):
    """Add fraud_probability and fraud_prediction columns to new transactions.

    Takes a pandas DataFrame of new transactions (same feature columns as training,
    no 'label' column needed) and returns the DataFrame with two new columns:
      - fraud_probability : float 0–1 (how confident the model is this is fraud)
      - fraud_prediction  : 1 if probability > 0.5, else 0

    Args: new_data_df (pd.DataFrame) — new transactions to score.
    Returns: pd.DataFrame — copy of input with two prediction columns added."""
    # Convert to H2O format so the trained model can read it
    new_h2o   = h2o.H2OFrame(new_data_df)

    # predict() returns three columns: predict, p0 (prob legit), p1 (prob fraud)
    preds_df  = automl_trainer.leader.predict(new_h2o).as_data_frame()

    result = new_data_df.copy()
    result["fraud_probability"] = preds_df["p1"].values  # p1 = P(label = 1)
    result["fraud_prediction"]  = (result["fraud_probability"] > 0.5).astype(int)
    return result


# MAIN — run all steps in order
if __name__ == "__main__":
    raw_data           = load_data(CONFIG["data_path"])                  # STEP 2
    clean_fraud_data   = clean_data(raw_data)                            # STEP 3
    train_df, test_df  = split_data(clean_fraud_data)                   # STEP 4
    train_h2o, test_h2o, feature_columns = setup_h2o(train_df, test_df) # STEP 5
    automl_trainer     = train_automl(train_h2o, feature_columns)        # STEP 6
    evaluation_metrics = evaluate_model(automl_trainer.leader, test_h2o) # STEP 7
    save_model_and_summary(automl_trainer, evaluation_metrics)           # STEP 8

    print("\n🎉 All done! Your fraud detection model is trained, evaluated, and saved.")

    # EXAMPLE USAGE:
    # sample  = test_df.head(5)
    # results = predict_fraud(sample)
    # print(results[["amount_usd", "fraud_probability", "fraud_prediction"]])
