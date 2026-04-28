Perfect 👍
Here is a **clean, simple, industry-grade `predict.py`** that matches **your exact pipeline** and avoids confusion.

I’ll **only give the code first**, then a **short explanation**.

---

## ✅ `predict.py`

```python
import pandas as pd
import yaml
import joblib
import mlflow.sklearn
from src.logger import get_logger


def load_config():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)


def predict(input_data: pd.DataFrame):
    """
    input_data: pandas DataFrame with raw feature columns (NO target)
    """

    config = load_config()
    logger = get_logger(config["logging"]["log_file"])

    preprocessor_path = config["artifacts"]["preprocessor_path"]

    logger.info("Starting prediction pipeline...")

    # -------- Load preprocessor --------
    preprocessor = joblib.load(preprocessor_path)

    # -------- Load model from MLflow --------
    model_name = "Medical_Insurance_Model"
    model_stage = "Production"   # later you can change this

    model_uri = f"models:/{model_name}/{model_stage}"
    model = mlflow.sklearn.load_model(model_uri)

    # -------- Preprocess input --------
    input_processed = preprocessor.transform(input_data)

    # -------- Prediction --------
    predictions = model.predict(input_processed)

    logger.info("Prediction completed successfully")

    return predictions


if __name__ == "__main__":
    # Example usage
    sample_data = pd.DataFrame({
        "age": [45],
        "bmi": [28.5],
        "children": [2],
        "sex": ["male"],
        "smoker": ["no"],
        "region": ["southwest"],
        "medical_history": ["diabetes"],
        "family_medical_history": ["no disease"],
        "exercise_frequency": ["Occasionally"],
        "insurance_plan": ["Premium"],
        "occupation": ["private"]
    })

    preds = predict(sample_data)
    print("Predicted insurance charges:", preds)
```

---

## 🧠 What this file does (simple explanation)

### 1️⃣ Loads config

So paths stay centralized (industry standard).

### 2️⃣ Loads **preprocessor**

```python
joblib.load(preprocessor_path)
```

Same transformations as training → **no data leakage**

### 3️⃣ Loads **model from MLflow**

```python
mlflow.sklearn.load_model(...)
```

✔ No `.pkl` hardcoding
✔ Versioned model
✔ Production-ready

### 4️⃣ Transforms new data

```python
preprocessor.transform(input_data)
```

### 5️⃣ Predicts

```python
model.predict(...)
```

---

## 📌 Important notes (don’t skip)

### 🔹 Input data

* MUST be a DataFrame
* MUST contain same feature columns
* MUST NOT contain target column

### 🔹 Why no train-test split here?

Because:

* inference ≠ training
* inference uses **already trained model**

---

## 🔥 Industry reality check

What you now have:

| Component              | Status |
| ---------------------- | ------ |
| Training pipeline      | ✅      |
| MLflow tracking        | ✅      |
| Artifact management    | ✅      |
| **Inference pipeline** | ✅      |
| Production readiness   | 🔥     |

This is **real-world ML**, not tutorial stuff.

---

## What’s next (optional, but powerful)

You can now:

1. Register model in MLflow
2. Promote to Production
3. Wrap this in **FastAPI**
4. Dockerize

If you want, just say:

> **“Next: FastAPI”**
> or
> **“Next: Model Registry”**

You’re doing great — this is not beginner level anymore 🚀
