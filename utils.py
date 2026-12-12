
"""
MemGuard Streamlit application utilities.

Supports:
- Trusted sklearn and Keras model exports.
- CSV validation and training-median imputation.
- Feature scaling and model-specific input shapes.
- Binary and multiclass probability predictions.
- LR coefficient explanations.
- RF/XGBoost-compatible TreeSHAP explanations.
- CNN/MLP-compatible batch occlusion explanations.

User-uploaded files are treated as CSV data only.
Models are loaded from trusted application files.
"""

import os
import time

import joblib
import numpy as np
import pandas as pd


class InputDataError(ValueError):
    """Raised when an uploaded CSV cannot be processed safely."""


_TREE_EXPLAINER_CACHE = {}


# ---------------------------------------------------------
# 1. Load a trusted model export.
# ---------------------------------------------------------

def load_model_export(export_path):
    """
    Load a standardized model package.

    Supported kinds:
        sklearn
        keras

    For Keras packages, the binary and multiclass model files
    must sit beside the export package.
    """

    if not os.path.isfile(export_path):
        raise FileNotFoundError(
            f"Model export was not found: {export_path}"
        )

    pack = joblib.load(export_path)

    required_keys = {
        "name",
        "kind",
        "features",
        "medians",
        "scaler",
        "labels_binary",
        "labels_multi",
        "model_binary",
        "model_multi",
        "keras_files",
        "env"
    }

    missing = required_keys - set(pack.keys())

    if missing:
        raise ValueError(
            f"Model export is missing keys: {sorted(missing)}"
        )

    if pack["kind"] not in {"sklearn", "keras"}:
        raise ValueError(
            f"Unsupported model kind: {pack['kind']}"
        )

    features = list(pack["features"])

    if not features:
        raise ValueError("The model export contains no features.")

    if len(features) != len(set(features)):
        raise ValueError(
            "The model export contains duplicate feature names."
        )

    if pack["kind"] == "keras":

        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is required to load this Keras model."
            ) from exc

        export_folder = os.path.dirname(
            os.path.abspath(export_path)
        )

        keras_files = pack.get("keras_files") or {}

        for task, key in [
            ("binary", "model_binary"),
            ("multiclass", "model_multi")
        ]:

            filename = keras_files.get(task)

            if not filename:
                raise ValueError(
                    f"Missing Keras filename for {task}."
                )

            # The contract requires filenames, not arbitrary paths.
            if os.path.basename(filename) != filename:
                raise ValueError(
                    f"Invalid Keras filename for {task}."
                )

            model_path = os.path.join(
                export_folder,
                filename
            )

            if not os.path.isfile(model_path):
                raise FileNotFoundError(
                    f"Keras model file not found: {model_path}"
                )

            pack[key] = tf.keras.models.load_model(
                model_path
            )

    if pack["model_binary"] is None:
        raise ValueError("Binary model is missing.")

    if pack["model_multi"] is None:
        raise ValueError("Multiclass model is missing.")

    if len(pack["labels_binary"]) != 2:
        raise ValueError(
            "The binary model must have exactly two labels."
        )

    if len(pack["labels_multi"]) != 4:
        raise ValueError(
            "The multiclass model must have exactly four labels."
        )

    return pack


# ---------------------------------------------------------
# 2. Convert exported medians into a feature-indexed Series.
# ---------------------------------------------------------

def _get_medians(pack, features):

    medians = pack.get("medians")

    if isinstance(medians, dict):
        values = pd.Series(medians, dtype=float)

    elif isinstance(medians, pd.Series):
        values = medians.astype(float)

    elif isinstance(medians, (list, tuple, np.ndarray)):

        if len(medians) != len(features):
            raise ValueError(
                "The number of medians does not match the features."
            )

        values = pd.Series(
            medians,
            index=features,
            dtype=float
        )

    else:
        raise ValueError(
            "Unsupported medians format in model export."
        )

    values = values.reindex(features)

    if values.isna().any():
        missing = values[values.isna()].index.tolist()

        raise ValueError(
            f"Missing training medians for: {missing}"
        )

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            "The exported training medians contain invalid values."
        )

    return values


# ---------------------------------------------------------
# 3. Validate CSV columns and prepare feature values.
# ---------------------------------------------------------

def prepare_input_data(dataframe, pack):
    """
    Validate and prepare uploaded records.

    Returns:
        X_clean: numeric DataFrame in exported feature order.
        filled_count: missing/infinite values replaced.
        original_data: copy with cleaned column names.

    Extra columns such as Class, Category and Filename
    are ignored by the prediction pipeline.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise InputDataError(
            "The uploaded file could not be read as a CSV table."
        )

    if dataframe.empty:
        raise InputDataError("The file has no rows")

    original_data = dataframe.copy()

    original_data.columns = [
        str(column).strip()
        for column in original_data.columns
    ]

    duplicated = original_data.columns[
        original_data.columns.duplicated()
    ].tolist()

    if duplicated:
        raise InputDataError(
            "Duplicate column names found after removing whitespace: "
            + ", ".join(duplicated)
        )

    features = list(pack["features"])

    missing = [
        feature
        for feature in features
        if feature not in original_data.columns
    ]

    if missing:
        raise InputDataError(
            "Missing required feature columns: "
            + ", ".join(missing)
        )

    X = original_data.loc[:, features].copy()

    for feature in features:

        column = X[feature]

        column = column.replace(
            r"^\s*$",
            np.nan,
            regex=True
        )

        converted = pd.to_numeric(
            column,
            errors="coerce"
        )

        invalid_text = column.notna() & converted.isna()

        if invalid_text.any():
            raise InputDataError(
                f"Column '{feature}' contains text or non-numeric values."
            )

        X[feature] = converted

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    filled_count = int(X.isna().sum().sum())

    medians = _get_medians(pack, features)

    X_clean = X.fillna(medians)

    if X_clean.isna().any().any():
        raise InputDataError(
            "Some missing values could not be filled."
        )

    if not np.isfinite(
        X_clean.to_numpy(dtype=float)
    ).all():
        raise InputDataError(
            "The prepared data contains invalid numeric values."
        )

    return X_clean, filled_count, original_data


# ---------------------------------------------------------
# 4. Transform the feature matrix for the selected model.
# ---------------------------------------------------------

def _scale_features(X, pack, task=None):
    """
    Scale features using either a shared scaler or a
    task-specific scaler.

    Legacy packages:
        Uses pack["scaler"].

    Task-specific packages:
        Binary: pack["scaler_binary"]
        Multiclass: pack["scaler_multi"]

    If a task-specific scaler is not supplied, the shared
    scaler is used as a backward-compatible fallback.
    """

    if task not in {None, "binary", "multiclass"}:
        raise ValueError(
            "Task must be 'binary', 'multiclass', or None."
        )

    scaler = pack.get("scaler")

    if task == "binary":
        task_scaler = pack.get("scaler_binary")
        if task_scaler is not None:
            scaler = task_scaler

    elif task == "multiclass":
        task_scaler = pack.get("scaler_multi")
        if task_scaler is not None:
            scaler = task_scaler

    if scaler is None:
        X_scaled = X.to_numpy(dtype=float)
    else:
        # Preserve DataFrame feature names during transformation.
        X_scaled = scaler.transform(X)

    X_scaled = np.asarray(
        X_scaled,
        dtype=float
    )

    if X_scaled.ndim != 2:
        raise ValueError(
            f"Unexpected scaled feature shape: {X_scaled.shape}"
        )

    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Feature scaling produced non-finite values."
        )

    return X_scaled


def _prepare_model_input(X_scaled, model, kind):

    if kind == "keras":

        input_shape = getattr(
            model,
            "input_shape",
            None
        )

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        if input_shape is not None and len(input_shape) == 3:

            return X_scaled.reshape(
                X_scaled.shape[0],
                X_scaled.shape[1],
                1
            )

    return X_scaled


# ---------------------------------------------------------
# 5. Obtain model probabilities.
# ---------------------------------------------------------

def _predict_raw(model, X, kind):

    if kind == "keras":
        raw = model.predict(
            X,
            verbose=0
        )

        return np.asarray(raw, dtype=float)

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The selected sklearn model does not provide predict_proba()."
        )

    return np.asarray(
        model.predict_proba(X),
        dtype=float
    )


def _reorder_sklearn_probabilities(
    model,
    probabilities,
    number_of_classes
):
    """Arrange sklearn probability columns by integer class label."""

    if not hasattr(model, "classes_"):
        raise ValueError(
            "The sklearn model does not expose classes_."
        )

    ordered = np.zeros(
        (len(probabilities), number_of_classes),
        dtype=float
    )

    for column_index, class_value in enumerate(model.classes_):

        class_index = int(class_value)

        if class_index < 0 or class_index >= number_of_classes:
            raise ValueError(
                f"Unexpected model class: {class_value}"
            )

        ordered[:, class_index] = probabilities[:, column_index]

    return ordered


def predict_probabilities(model, X, task, pack):
    """
    Return probabilities ordered as the package's label definitions.

    Binary:
        0 = Benign
        1 = Malware

    Multiclass:
        0 = Benign
        1 = Ransomware
        2 = Spyware
        3 = Trojan
    """

    if task not in {"binary", "multiclass"}:
        raise ValueError(
            "Task must be 'binary' or 'multiclass'."
        )

    kind = pack["kind"]

    labels = (
        pack["labels_binary"]
        if task == "binary"
        else pack["labels_multi"]
    )

    number_of_classes = len(labels)

    model_input = _prepare_model_input(
        X,
        model,
        kind
    )

    # Preserve the feature names expected by sklearn estimators
    # that were originally fitted using a pandas DataFrame.
    if (
        kind == "sklearn"
        and hasattr(model, "feature_names_in_")
    ):
        model_input = pd.DataFrame(
            np.asarray(model_input, dtype=float),
            columns=list(pack["features"])
        )

    raw = _predict_raw(
        model,
        model_input,
        kind
    )

    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)

    if kind == "sklearn":

        probabilities = _reorder_sklearn_probabilities(
            model,
            raw,
            number_of_classes
        )

    else:

        if (
            task == "binary"
            and raw.ndim == 2
            and raw.shape[1] == 1
        ):

            positive = raw[:, 0]

            probabilities = np.column_stack([
                1.0 - positive,
                positive
            ])

        elif (
            raw.ndim == 2
            and raw.shape[1] == number_of_classes
        ):

            probabilities = raw

        else:
            raise ValueError(
                f"Unexpected Keras probability shape for {task}: "
                f"{raw.shape}"
            )

    if probabilities.shape != (
        len(X),
        number_of_classes
    ):
        raise ValueError(
            f"Unexpected probability matrix shape: {probabilities.shape}"
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "The model returned non-finite probabilities."
        )

    if (
        (probabilities < -1e-7).any()
        or (probabilities > 1.0 + 1e-7).any()
    ):
        raise ValueError(
            "The model returned probabilities outside [0, 1]."
        )

    row_sums = probabilities.sum(axis=1)

    if not np.allclose(
        row_sums,
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            "Predicted probabilities do not sum to 1."
        )

    return probabilities


# ---------------------------------------------------------
# 6. Feature dictionary helpers.
# ---------------------------------------------------------

def _feature_description(feature, feature_dictionary=None):
    """Resolve a plain-English description when one is available."""

    if feature_dictionary is None:
        return feature

    if isinstance(feature_dictionary, dict):
        value = feature_dictionary.get(feature, feature)

        if pd.isna(value):
            return feature

        return str(value)

    if isinstance(feature_dictionary, pd.DataFrame):

        columns = {
            str(column).strip().lower(): column
            for column in feature_dictionary.columns
        }

        feature_column = next(
            (
                columns[name]
                for name in [
                    "feature",
                    "feature_name",
                    "column",
                    "name"
                ]
                if name in columns
            ),
            None
        )

        description_column = next(
            (
                columns[name]
                for name in [
                    "description",
                    "meaning",
                    "plain_english",
                    "explanation"
                ]
                if name in columns
            ),
            None
        )

        if (
            feature_column is not None
            and description_column is not None
        ):

            matches = feature_dictionary.loc[
                feature_dictionary[feature_column].astype(str)
                == str(feature),
                description_column
            ]

            if len(matches) > 0 and pd.notna(matches.iloc[0]):
                return str(matches.iloc[0])

    return feature


def _make_explanation(
    features,
    contributions,
    method,
    feature_dictionary=None
):

    contributions = np.asarray(
        contributions,
        dtype=float
    ).reshape(-1)

    if len(contributions) != len(features):
        raise ValueError(
            "Explanation length does not match the feature count."
        )

    explanation = pd.DataFrame({
        "feature": list(features),
        "contribution": contributions,
        "absolute_contribution": np.abs(contributions)
    })

    explanation["description"] = [
        _feature_description(
            feature,
            feature_dictionary
        )
        for feature in features
    ]

    explanation["method"] = method

    return explanation.sort_values(
        "absolute_contribution",
        ascending=False
    ).reset_index(drop=True)


# ---------------------------------------------------------
# 7. Logistic Regression local feature contributions.
# ---------------------------------------------------------

def explain_lr_scaled_record(
    scaled_row,
    pack,
    task,
    class_index,
    feature_dictionary=None
):
    """
    Explain an LR record using:
        contribution = coefficient * scaled feature value.

    Contributions describe the selected class's decision score,
    not a direct probability percentage.
    """

    model_key = (
        "model_binary"
        if task == "binary"
        else "model_multi"
    )

    model = pack[model_key]

    if not hasattr(model, "coef_"):
        raise NotImplementedError(
            "This model does not expose Logistic Regression coefficients."
        )

    classes = list(model.classes_)

    if class_index not in classes:
        raise ValueError(
            f"Class {class_index} is not available in the model."
        )

    class_position = classes.index(class_index)

    if task == "binary" and model.coef_.shape[0] == 1:

        coefficients = model.coef_[0]

        if class_index == 0:
            coefficients = -coefficients

    else:

        coefficients = model.coef_[class_position]

    contributions = (
        np.asarray(scaled_row).reshape(-1)
        * np.asarray(coefficients).reshape(-1)
    )

    return _make_explanation(
        pack["features"],
        contributions,
        "LR coefficient contribution",
        feature_dictionary
    )


# ---------------------------------------------------------
# 8. Random Forest / XGBoost TreeSHAP explanations.
# ---------------------------------------------------------

def _extract_tree_shap_values(
    shap_values,
    class_position,
    number_of_classes,
    number_of_features,
    class_index
):
    """Normalize SHAP's different output formats into one feature vector."""

    invert_binary_output = False

    if hasattr(shap_values, "values"):
        shap_values = shap_values.values

    if isinstance(shap_values, list):

        if len(shap_values) == number_of_classes:
            values = np.asarray(
                shap_values[class_position]
            )

        elif len(shap_values) == 1 and number_of_classes == 2:
            values = np.asarray(shap_values[0])
            invert_binary_output = (class_index == 0)

        else:
            raise ValueError(
                "Unrecognized list-based SHAP output."
            )

    else:
        values = np.asarray(shap_values)

    if values.ndim == 3:

        # Common modern SHAP shape:
        # (samples, features, classes)
        if (
            values.shape[0] == 1
            and values.shape[1] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[2] - 1
            )

            contributions = values[
                0,
                :,
                output_position
            ]

        # Alternative shape:
        # (samples, classes, features)
        elif (
            values.shape[0] == 1
            and values.shape[2] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[1] - 1
            )

            contributions = values[
                0,
                output_position,
                :
            ]

        # Alternative shape:
        # (classes, samples, features)
        elif (
            values.shape[1] == 1
            and values.shape[2] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[0] - 1
            )

            contributions = values[
                output_position,
                0,
                :
            ]

        else:
            raise ValueError(
                f"Unrecognized three-dimensional SHAP shape: "
                f"{values.shape}"
            )

    elif values.ndim == 2:

        if values.shape == (1, number_of_features):
            contributions = values[0]

        elif values.shape == (
            number_of_classes,
            number_of_features
        ):
            contributions = values[class_position]

        elif values.shape == (
            number_of_features,
            number_of_classes
        ):
            contributions = values[:, class_position]

        else:
            raise ValueError(
                f"Unrecognized two-dimensional SHAP shape: "
                f"{values.shape}"
            )

    elif values.ndim == 1:

        contributions = values

        if number_of_classes == 2:
            invert_binary_output = (class_index == 0)

    else:
        raise ValueError(
            f"Unrecognized SHAP output shape: {values.shape}"
        )

    contributions = np.asarray(
        contributions,
        dtype=float
    ).reshape(-1)

    if len(contributions) != number_of_features:
        raise ValueError(
            "SHAP output does not match the number of features."
        )

    if invert_binary_output:
        contributions = -contributions

    return contributions


def explain_tree_record(
    scaled_row,
    pack,
    task,
    class_index,
    feature_dictionary=None
):
    """
    Generate a local TreeSHAP explanation.

    Intended for Random Forest and XGBoost classifiers.
    """

    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "The shap package is required for TreeSHAP explanations."
        ) from exc

    model_key = (
        "model_binary"
        if task == "binary"
        else "model_multi"
    )

    model = pack[model_key]

    if not hasattr(model, "classes_"):
        raise NotImplementedError(
            "The selected tree model does not expose classes_."
        )

    classes = list(model.classes_)

    if class_index not in classes:
        raise ValueError(
            f"Class {class_index} is not available in the model."
        )

    class_position = classes.index(class_index)

    X_one = pd.DataFrame(
        [np.asarray(scaled_row).reshape(-1)],
        columns=pack["features"]
    )

    cache_key = id(model)

    if cache_key not in _TREE_EXPLAINER_CACHE:
        _TREE_EXPLAINER_CACHE[cache_key] = (
            shap.TreeExplainer(model)
        )

    explainer = _TREE_EXPLAINER_CACHE[cache_key]

    try:
        shap_values = explainer.shap_values(X_one)

    except Exception as first_error:

        try:
            shap_values = explainer(X_one)

        except Exception as second_error:
            raise RuntimeError(
                "TreeSHAP could not explain this model. "
                f"First error: {first_error}; "
                f"second error: {second_error}"
            ) from second_error

    contributions = _extract_tree_shap_values(
        shap_values,
        class_position,
        len(classes),
        len(pack["features"]),
        class_index
    )

    return _make_explanation(
        pack["features"],
        contributions,
        "TreeSHAP",
        feature_dictionary
    )


# ---------------------------------------------------------
# 9. CNN / MLP batch occlusion explanations.
# ---------------------------------------------------------

def explain_occlusion_record(
    X_clean,
    scaled_row,
    pack,
    task,
    class_index,
    feature_dictionary=None
):
    """
    Explain one Keras record using feature occlusion.

    Each feature is replaced individually with its training median.
    All feature variants are evaluated in ONE model prediction call.

    contribution =
        original target-class probability
        - probability after replacing the feature with its median.
    """

    if len(X_clean) != 1:
        raise ValueError(
            "Occlusion explanation expects exactly one record."
        )

    model_key = (
        "model_binary"
        if task == "binary"
        else "model_multi"
    )

    model = pack[model_key]

    features = list(pack["features"])
    medians = _get_medians(pack, features)

    # Original record prediction for the target class.
    original_scaled = np.asarray(
        scaled_row,
        dtype=float
    ).reshape(1, -1)

    original_probabilities = predict_probabilities(
        model,
        original_scaled,
        task,
        pack
    )

    if class_index < 0 or class_index >= original_probabilities.shape[1]:
        raise ValueError(
            f"Invalid explanation class index: {class_index}"
        )

    base_probability = float(
        original_probabilities[0, class_index]
    )

    # Create one altered record for each feature.
    # Each altered row contains exactly one median replacement.
    occluded = pd.concat(
        [X_clean] * len(features),
        ignore_index=True
    )

    for feature_position, feature in enumerate(features):

        occluded.loc[
            feature_position,
            feature
        ] = medians[feature]

    # Transform all 55 variants together.
    occluded_scaled = _scale_features(
        occluded,
        pack,
        task=task
    )

    # One batched model prediction call for all variants.
    occluded_probabilities = predict_probabilities(
        model,
        occluded_scaled,
        task,
        pack
    )

    changed_probabilities = (
        occluded_probabilities[:, class_index]
    )

    contributions = (
        base_probability - changed_probabilities
    )

    return _make_explanation(
        features,
        contributions,
        "Median-based feature occlusion",
        feature_dictionary
    )


# ---------------------------------------------------------
# 10. Shared local explanation dispatcher.
# ---------------------------------------------------------

def _explain_prepared_record(
    X_clean,
    scaled_row,
    pack,
    task,
    class_index,
    feature_dictionary=None
):
    """Select the explanation method from the exported model type."""

    if task not in {"binary", "multiclass"}:
        raise ValueError(
            "Task must be 'binary' or 'multiclass'."
        )

    model_key = (
        "model_binary"
        if task == "binary"
        else "model_multi"
    )

    model = pack[model_key]

    # Logistic Regression.
    if hasattr(model, "coef_"):

        return explain_lr_scaled_record(
            scaled_row,
            pack,
            task,
            int(class_index),
            feature_dictionary
        )

    # Tree models: Random Forest and XGBoost.
    if pack["kind"] == "sklearn":

        return explain_tree_record(
            scaled_row,
            pack,
            task,
            int(class_index),
            feature_dictionary
        )

    # Keras models: CNN now, MLP when it arrives.
    if pack["kind"] == "keras":

        return explain_occlusion_record(
            X_clean,
            scaled_row,
            pack,
            task,
            int(class_index),
            feature_dictionary
        )

    raise NotImplementedError(
        f"No explanation method is configured for {pack['kind']}."
    )


def explain_record(
    record,
    pack,
    task="multiclass",
    class_index=1,
    feature_dictionary=None
):
    """
    Generate a local explanation for exactly one input record.

    The record must contain all exported feature columns.
    """

    if isinstance(record, pd.Series):
        record = record.to_frame().T

    if not isinstance(record, pd.DataFrame):
        raise InputDataError(
            "A local explanation requires a pandas DataFrame."
        )

    if len(record) != 1:
        raise InputDataError(
            "A local explanation requires exactly one record."
        )

    X_clean, _, _ = prepare_input_data(
        record,
        pack
    )

    X_scaled = _scale_features(
        X_clean,
        pack,
        task=task
    )

    return _explain_prepared_record(
        X_clean,
        X_scaled[0],
        pack,
        task,
        int(class_index),
        feature_dictionary
    )


# ---------------------------------------------------------
# 11. Main model-independent prediction function.
# ---------------------------------------------------------

def predict_records(
    dataframe,
    pack,
    threshold=0.50,
    feature_dictionary=None,
    explain_all=False
):
    """
    Predict uploaded records using the selected model package.

    Parameters:
        dataframe:
            Input CSV DataFrame.

        pack:
            Loaded standardized model export.

        threshold:
            Malware decision threshold, default 0.50.

        feature_dictionary:
            Optional mapping or DataFrame containing
            feature descriptions.

        explain_all:
            False: predict all records and calculate explanations
                   only when a record is selected in the app.

            True: calculate local explanations for every record.
                  This can be slower for CNN/MLP models.

    Returns:
        predictions
        class_probabilities
        explanations
        cleaned_features
        filled_values
        n_records
        processing_time_ms
        mean_time_per_record_ms
    """

    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        raise ValueError(
            "The malware threshold must be a number."
        )

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "The malware threshold must be between 0 and 1."
        )

    start_time = time.perf_counter()

    # Input validation and median imputation.
    X_clean, filled_count, original_data = prepare_input_data(
        dataframe,
        pack
    )

    # -------------------------------------------------
    # Feature scaling.
    # Preserve the original shared-scaler path for
    # existing models. MLP uses separate task scalers.
    # -------------------------------------------------

    if (
        pack.get("scaler_binary") is None
        and pack.get("scaler_multi") is None
    ):
        X_scaled_shared = _scale_features(
            X_clean,
            pack
        )

        X_scaled_binary = X_scaled_shared
        X_scaled_multi = X_scaled_shared

    else:
        X_scaled_binary = _scale_features(
            X_clean,
            pack,
            task="binary"
        )

        X_scaled_multi = _scale_features(
            X_clean,
            pack,
            task="multiclass"
        )

    # Binary probabilities.
    binary_probabilities = predict_probabilities(
        pack["model_binary"],
        X_scaled_binary,
        "binary",
        pack
    )

    malware_probability = binary_probabilities[:, 1]

    # Adjustable malware threshold.
    malware_flags = (
        malware_probability >= threshold
    )

    # Four-class probabilities for the record inspector.
    multiclass_probabilities = predict_probabilities(
        pack["model_multi"],
        X_scaled_multi,
        "multiclass",
        pack
    )

    labels_binary = list(pack["labels_binary"])
    labels_multi = list(pack["labels_multi"])

    predictions = []
    explanations = []

    for row_position in range(len(X_clean)):

        is_malware = bool(
            malware_flags[row_position]
        )

        if is_malware:

            verdict = labels_binary[1]

            # Select the most likely malware class,
            # excluding Benign (class 0).
            malware_class_probabilities = (
                multiclass_probabilities[
                    row_position,
                    1:
                ]
            )

            predicted_class = (
                int(
                    np.argmax(malware_class_probabilities)
                ) + 1
            )

            predicted_type = labels_multi[predicted_class]

            confidence = float(
                multiclass_probabilities[
                    row_position,
                    predicted_class
                ]
            )

            explanation_task = "multiclass"
            explanation_class = predicted_class

        else:

            verdict = labels_binary[0]
            predicted_class = 0
            predicted_type = labels_multi[0]

            confidence = float(
                1.0 - malware_probability[row_position]
            )

            explanation_task = "binary"
            explanation_class = 0

        # -------------------------------------------------
        # Calculate explanations only when requested.
        #
        # The Streamlit inspector can call explain_record()
        # for the selected row instead of explaining an
        # entire potentially large CSV.
        # -------------------------------------------------

        if explain_all:

            task_scaled = (
                X_scaled_multi
                if explanation_task == "multiclass"
                else X_scaled_binary
            )

            explanation = _explain_prepared_record(
                X_clean.iloc[[row_position]],
                task_scaled[row_position],
                pack,
                explanation_task,
                explanation_class,
                feature_dictionary
            )

            top_three_text = ", ".join(
                explanation.head(3)["description"].astype(str)
            )

            top_five = explanation.head(5)[
                "description"
            ].tolist()

            explanations.append(explanation)

        else:

            explanation = None

            top_three_text = (
                "Select this record for local explanation"
            )

            top_five = []

            explanations.append(None)

        predictions.append({
            "row_id": original_data.index[row_position],
            "verdict": verdict,
            "malware_probability": float(
                malware_probability[row_position]
            ),
            "predicted_type": predicted_type,
            "confidence": confidence,
            "top_3_features": top_three_text,
            "top_5_features": top_five
        })

    prediction_table = pd.DataFrame(
        predictions
    )

    # Always expose the four multiclass probabilities.
    probability_table = pd.DataFrame(
        multiclass_probabilities,
        columns=labels_multi,
        index=original_data.index
    )

    probability_table.index.name = "row_id"

    processing_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    n_records = len(X_clean)

    return {
        "predictions": prediction_table,
        "class_probabilities": probability_table,
        "explanations": explanations,
        "cleaned_features": X_clean,
        "filled_values": filled_count,
        "n_records": n_records,
        "processing_time_ms": float(processing_time_ms),
        "mean_time_per_record_ms": float(
            processing_time_ms / n_records
        ),
        "explain_all": bool(explain_all)
    }

# ---------------------------------------------------------
# 12. Batch explanations for the main results table.
# ---------------------------------------------------------

def _extract_tree_shap_values_batch(
    shap_values,
    class_position,
    number_of_classes,
    number_of_features,
    number_of_records,
    class_index
):
    """
    Normalize common SHAP output formats into:
        (number_of_records, number_of_features)

    Supports older list outputs and modern array/Explanation
    outputs used by TreeExplainer.
    """

    invert_binary_output = False

    if hasattr(shap_values, "values"):
        shap_values = shap_values.values

    if isinstance(shap_values, list):

        if len(shap_values) == number_of_classes:

            values = np.asarray(
                shap_values[class_position]
            )

        elif len(shap_values) == 1 and number_of_classes == 2:

            values = np.asarray(
                shap_values[0]
            )

            invert_binary_output = (class_index == 0)

        else:
            raise ValueError(
                "Unrecognized list-based batch SHAP output."
            )

    else:
        values = np.asarray(shap_values)

    # Modern multiclass formats may contain a class dimension.
    if values.ndim == 3:

        # (records, features, classes)
        if (
            values.shape[0] == number_of_records
            and values.shape[1] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[2] - 1
            )

            contributions = values[
                :,
                :,
                output_position
            ]

        # (records, classes, features)
        elif (
            values.shape[0] == number_of_records
            and values.shape[2] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[1] - 1
            )

            contributions = values[
                :,
                output_position,
                :
            ]

        # (classes, records, features)
        elif (
            values.shape[1] == number_of_records
            and values.shape[2] == number_of_features
        ):

            output_position = min(
                class_position,
                values.shape[0] - 1
            )

            contributions = values[
                output_position,
                :,
                :
            ]

        # (features, records, classes)
        elif (
            values.shape[0] == number_of_features
            and values.shape[1] == number_of_records
        ):

            output_position = min(
                class_position,
                values.shape[2] - 1
            )

            contributions = values[
                :,
                :,
                output_position
            ].T

        else:
            raise ValueError(
                f"Unrecognized batch SHAP shape: {values.shape}"
            )

    elif values.ndim == 2:

        if values.shape == (
            number_of_records,
            number_of_features
        ):

            contributions = values

        elif values.shape == (
            number_of_features,
            number_of_records
        ):

            contributions = values.T

        else:
            raise ValueError(
                f"Unrecognized two-dimensional batch SHAP shape: "
                f"{values.shape}"
            )

    elif values.ndim == 1 and number_of_records == 1:

        contributions = values.reshape(1, -1)

        if number_of_classes == 2:
            invert_binary_output = (class_index == 0)

    else:
        raise ValueError(
            f"Unrecognized batch SHAP dimensions: {values.shape}"
        )

    contributions = np.asarray(
        contributions,
        dtype=float
    )

    if contributions.shape != (
        number_of_records,
        number_of_features
    ):
        raise ValueError(
            "Batch SHAP output does not match the expected dimensions: "
            f"{contributions.shape}"
        )

    if invert_binary_output:
        contributions = -contributions

    if not np.isfinite(contributions).all():
        raise ValueError(
            "TreeSHAP returned non-finite contributions."
        )

    return contributions


# ---------------------------------------------------------
# 13. Explain all uploaded records efficiently.
# ---------------------------------------------------------

def explain_records_top_features(
    X_clean,
    predictions,
    class_probabilities,
    pack,
    feature_dictionary=None,
    top_k=3,
    tree_chunk_size=256,
    keras_chunk_size=32
):
    """
    Generate model-specific top-k local feature explanations
    for every record in an uploaded dataset.

    Methods:
        Logistic Regression:
            Vectorized coefficient * scaled feature value.

        Random Forest / XGBoost:
            TreeSHAP, evaluated in batches.

        CNN / MLP:
            Median-based occlusion, with all feature variants
            for a record chunk evaluated in one model prediction.

    Returns a DataFrame in exactly the same record order as
    the predictions DataFrame.

    This function does not train or modify any model.
    """

    if not isinstance(X_clean, pd.DataFrame):
        raise ValueError(
            "X_clean must be a pandas DataFrame."
        )

    if not isinstance(predictions, pd.DataFrame):
        raise ValueError(
            "predictions must be a pandas DataFrame."
        )

    if len(X_clean) != len(predictions):
        raise ValueError(
            "Feature records and predictions have different lengths."
        )

    if "verdict" not in predictions.columns:
        raise ValueError(
            "The predictions table is missing the verdict column."
        )

    if "predicted_type" not in predictions.columns:
        raise ValueError(
            "The predictions table is missing predicted_type."
        )

    if not 1 <= int(top_k) <= len(pack["features"]):
        raise ValueError(
            "top_k must be between 1 and the number of features."
        )

    if len(X_clean) == 0:
        raise ValueError(
            "Cannot explain an empty dataset."
        )

    features = list(pack["features"])
    n_records = len(X_clean)
    n_features = len(features)

    if list(X_clean.columns) != features:
        raise ValueError(
            "The input features do not match the model export order."
        )

    # Base scaling is required for sklearn explanations.
    # Keras explanations scale each task's occluded records
    # separately using the appropriate task-specific scaler.
    X_scaled = None

    if pack["kind"] == "sklearn":
        X_scaled = _scale_features(
            X_clean,
            pack
        )

    # Determine which model/task/class explains each record.
    groups = {}

    for row_position in range(n_records):

        verdict = str(
            predictions.iloc[row_position]["verdict"]
        )

        if verdict == str(pack["labels_binary"][1]):

            task = "multiclass"

            predicted_type = str(
                predictions.iloc[row_position]["predicted_type"]
            )

            if predicted_type not in pack["labels_multi"]:
                raise ValueError(
                    f"Unknown predicted class: {predicted_type}"
                )

            class_index = list(
                pack["labels_multi"]
            ).index(predicted_type)

            if class_index == 0:
                raise ValueError(
                    "A Malware verdict cannot use Benign "
                    "as the malware-class explanation target."
                )

        elif verdict == str(pack["labels_binary"][0]):

            task = "binary"
            class_index = 0

        else:
            raise ValueError(
                f"Unexpected binary verdict: {verdict}"
            )

        groups.setdefault(
            (task, class_index),
            []
        ).append(row_position)

    # Each record gets one row of feature contributions.
    contributions_matrix = np.zeros(
        (n_records, n_features),
        dtype=float
    )

    medians = _get_medians(
        pack,
        features
    )

    # -----------------------------------------------------
    # A. Logistic Regression: vectorized exact contributions.
    # -----------------------------------------------------

    if pack["kind"] == "sklearn" and (
        hasattr(pack["model_binary"], "coef_")
        and hasattr(pack["model_multi"], "coef_")
    ):

        for (task, class_index), positions in groups.items():

            model_key = (
                "model_binary"
                if task == "binary"
                else "model_multi"
            )

            model = pack[model_key]

            model_classes = list(
                model.classes_
            )

            if class_index not in model_classes:
                raise ValueError(
                    f"Class {class_index} is missing from the LR model."
                )

            class_position = model_classes.index(
                class_index
            )

            if task == "binary" and model.coef_.shape[0] == 1:

                coefficients = model.coef_[0]

                if class_index == 0:
                    coefficients = -coefficients

            else:

                coefficients = model.coef_[
                    class_position
                ]

            contributions_matrix[positions, :] = (
                X_scaled[positions, :]
                * np.asarray(coefficients).reshape(1, -1)
            )

    # -----------------------------------------------------
    # B. Tree models: batch TreeSHAP.
    # -----------------------------------------------------

    elif pack["kind"] == "sklearn":

        try:
            import shap
        except ImportError as exc:
            raise RuntimeError(
                "The shap package is required for TreeSHAP."
            ) from exc

        for (task, class_index), positions in groups.items():

            model_key = (
                "model_binary"
                if task == "binary"
                else "model_multi"
            )

            model = pack[model_key]

            model_classes = list(
                model.classes_
            )

            if class_index not in model_classes:
                raise ValueError(
                    f"Class {class_index} is missing from the tree model."
                )

            class_position = model_classes.index(
                class_index
            )

            cache_key = id(model)

            if cache_key not in _TREE_EXPLAINER_CACHE:
                _TREE_EXPLAINER_CACHE[cache_key] = (
                    shap.TreeExplainer(model)
                )

            explainer = _TREE_EXPLAINER_CACHE[cache_key]

            for start in range(
                0,
                len(positions),
                tree_chunk_size
            ):

                chunk_positions = positions[
                    start:start + tree_chunk_size
                ]

                X_chunk = pd.DataFrame(
                    X_scaled[chunk_positions],
                    columns=features
                )

                try:

                    shap_values = explainer.shap_values(
                        X_chunk
                    )

                except Exception:

                    explanation_object = explainer(
                        X_chunk
                    )

                    shap_values = explanation_object.values

                chunk_contributions = (
                    _extract_tree_shap_values_batch(
                        shap_values,
                        class_position,
                        len(model_classes),
                        n_features,
                        len(chunk_positions),
                        class_index
                    )
                )

                contributions_matrix[
                    chunk_positions,
                    :
                ] = chunk_contributions

    # -----------------------------------------------------
    # C. Keras models: batched median-based occlusion.
    # -----------------------------------------------------

    elif pack["kind"] == "keras":

        for (task, class_index), positions in groups.items():

            model_key = (
                "model_binary"
                if task == "binary"
                else "model_multi"
            )

            model = pack[model_key]

            # Base probability for the selected class.
            if task == "binary":

                malware_probs = pd.to_numeric(
                    predictions.iloc[
                        positions
                    ]["malware_probability"],
                    errors="coerce"
                ).to_numpy(dtype=float)

                if not np.isfinite(malware_probs).all():
                    raise ValueError(
                        "Invalid binary probabilities for occlusion."
                    )

                if class_index == 0:
                    base_probabilities = 1.0 - malware_probs
                else:
                    base_probabilities = malware_probs

            else:

                base_probabilities = (
                    class_probabilities.iloc[
                        positions,
                        class_index
                    ].to_numpy(dtype=float)
                )

            X_group = X_clean.iloc[
                positions
            ]

            for start in range(
                0,
                len(positions),
                keras_chunk_size
            ):

                chunk_positions = positions[
                    start:start + keras_chunk_size
                ]

                local_start = start

                chunk_base_probabilities = (
                    base_probabilities[
                        local_start:local_start + len(chunk_positions)
                    ]
                )

                raw_chunk = X_clean.iloc[
                    chunk_positions
                ].to_numpy(dtype=float)

                chunk_size = len(chunk_positions)

                # Repeat each original record once for every feature.
                # Each repeated row will have exactly one feature
                # replaced by its training median.
                occluded = np.repeat(
                    raw_chunk,
                    repeats=n_features,
                    axis=0
                )

                # For record i and feature j, replace column j
                # in row i*n_features + j.
                row_positions = np.arange(
                    chunk_size * n_features
                )

                feature_positions = np.tile(
                    np.arange(n_features),
                    chunk_size
                )

                occluded[
                    row_positions,
                    feature_positions
                ] = np.tile(
                    medians.to_numpy(dtype=float),
                    chunk_size
                )

                occluded_df = pd.DataFrame(
                    occluded,
                    columns=features
                )

                occluded_scaled = _scale_features(
                    occluded_df,
                    pack,
                    task=task
                )

                # One prediction call for all feature variants
                # in this chunk.
                occluded_probabilities = predict_probabilities(
                    model,
                    occluded_scaled,
                    task,
                    pack
                )

                altered_target_probabilities = (
                    occluded_probabilities[
                        :,
                        class_index
                    ].reshape(
                        chunk_size,
                        n_features
                    )
                )

                chunk_contributions = (
                    chunk_base_probabilities.reshape(-1, 1)
                    - altered_target_probabilities
                )

                contributions_matrix[
                    chunk_positions,
                    :
                ] = chunk_contributions

    else:

        raise NotImplementedError(
            f"Unsupported model kind: {pack['kind']}"
        )

    if not np.isfinite(contributions_matrix).all():
        raise ValueError(
            "The batch explanation generated non-finite contributions."
        )

    # -----------------------------------------------------
    # D. Extract each record's top-k features.
    # -----------------------------------------------------

    output_rows = []

    for row_position in range(n_records):

        row_contributions = contributions_matrix[
            row_position
        ]

        top_positions = np.argsort(
            np.abs(row_contributions)
        )[::-1][:int(top_k)]

        top_features = [
            features[position]
            for position in top_positions
        ]

        top_descriptions = [
            _feature_description(
                feature,
                feature_dictionary
            )
            for feature in top_features
        ]

        if "row_id" in predictions.columns:
            row_id = predictions.iloc[row_position]["row_id"]
        else:
            row_id = row_position

        output_rows.append({
            "row_id": row_id,
            "top_feature_codes": ", ".join(top_features),
            "top_3_features": ", ".join(top_descriptions),
            "top_3_contributions": [
                float(row_contributions[position])
                for position in top_positions
            ],
            "explanation_method": (
                "LR coefficient contribution"
                if pack["kind"] == "sklearn"
                and hasattr(pack["model_binary"], "coef_")
                else (
                    "TreeSHAP"
                    if pack["kind"] == "sklearn"
                    else "Median-based feature occlusion"
                )
            )
        })

    return pd.DataFrame(
        output_rows
    )

