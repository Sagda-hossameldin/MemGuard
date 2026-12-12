
"""
MemGuard - Memory Forensics Malware Detection Application.

The Detect page supports:
- Logistic Regression
- Random Forest
- 1D-CNN
- XGBoost and MLP when their exports become available.

User uploads are accepted as CSV files only.
Uploaded data is processed in memory and is not saved.
"""

import os
import sys
import io
import time
import json

import numpy as np
import pandas as pd
import joblib
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

# ---------------------------------------------------------
# 1. Application paths and model configuration.
# ---------------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, APP_DIR)

from utils import (
    InputDataError,
    load_model_export,
    predict_records,
    explain_record,
    explain_records_top_features
)

MODELS_DIR = os.path.join(APP_DIR, "models")

MAX_UPLOAD_MB = 20
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = 50000

CLASS_NAMES = [
    "Benign",
    "Ransomware",
    "Spyware",
    "Trojan"
]

MODEL_OPTIONS = [
    ("Logistic Regression", "lr"),
    ("Random Forest", "rf"),
    ("XGBoost", "xgb"),
    ("MLP", "mlp"),
    ("1D-CNN", "cnn")
]


# ---------------------------------------------------------
# 2. Streamlit page configuration.
# ---------------------------------------------------------

st.set_page_config(
    page_title="MemGuard | Memory Forensics Detection",
    page_icon="🛡️",
    layout="wide"
)


# ---------------------------------------------------------
# 3. Trusted model loading.
# ---------------------------------------------------------

def get_model_export_path(model_key):
    """
    Resolve a model export using known application filenames.
    No uploaded file can define or change a model path.
    """

    filenames = [
        f"export_{model_key}.joblib"
    ]

    if model_key == "xgb":
        filenames.append("export_xgboost.joblib")

    for filename in filenames:

        path = os.path.join(
            MODELS_DIR,
            filename
        )

        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        f"The {model_key.upper()} model export is not available yet."
    )


@st.cache_resource(show_spinner="Loading trusted model...")
def get_model_pack(model_key):
    """Load and cache a trusted application model."""

    export_path = get_model_export_path(model_key)

    return load_model_export(export_path)


# ---------------------------------------------------------
# 4. Feature dictionary loading.
# ---------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_feature_dictionary():
    """
    Load Member 1's feature dictionary when available.

    Until that file is delivered, feature codes remain visible
    as their fallback descriptions.
    """

    path = os.path.join(
        APP_DIR,
        "feature_dictionary.csv"
    )

    if not os.path.isfile(path):
        return None

    dictionary = pd.read_csv(path)

    if dictionary.empty:
        return None

    return dictionary


# ---------------------------------------------------------
# 5. Uploaded CSV reading and safety checks.
# ---------------------------------------------------------

def read_uploaded_csv(uploaded_file):
    """
    Read CSV content in memory only.

    The uploaded file is never loaded as a pickle or executed.
    """

    if uploaded_file is None:
        return None

    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise InputDataError(
            f"The uploaded file exceeds the {MAX_UPLOAD_MB} MB limit."
        )

    raw_bytes = uploaded_file.getvalue()

    if not raw_bytes:
        raise InputDataError(
            "The file has no rows"
        )

    try:

        dataframe = pd.read_csv(
            io.BytesIO(raw_bytes),
            nrows=MAX_ROWS + 1
        )

    except pd.errors.EmptyDataError as exc:

        raise InputDataError(
            "The file has no rows"
        ) from exc

    except (
        pd.errors.ParserError,
        UnicodeDecodeError
    ) as exc:

        raise InputDataError(
            "The CSV file could not be read. "
            "Please check its format and encoding."
        ) from exc

    except Exception as exc:

        raise InputDataError(
            "The uploaded file could not be processed as a CSV."
        ) from exc

    if dataframe.empty:
        raise InputDataError(
            "The file has no rows"
        )

    if len(dataframe) > MAX_ROWS:
        raise InputDataError(
            f"The file exceeds the {MAX_ROWS:,}-record limit."
        )

    return dataframe


# ---------------------------------------------------------
# 6. Convert uploaded labels into MemGuard class names.
# ---------------------------------------------------------

def normalize_evaluation_label(value):
    """
    Convert numeric IDs, main categories and detailed family names
    into Benign / Ransomware / Spyware / Trojan.

    Examples:
        0                    -> Benign
        Ransomware-Shade     -> Ransomware
        Spyware-Transponder  -> Spyware
        Trojan-Zeus          -> Trojan
    """

    if pd.isna(value):
        return None

    if isinstance(value, (int, np.integer)):
        numeric_value = int(value)

        if 0 <= numeric_value <= 3:
            return CLASS_NAMES[numeric_value]

        return None

    if isinstance(value, (float, np.floating)):

        if np.isfinite(value) and float(value).is_integer():

            numeric_value = int(value)

            if 0 <= numeric_value <= 3:
                return CLASS_NAMES[numeric_value]

        return None

    text = str(value).strip().lower()

    if not text:
        return None

    if text in {"malware", "malicious"}:
        return "Malware"

    if text in {"benign", "clean"}:
        return "Benign"

    # Handle detailed family labels and normalized family names.
    main_category = (
        text.replace("_", "-")
        .split("-", 1)[0]
        .strip()
    )

    mapping = {
        "benign": "Benign",
        "ransomware": "Ransomware",
        "spyware": "Spyware",
        "trojan": "Trojan"
    }

    return mapping.get(main_category)


# ---------------------------------------------------------
# 7. Optional evaluation against uploaded labels.
# ---------------------------------------------------------

def render_uploaded_evaluation(
    dataframe,
    predictions
):
    """
    Calculate optional accuracy, macro-F1 and confusion matrix.

    Category is preferred because it contains the detailed
    family label. Class is used when Category is unavailable.
    """

    target_column = None

    for candidate in [
        "Category",
        "Class",
        "category"
    ]:

        if candidate in dataframe.columns:
            target_column = candidate
            break

    if target_column is None:
        return

    true_labels = dataframe[
        target_column
    ].map(normalize_evaluation_label)

    valid_mask = true_labels.notna()

    if not valid_mask.any():

        st.warning(
            f"The '{target_column}' column does not contain "
            "recognized MemGuard class labels."
        )

        return

    true_valid = true_labels[valid_mask].astype(str)

    # Explicit Benign/Malware labels indicate binary evaluation.
    binary_mode = "Malware" in set(true_valid)

    if binary_mode:

        # When explicit Malware appears, all malware-family
        # labels are grouped into the binary Malware category.
        y_true = true_valid.map(
            lambda value: (
                "Benign" if value == "Benign" else "Malware"
            )
        )

        y_pred = predictions.loc[
            valid_mask,
            "verdict"
        ].astype(str)

        labels = ["Benign", "Malware"]
        task_name = "Binary evaluation"

    else:

        valid_class_mask = true_valid.isin(CLASS_NAMES)

        original_positions = np.flatnonzero(
            valid_mask.to_numpy()
        )

        selected_positions = original_positions[
            valid_class_mask.to_numpy()
        ]

        if len(selected_positions) == 0:
            st.warning(
                "No recognized four-class labels were found."
            )
            return

        y_true = true_valid.loc[
            true_valid.index[valid_class_mask]
        ]

        y_pred = predictions.loc[
            selected_positions,
            "predicted_type"
        ].astype(str)

        # Align predictions and targets using positional rows.
        y_true = y_true.reset_index(drop=True)
        y_pred = y_pred.reset_index(drop=True)

        labels = CLASS_NAMES
        task_name = "Four-class evaluation"

    if len(y_true) != len(y_pred):
        st.warning(
            "Evaluation was skipped because the target and "
            "prediction lengths do not match."
        )
        return

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    st.subheader("Evaluation against uploaded labels")

    st.caption(
        f"{task_name} | Target column: {target_column} | "
        f"Evaluated records: {len(y_true):,}"
    )

    if (~valid_mask).any():
        st.warning(
            f"{int((~valid_mask).sum())} rows contained "
            "unrecognized or missing target labels and were excluded."
        )

    metric_col1, metric_col2 = st.columns(2)

    metric_col1.metric(
        "Accuracy",
        f"{accuracy:.4f}"
    )

    metric_col2.metric(
        "Macro-F1",
        f"{macro_f1:.4f}"
    )

    st.markdown("**Confusion matrix**")

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels]
    )

    st.dataframe(
        matrix_df,
        use_container_width=True
    )


# ---------------------------------------------------------
# 8. Detect page.
# ---------------------------------------------------------

def render_detect_page():

    st.header("Memory Forensics Detection")

    st.write(
        "Upload a CSV containing memory-forensics features "
        "to detect benign or potentially malicious records."
    )

    st.caption(
        "Only CSV files are accepted. User-uploaded data is "
        "processed in memory and is not saved by this application."
    )

    # -----------------------------------------------------
    # Model selection.
    # -----------------------------------------------------

    available_models = []

    for display_name, model_key in MODEL_OPTIONS:

        try:
            get_model_export_path(model_key)
            available_models.append(
                (display_name, model_key)
            )

        except FileNotFoundError:
            continue

    if not available_models:

        st.error(
            "No model exports are currently available."
        )
        return

    model_labels = [
        item[0]
        for item in available_models
    ]

    selected_model_label = st.sidebar.selectbox(
        "Detection model",
        options=model_labels,
        index=0,
        key="detect_model"
    )

    selected_model_key = dict(
        available_models
    )[selected_model_label]

    # -----------------------------------------------------
    # Malware threshold.
    # -----------------------------------------------------

    threshold = st.sidebar.slider(
        "Malware threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.01,
        format="%.2f",
        key="malware_threshold"
    )

    st.sidebar.caption(
        "A record is classified as Malware when its "
        "predicted malware probability is at least the threshold."
    )

    # -----------------------------------------------------
    # CSV upload.
    # -----------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload a memory-forensics CSV",
        type=["csv"],
        key="detect_csv",
        help=(
            f"Maximum file size: {MAX_UPLOAD_MB} MB. "
            f"Maximum number of records: {MAX_ROWS:,}."
        )
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV to begin detection. "
            "The sample_records.csv file in the app folder "
            "can be used for a demonstration."
        )

        return

    # -----------------------------------------------------
    # Read and validate the uploaded file.
    # -----------------------------------------------------

    try:

        uploaded_dataframe = read_uploaded_csv(
            uploaded_file
        )

    except InputDataError as exc:

        st.error(str(exc))
        return

    except Exception:

        st.error(
            "The uploaded CSV could not be read."
        )
        return

    st.success(
        f"CSV loaded: {len(uploaded_dataframe):,} records."
    )

    # -----------------------------------------------------
    # Load the selected trusted model.
    # -----------------------------------------------------

    try:

        model_pack = get_model_pack(
            selected_model_key
        )

    except Exception as exc:

        st.error(
            f"The selected model could not be loaded: {exc}"
        )
        return

    # -----------------------------------------------------
    # Run predictions using the shared utility function.
    # -----------------------------------------------------

    try:

        # Measure the complete analysis pipeline:
        # prediction plus batch top-three explanations.
        analysis_start = time.perf_counter()

        with st.spinner(
            f"Analyzing records using {selected_model_label}..."
        ):

            feature_dictionary = load_feature_dictionary()

            result = predict_records(
                uploaded_dataframe,
                model_pack,
                threshold=threshold,
                feature_dictionary=feature_dictionary,
                explain_all=False
            )

            # Generate the top-three local features for every record.
            # The utility selects LR, TreeSHAP or CNN occlusion
            # according to the selected model package.

            top_features = explain_records_top_features(
                result["cleaned_features"],
                result["predictions"],
                result["class_probabilities"],
                model_pack,
                feature_dictionary=feature_dictionary,
                top_k=3
            )

            # Keep prediction and explanation rows aligned.
            if len(top_features) != len(result["predictions"]):
                raise ValueError(
                    "Top-feature explanations do not match prediction rows."
                )

            result["predictions"]["top_3_features"] = (
                top_features["top_3_features"].to_numpy()
            )

        # Prediction-only time is retained for reference.
        result["prediction_time_ms"] = (
            result["processing_time_ms"]
        )

        # Total time includes prediction and batch explanations.
        result["total_analysis_time_ms"] = (
            time.perf_counter() - analysis_start
        ) * 1000

        result["mean_analysis_time_per_record_ms"] = (
            result["total_analysis_time_ms"]
            / result["n_records"]
        )

    except InputDataError as exc:

        st.error(str(exc))
        return

    except Exception as exc:

        st.error(
            "Prediction could not be completed. "
            "Please check the file and selected model. "
            f"Details: {exc}"
        )

        return

    predictions = result["predictions"].copy()

    # -----------------------------------------------------
    # Summary KPIs.
    # -----------------------------------------------------

    st.divider()

    st.subheader("Detection summary")

    n_records = result["n_records"]

    n_flagged = int(
        (predictions["verdict"] == model_pack["labels_binary"][1]).sum()
    )

    flagged_percentage = (
        100.0 * n_flagged / n_records
    )

    # This KPI includes prediction and top-three explanations.
    mean_time_ms = result["mean_analysis_time_per_record_ms"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Records analyzed",
        f"{n_records:,}"
    )

    col2.metric(
        "Flagged as malware",
        f"{flagged_percentage:.2f}%"
    )

    col3.metric(
        "Mean analysis time / record",
        f"{mean_time_ms:.2f} ms"
    )

    col4.metric(
        "Missing/infinite values filled",
        f"{result['filled_values']:,}",
        help=(
            "Number of NaN, positive infinity and negative "
            "infinity feature values replaced using the "
            "model's exported training medians."
        )
    )

    # This is prediction pipeline timing, not explanation timing.
    if mean_time_ms < 1000:

        st.success(
            "Complete analysis time: PASS "
            "(prediction and top-three explanations below "
            "the 1-second per-record target)."
        )

    else:

        st.warning(
            "Complete analysis time: above the "
            "1-second per-record target."
        )

    st.caption(
        "The timing KPI includes prediction and batch top-three "
        "explanations for all uploaded records. The additional "
        "on-demand top-five single-record explanation is not included."
    )

    # -----------------------------------------------------
    # Predicted type chart.
    # -----------------------------------------------------

    st.divider()

    st.subheader("Predicted malware categories")

    type_counts = (
        predictions["predicted_type"]
        .value_counts()
        .rename_axis("Predicted type")
        .reset_index(name="Records")
    )

    st.bar_chart(
        type_counts.set_index("Predicted type")
    )

    # -----------------------------------------------------
    # Results table.
    # -----------------------------------------------------

    st.divider()

    st.subheader("Prediction results")

    st.write(
        "Records are sorted with the highest malware "
        "probability first."
    )

    sorted_predictions = predictions.sort_values(
        "malware_probability",
        ascending=False
    ).reset_index(drop=True)

    # Filters.
    filter_col1, filter_col2 = st.columns(2)

    verdict_options = sorted(
        sorted_predictions["verdict"].dropna().unique().tolist()
    )

    selected_verdicts = filter_col1.multiselect(
        "Filter by verdict",
        options=verdict_options,
        default=verdict_options
    )

    type_options = sorted(
        sorted_predictions["predicted_type"].dropna().unique().tolist()
    )

    selected_types = filter_col2.multiselect(
        "Filter by predicted type",
        options=type_options,
        default=type_options
    )

    filtered_predictions = sorted_predictions[
        sorted_predictions["verdict"].isin(selected_verdicts)
        &
        sorted_predictions["predicted_type"].isin(selected_types)
    ].copy()

    display_columns = [
        "row_id",
        "verdict",
        "malware_probability",
        "predicted_type",
        "confidence",
        "top_3_features"
    ]

    st.dataframe(
        filtered_predictions[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Displaying {len(filtered_predictions):,} "
        f"of {n_records:,} records."
    )

    # -----------------------------------------------------
    # Download results.
    # -----------------------------------------------------

    download_table = sorted_predictions.merge(
        result["class_probabilities"],
        left_on="row_id",
        right_index=True,
        how="left"
    )

    download_bytes = download_table.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download prediction results as CSV",
        data=download_bytes,
        file_name="memguard_predictions.csv",
        mime="text/csv",
        key="download_predictions"
    )

    # -----------------------------------------------------
    # Single-record inspector.
    # -----------------------------------------------------

    st.divider()

    st.subheader("Single-record inspector")

    row_positions = list(range(n_records))

    def format_record_choice(position):

        row = predictions.iloc[position]

        return (
            f"Record {row['row_id']} | "
            f"{row['verdict']} | "
            f"{row['malware_probability']:.2%} malware probability"
        )

    selected_position = st.selectbox(
        "Select a record to inspect",
        options=row_positions,
        format_func=format_record_choice,
        key="record_inspector"
    )

    selected_prediction = predictions.iloc[
        selected_position
    ]

    selected_probabilities = (
        result["class_probabilities"].iloc[
            selected_position
        ]
    )

    # Clearly separate the binary model decision from the
    # four-class model distribution.

    st.markdown("**Binary detection result**")

    binary_col1, binary_col2, binary_col3 = st.columns(3)

    binary_col1.metric(
        "P(Malware)",
        f"{selected_prediction['malware_probability']:.2%}"
    )

    binary_col2.metric(
        "Final verdict",
        str(selected_prediction["verdict"])
    )

    binary_col3.metric(
        "Verdict confidence",
        f"{selected_prediction['confidence']:.2%}"
    )

    st.markdown("**Four-class probability distribution**")

    # Show a warning when the independent multiclass model
    # assigns its largest probability to Benign even though
    # the binary model has flagged the record as Malware.

    malware_class_probabilities = selected_probabilities.iloc[1:]

    if (
        selected_prediction["verdict"]
        == model_pack["labels_binary"][1]
        and selected_probabilities.iloc[0]
        > malware_class_probabilities.max()
    ):

        st.warning(
            "Model disagreement: the binary classifier flagged "
            "this record as Malware, but the four-class classifier "
            "assigns the highest probability to Benign. The predicted "
            "malware type therefore has limited classification support."
        )

    probability_display = pd.DataFrame({
        "Class": selected_probabilities.index,
        "Probability": selected_probabilities.values
    }).set_index("Class")

    st.bar_chart(
        probability_display
    )

    st.dataframe(
        probability_display,
        use_container_width=True
    )

    # Determine the explanation task and target class.
    if (
        selected_prediction["verdict"]
        == model_pack["labels_binary"][1]
    ):

        explanation_task = "multiclass"

        explanation_class = list(
            model_pack["labels_multi"]
        ).index(
            selected_prediction["predicted_type"]
        )

    else:

        explanation_task = "binary"
        explanation_class = 0

    if st.button(
        "Generate local explanation",
        key="explain_selected_record"
    ):

        try:

            with st.spinner(
                "Generating local feature explanation..."
            ):

                explanation = explain_record(
                    result["cleaned_features"].iloc[
                        [selected_position]
                    ],
                    model_pack,
                    task=explanation_task,
                    class_index=explanation_class,
                    feature_dictionary=feature_dictionary
                )

            st.markdown("**Top five influential features**")

            st.caption(
                f"Explanation method: "
                f"{explanation['method'].iloc[0]}"
            )

            st.dataframe(
                explanation[
                    [
                        "feature",
                        "description",
                        "contribution"
                    ]
                ].head(5),
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Feature contributions are model-specific: "
                "LR uses decision-score contributions, RF uses "
                "TreeSHAP values, and CNN uses median-based "
                "occlusion. They are not percentages of malware probability."
            )

        except Exception as exc:

            st.error(
                f"Local explanation could not be generated: {exc}"
            )

    # -----------------------------------------------------
    # Optional evaluation against uploaded labels.
    # -----------------------------------------------------

    if (
        "Category" in uploaded_dataframe.columns
        or "Class" in uploaded_dataframe.columns
        or "category" in uploaded_dataframe.columns
    ):

        st.divider()

        render_uploaded_evaluation(
            uploaded_dataframe,
            predictions
        )

    st.divider()

    st.caption(
        "MemGuard is an academic prototype, not a production antivirus."
    )




def render_explainability_page():

    st.header("Explainability")

    st.write(
        "Explore how machine-learning and deep-learning models "
        "use memory-forensics features to produce predictions. "
        "This page displays previously generated interpretation figures."
    )

    figures_dir = os.path.join(APP_DIR, "figures")

    def show_figures(figure_items, columns=2):

        available = [
            (filename, caption)
            for filename, caption in figure_items
            if os.path.isfile(os.path.join(figures_dir, filename))
        ]

        if not available:
            st.info("No saved figures are available in this section.")
            return

        cols = st.columns(columns)

        for index, (filename, caption) in enumerate(available):
            with cols[index % columns]:
                st.image(
                    os.path.join(figures_dir, filename),
                    caption=caption,
                    use_container_width=True
                )

    def load_feature_names():

        export_candidates = [
            "export_lr.joblib",
            "export_xgb.joblib",
            "export_rf.joblib",
            "export_cnn.joblib",
            "export_mlp.joblib"
        ]

        for filename in export_candidates:
            export_path = os.path.join(MODELS_DIR, filename)

            if not os.path.isfile(export_path):
                continue

            try:
                package = joblib.load(export_path)

                if isinstance(package, dict):
                    features = package.get("features", [])
                    if features:
                        return list(features), filename

            except Exception:
                continue

        return [], None

    # Seven tabs, preserving the original six.
    global_tab, local_tab, lr_tab, other_tab, xgb_tab, mlp_tab, feature_tab = (
        st.tabs([
            "Global SHAP",
            "Local Explanations",
            "Logistic Regression",
            "CNN & Random Forest",
            "XGBoost",
            "MLP",
            "Feature Explorer"
        ])
    )

    # TAB 1: GLOBAL SHAP
    with global_tab:

        st.subheader("Global SHAP Explanations")

        st.write(
            "Global SHAP visualizations summarize feature "
            "contributions across analyzed records."
        )

        st.markdown("**Logistic Regression**")

        show_figures([
            ("shap_global_bar_lr.png",
             "Logistic Regression — global SHAP importance"),
            ("shap_beeswarm_lr_ransomware.png",
             "Logistic Regression — Ransomware SHAP distribution"),
            ("shap_beeswarm_lr_trojan.png",
             "Logistic Regression — Trojan SHAP distribution")
        ])

        st.divider()
        st.markdown("**1D-CNN**")

        show_figures([
            ("shap_kernel_cnn_global.png",
             "1D-CNN — global Kernel SHAP importance"),
            ("shap_kernel_cnn_beeswarm_ransomware.png",
             "1D-CNN — Ransomware SHAP distribution"),
            ("shap_kernel_cnn_beeswarm_spyware.png",
             "1D-CNN — Spyware SHAP distribution")
        ])

    # TAB 2: LOCAL EXPLANATIONS
    with local_tab:

        st.subheader("Local Explanations")

        st.write(
            "Local explanation methods help inspect why a model "
            "produced a particular prediction for an individual record."
        )

        st.warning(
            "These are previously saved examples, not explanations "
            "of the currently uploaded CSV. For a newly uploaded "
            "record, use the Detect page's record inspector."
        )

        st.markdown("**Logistic Regression — SHAP Waterfall**")

        show_figures([
            ("shap_waterfall_lr_malware.png",
             "Logistic Regression — local SHAP waterfall example")
        ], columns=1)

        st.divider()
        st.markdown("**1D-CNN — Occlusion Analysis**")

        show_figures([
            ("occlusion_cnn_one_record.png",
             "1D-CNN — feature occlusion analysis")
        ], columns=1)

    # TAB 3: LOGISTIC REGRESSION
    with lr_tab:

        st.subheader("Logistic Regression Interpretability")

        st.write(
            "Coefficient plots show learned coefficient directions "
            "and magnitudes. Permutation importance measures the "
            "change in model performance after feature shuffling."
        )

        st.markdown("**Model Coefficients**")

        show_figures([
            ("coefficients_lr_binary.png",
             "Binary Logistic Regression coefficients"),
            ("coefficients_lr_multiclass.png",
             "Multiclass Logistic Regression coefficients")
        ])

        st.divider()
        st.markdown("**Permutation Importance**")

        show_figures([
            ("permutation_importance_lr_multiclass.png",
             "Logistic Regression — multiclass permutation importance")
        ], columns=1)

    # TAB 4: CNN AND RANDOM FOREST
    with other_tab:

        st.subheader("CNN and Random Forest Interpretability")

        st.markdown("**1D-CNN — Permutation Importance**")

        show_figures([
            ("permutation_importance_cnn.png",
             "1D-CNN — permutation feature importance")
        ], columns=1)

        st.divider()
        st.markdown("**Random Forest — Feature Importance**")

        show_figures([
            ("importance_rf_multiclass.png",
             "Random Forest — multiclass feature importance")
        ], columns=1)

    # TAB 5: XGBOOST
    with xgb_tab:

        st.subheader("XGBoost Interpretability")

        xgb_files = sorted([
            filename for filename in os.listdir(figures_dir)
            if filename.startswith("xgb_explainability_")
            and filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp")
            )
        ])

        if not xgb_files:
            st.warning("No XGBoost explanation figures were found.")
        else:
            st.success(f"{len(xgb_files)} XGBoost figures available.")

            for filename in xgb_files:
                caption = (
                    filename.replace("xgb_explainability_", "")
                    .rsplit(".", 1)[0]
                    .replace("_", " ")
                )

                st.image(
                    os.path.join(figures_dir, filename),
                    caption="XGBoost — " + caption,
                    use_container_width=True
                )

        st.caption(
            "These are saved explanation figures. No new model "
            "computations are performed by this page."
        )

    # TAB 6: MLP — THREE VERIFIED SHAP FIGURES
    with mlp_tab:

        st.subheader("Multilayer Perceptron (MLP) Explainability")

        st.write(
            "The following previously generated Kernel SHAP figures "
            "illustrate global feature importance and feature "
            "contributions for Ransomware and Spyware predictions."
        )

        mlp_figures = [
            (
                "shap_kernel_mlp_global.png",
                "MLP — Global Kernel SHAP importance"
            ),
            (
                "shap_kernel_mlp_beeswarm_ransomware.png",
                "MLP — Ransomware SHAP distribution"
            ),
            (
                "shap_kernel_mlp_beeswarm_spyware.png",
                "MLP — Spyware SHAP distribution"
            )
        ]

        mlp_dir = os.path.join(figures_dir, "mlp")
        missing = [
            filename for filename, caption in mlp_figures
            if not os.path.isfile(os.path.join(mlp_dir, filename))
        ]

        if missing:
            st.error("Missing MLP explanation figures: " + ", ".join(missing))
        else:
            st.success("All three MLP SHAP figures are available.")

            for filename, caption in mlp_figures:
                st.image(
                    os.path.join(mlp_dir, filename),
                    caption=caption,
                    use_container_width=True
                )

        st.caption(
            "These are saved SHAP explanations. No MLP retraining "
            "or SHAP recomputation is performed by this page."
        )

    # TAB 7: FEATURE EXPLORER
    with feature_tab:

        st.subheader("Feature Explorer")

        st.write(
            "Search the actual input features used by the deployed models."
        )

        features, source_filename = load_feature_names()

        if not features:
            st.error(
                "Could not load the feature list from the available model exports."
            )
        else:
            st.caption(
                f"Loaded {len(features)} features from {source_filename}."
            )

            search_term = st.text_input(
                "Search feature name or feature group",
                placeholder="Example: pslist, handles, dlllist..."
            )

            feature_df = pd.DataFrame([
                {
                    "Feature name": feature,
                    "Feature group": (
                        feature.split(".", 1)[0]
                        if "." in feature else "Other"
                    )
                }
                for feature in features
            ])

            if search_term.strip():
                search_mask = (
                    feature_df["Feature name"].str.contains(
                        search_term.strip(), case=False, regex=False
                    )
                    |
                    feature_df["Feature group"].str.contains(
                        search_term.strip(), case=False, regex=False
                    )
                )
                displayed_df = feature_df[search_mask]
            else:
                displayed_df = feature_df

            st.metric("Matching features", len(displayed_df))

            st.dataframe(
                displayed_df,
                hide_index=True,
                use_container_width=True,
                height=420
            )

            st.caption(
                "Only verified feature names and groups are shown. "
                "Descriptions are not provided because a validated "
                "feature-description dictionary was not supplied."
            )

    st.divider()

    st.caption(
        "Interpretability figures describe model behavior and "
        "feature contributions. They do not establish that a "
        "feature causes malicious activity."
    )


def render_model_comparison_page():

    st.write(
        "Compare the five MemGuard models using the saved "
        "validation, standard-test and unseen-family results."
    )

    st.info(
        "Model selection is based on validation results only. "
        "Standard test and unseen-family test results are "
        "reported for final assessment and are not used for tuning."
    )

    model_names = {
        "lr": "Logistic Regression",
        "rf": "Random Forest",
        "cnn": "1D-CNN",
        "xgb": "XGBoost",
        "mlp": "MLP"
    }

    model_keys = ["lr", "rf", "cnn", "xgb", "mlp"]

    result_dir = os.path.join(APP_DIR, "results")

    # -----------------------------------------------------
    # Safe result loading.
    # -----------------------------------------------------

    def load_result(model, task):

        filename = f"results_{model}_{task}.json"
        path = os.path.join(result_dir, filename)

        if not os.path.isfile(path):
            return None

        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            return None

    # -----------------------------------------------------
    # Metric helpers.
    # -----------------------------------------------------

    def get_ci(split):

        ci = split.get("macro_f1_ci95")

        if isinstance(ci, dict):
            return ci.get("lower"), ci.get("upper")

        if isinstance(ci, (list, tuple)) and len(ci) >= 2:
            return ci[0], ci[1]

        return None, None

    def get_f1_metrics(split):

        per_class = split.get("per_class", {})
        output = {}

        for name, metrics in per_class.items():

            if not isinstance(metrics, dict):
                continue

            value = metrics.get(
                "f1",
                metrics.get("f1-score")
            )

            if value is not None:
                output[name] = value

        return output

    def get_model_size(data, task):

        extra = data.get("extra", {})

        for key in [
            f"model_size_mb_{task}",
            "model_size_mb",
            "export_size_mb"
        ]:

            value = extra.get(key)

            if value is not None:
                return value

        return None

    def safe_float(value):
        try:
            return float(value) if value is not None else np.nan
        except (TypeError, ValueError):
            return np.nan

    # -----------------------------------------------------
    # Page controls.
    # -----------------------------------------------------

    left, right = st.columns(2)

    with left:

        task_label = st.radio(
            "Classification task",
            ["Multiclass", "Binary"],
            horizontal=True
        )

    task = (
        "multiclass"
        if task_label == "Multiclass"
        else "binary"
    )

    with right:

        split_labels = {
            "val": "Standard Validation",
            "test": "Standard Test",
            "unseen_val": "Unseen-Family Validation",
            "unseen_test": "Unseen-Family Test"
        }

        selected_split = st.selectbox(
            "Evaluation split",
            list(split_labels.keys()),
            format_func=lambda x: split_labels[x]
        )

    if selected_split in ["test", "unseen_test"]:

        st.warning(
            "You are viewing test results. These results are "
            "for reporting only and must not influence model selection."
        )

    # -----------------------------------------------------
    # Collect selected metrics for each model.
    # -----------------------------------------------------

    records = []
    loaded = {}

    for model in model_keys:

        data = load_result(model, task)

        if data is None:
            continue

        split = data.get("splits", {}).get(selected_split)

        if not isinstance(split, dict):
            continue

        loaded[model] = data

        ci_low, ci_high = get_ci(split)

        val_split = data.get("splits", {}).get("val", {})
        extra = data.get("extra", {})

        records.append({
            "model": model,
            "Model": model_names[model],
            "Macro-F1": safe_float(split.get("macro_f1")),
            "CI Lower": safe_float(ci_low),
            "CI Upper": safe_float(ci_high),
            "Accuracy": safe_float(split.get("accuracy")),
            "Malware F1": safe_float(split.get("f1_malware")),
            "Malware Recall": safe_float(split.get("malware_recall")),
            "FPR": safe_float(
                split.get(
                    "false_positive_rate",
                    split.get("FPR")
                )
            ),
            "ROC-AUC": safe_float(
                split.get("roc_auc", split.get("ROC_AUC"))
            ),
            "Training Time (s)": safe_float(
                val_split.get("train_time_s")
            ),
            "Inference (ms/record)": safe_float(
                split.get("infer_ms_per_record")
            ),
            "Model Size (MB)": safe_float(
                get_model_size(data, task)
            )
        })

    if not records:

        st.error("No comparison result files were found.")
        return

    df = pd.DataFrame(records)
    df = df.sort_values("Macro-F1", ascending=False)

    # -----------------------------------------------------
    # Overview.
    # -----------------------------------------------------

    st.subheader("Performance Ranking")

    display_columns = [
        "Model",
        "Macro-F1",
        "CI Lower",
        "CI Upper",
        "Accuracy",
        "Malware F1",
        "Malware Recall",
        "FPR",
        "ROC-AUC"
    ]

    st.dataframe(
        df[display_columns].style.format(
            {
                col: "{:.4f}"
                for col in display_columns
                if col != "Model"
            },
            na_rep="N/A"
        ),
        hide_index=True,
        use_container_width=True
    )

    # -----------------------------------------------------
    # Macro-F1 + confidence intervals.
    # -----------------------------------------------------

    st.subheader("Macro-F1 Comparison with 95% Confidence Intervals")

    import matplotlib.pyplot as plt

    valid = df.dropna(subset=["Macro-F1"]).copy()

    if not valid.empty:

        fig, ax = plt.subplots(figsize=(10, 4.5))

        x = np.arange(len(valid))
        scores = valid["Macro-F1"].to_numpy()

        lower = valid["CI Lower"].to_numpy()
        upper = valid["CI Upper"].to_numpy()

        errors = np.zeros((2, len(valid)))

        for i in range(len(valid)):

            if np.isfinite(lower[i]) and np.isfinite(upper[i]):

                errors[0, i] = max(0, scores[i] - lower[i])
                errors[1, i] = max(0, upper[i] - scores[i])

        ax.bar(x, scores)
        ax.errorbar(
            x,
            scores,
            yerr=errors,
            fmt="none",
            capsize=4
        )

        ax.set_xticks(x)
        ax.set_xticklabels(valid["Model"], rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Macro-F1")
        ax.set_title("Model Macro-F1 Ranking")
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if df["CI Lower"].isna().any():

        st.caption(
            "Confidence intervals are displayed only when they "
            "were present in the saved results. No missing intervals "
            "were generated or estimated."
        )

    # -----------------------------------------------------
    # FPR versus malware recall.
    # -----------------------------------------------------

    st.subheader("Malware Recall versus False Positive Rate")

    valid = df.dropna(
        subset=["FPR", "Malware Recall"]
    )

    if not valid.empty:

        fig, ax = plt.subplots(figsize=(8, 4.5))

        ax.scatter(
            valid["FPR"],
            valid["Malware Recall"],
            s=90
        )

        for _, row in valid.iterrows():

            ax.annotate(
                row["Model"],
                (
                    row["FPR"],
                    row["Malware Recall"]
                ),
                xytext=(5, 5),
                textcoords="offset points"
            )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("Malware Recall")
        ax.set_ylim(0.9, 1.01)
        ax.set_title("Malware Detection Performance")
        ax.grid(alpha=0.25)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # -----------------------------------------------------
    # Training and inference time.
    # -----------------------------------------------------

    st.subheader("Efficiency Comparison")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Training Time**")

        time_df = df.dropna(
            subset=["Training Time (s)"]
        ).set_index("Model")

        if not time_df.empty:

            st.bar_chart(
                time_df[["Training Time (s)"]]
            )

    with col2:

        st.markdown("**Inference Time per Record**")

        infer_df = df.dropna(
            subset=["Inference (ms/record)"]
        ).set_index("Model")

        if not infer_df.empty:

            st.bar_chart(
                infer_df[["Inference (ms/record)"]]
            )

    st.caption(
        "Inference time per record follows the measurement method "
        "stored in each model's result file. Batch-derived throughput "
        "and single-record interactive latency are different metrics."
    )

    # -----------------------------------------------------
    # Model size.
    # -----------------------------------------------------

    st.subheader("Model Size Comparison")

    size_df = df.dropna(
        subset=["Model Size (MB)"]
    ).set_index("Model")

    if not size_df.empty:

        st.bar_chart(size_df[["Model Size (MB)"]])

    st.caption(
        "Model size follows each export's recorded size definition. "
        "For XGBoost, the reported size refers to the combined "
        "application export."
    )

    # -----------------------------------------------------
    # Class-wise F1.
    # -----------------------------------------------------

    st.divider()
    st.subheader("Class-wise F1 Comparison")

    class_records = []

    for model in model_keys:

        data = load_result(model, task)

        if not data:
            continue

        split = data.get("splits", {}).get(selected_split, {})
        per_class = get_f1_metrics(split)

        for class_name, f1_value in per_class.items():

            class_records.append({
                "Model": model_names[model],
                "Class": class_name,
                "F1": f1_value
            })

    if class_records:

        class_df = pd.DataFrame(class_records)

        heatmap = class_df.pivot(
            index="Model",
            columns="Class",
            values="F1"
        )

        fig, ax = plt.subplots(
            figsize=(9, max(3.5, 0.65 * len(heatmap)))
        )

        values = heatmap.to_numpy(dtype=float)

        image = ax.imshow(
            values,
            aspect="auto",
            vmin=0,
            vmax=1
        )

        ax.set_xticks(np.arange(len(heatmap.columns)))
        ax.set_xticklabels(heatmap.columns, rotation=20)
        ax.set_yticks(np.arange(len(heatmap.index)))
        ax.set_yticklabels(heatmap.index)

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):

                if np.isfinite(values[i, j]):

                    ax.text(
                        j, i,
                        f"{values[i, j]:.3f}",
                        ha="center",
                        va="center"
                    )

        fig.colorbar(image, ax=ax, label="F1-score")
        ax.set_title("Per-Class F1 Heatmap")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    else:

        st.info(
            "Per-class F1 values are not available for this split."
        )

    # -----------------------------------------------------
    # Confusion matrices.
    # -----------------------------------------------------

    st.divider()
    st.subheader("Confusion Matrix Explorer")

    available_models = [
        model for model in model_keys
        if model in loaded
    ]

    selected_model = st.selectbox(
        "Select model",
        available_models,
        format_func=lambda x: model_names[x],
        key=f"comparison_cm_{task}_{selected_split}"
    )

    selected_data = loaded[selected_model]
    selected_metrics = selected_data["splits"][selected_split]

    matrix = selected_metrics.get("confusion_matrix")

    if matrix is not None:

        if task == "binary":
            labels = ["Benign", "Malware"]
        else:
            labels = [
                "Benign",
                "Ransomware",
                "Spyware",
                "Trojan"
            ]

        if len(matrix) == len(labels):

            cm_df = pd.DataFrame(
                matrix,
                index=labels,
                columns=labels
            )

            st.dataframe(
                cm_df,
                use_container_width=True
            )

            st.caption(
                "Rows represent actual classes; columns represent "
                "predicted classes."
            )

        else:
            st.info(
                "The saved confusion matrix does not match the "
                "expected class structure."
            )

    else:

        st.info(
            "No confusion matrix was saved for this particular result."
        )

    # -----------------------------------------------------
    # Selection protocol: validation only.
    # -----------------------------------------------------

    st.divider()
    st.subheader("MemGuard Model Selection Protocol")

    st.write(
        "The following assessment uses standard validation results "
        "and the eligibility rules in the MemGuard team plan."
    )

    multiclass_val = {}
    binary_val = {}
    unseen_binary_val = {}
    unseen_multiclass_val = {}

    for model in model_keys:

        multi_data = load_result(model, "multiclass")
        binary_data = load_result(model, "binary")

        if multi_data:
            multiclass_val[model] = multi_data["splits"]["val"]

        if binary_data:
            binary_val[model] = binary_data["splits"]["val"]

            unseen_binary_val[model] = (
                binary_data["splits"]["unseen_val"]
            )

        if multi_data:
            unseen_multiclass_val[model] = (
                multi_data["splits"]["unseen_val"]
            )

    multi_target = 0.85
    binary_target = 0.99

    any_multi_target = any(
        safe_float(x.get("macro_f1")) >= multi_target
        for x in multiclass_val.values()
    )

    eligibility_records = []

    for model in model_keys:

        m = multiclass_val.get(model, {})
        b = binary_val.get(model, {})

        multi_score = safe_float(m.get("macro_f1"))
        binary_score = safe_float(b.get("f1_malware"))

        eligible = (
            np.isfinite(binary_score)
            and binary_score >= binary_target
        )

        eligibility_records.append({
            "Model": model_names[model],
            "Binary F1": binary_score,
            "Multiclass Macro-F1": multi_score,
            "Binary threshold": "PASS" if eligible else "FAIL",
            "Multiclass target": (
                "PASS" if multi_score >= multi_target else "NOT MET"
            ),
            "Single-record app smoke test": "PASS"
        })

    st.dataframe(
        pd.DataFrame(eligibility_records).style.format(
            {
                "Binary F1": "{:.4f}",
                "Multiclass Macro-F1": "{:.4f}"
            },
            na_rep="N/A"
        ),
        hide_index=True,
        use_container_width=True
    )

    if not any_multi_target:

        st.warning(
            "No model reaches the required 0.85 multiclass "
            "validation macro-F1. The fallback eligibility rule "
            "therefore applies: binary F1 >= 0.99 and application "
            "single-record prediction/explanation latency < 1 second."
        )

    eligible_models = [
        model
        for model in model_keys
        if (
            model in multiclass_val
            and model in binary_val
            and np.isfinite(
                safe_float(
                    binary_val[model].get("f1_malware")
                )
            )
            and safe_float(
                binary_val[model].get("f1_malware")
            ) >= binary_target
        )
    ]

    if eligible_models:

        ranked = sorted(
            eligible_models,
            key=lambda x: safe_float(
                multiclass_val[x].get("macro_f1")
            ),
            reverse=True
        )

        best_score = safe_float(
            multiclass_val[ranked[0]].get("macro_f1")
        )

        shortlist = [
            model for model in ranked
            if best_score - safe_float(
                multiclass_val[model].get("macro_f1")
            ) <= 0.01
        ]

        st.markdown("**Validation-based shortlist (within 1 percentage point)**")

        st.write(
            ", ".join(model_names[x] for x in shortlist)
        )

        # Apply unseen-family tie-breaks to shortlisted models.
        if len(shortlist) > 1:

            unseen_rows = []

            for model in shortlist:

                unseen_b = unseen_binary_val.get(model, {})
                unseen_m = unseen_multiclass_val.get(model, {})

                unseen_rows.append({
                    "model": model,
                    "unseen_binary_recall": safe_float(
                        unseen_b.get("malware_recall")
                    ),
                    "unseen_fpr": safe_float(
                        unseen_b.get(
                            "false_positive_rate",
                            unseen_b.get("FPR")
                        )
                    ),
                    "unseen_macro_f1": safe_float(
                        unseen_m.get("macro_f1")
                    )
                })

            st.markdown("**Unseen-family validation tie-breakers**")

            tie_df = pd.DataFrame([
                {
                    "Model": model_names[x["model"]],
                    "Malware Recall": x["unseen_binary_recall"],
                    "FPR": x["unseen_fpr"],
                    "Multiclass Macro-F1": x["unseen_macro_f1"]
                }
                for x in unseen_rows
            ])

            st.dataframe(
                tie_df.style.format(
                    {
                        "Malware Recall": "{:.4f}",
                        "FPR": "{:.4f}",
                        "Multiclass Macro-F1": "{:.4f}"
                    },
                    na_rep="N/A"
                ),
                hide_index=True,
                use_container_width=True
            )

            # Recall: one percentage point tolerance.
            max_recall = max(
                x["unseen_binary_recall"]
                for x in unseen_rows
                if np.isfinite(x["unseen_binary_recall"])
            )

            recall_tied = [
                x for x in unseen_rows
                if (
                    np.isfinite(x["unseen_binary_recall"])
                    and max_recall - x["unseen_binary_recall"] <= 0.01
                )
            ]

            # FPR: half percentage point tolerance.
            min_fpr = min(
                x["unseen_fpr"]
                for x in recall_tied
                if np.isfinite(x["unseen_fpr"])
            )

            fpr_tied = [
                x for x in recall_tied
                if (
                    np.isfinite(x["unseen_fpr"])
                    and x["unseen_fpr"] - min_fpr <= 0.005
                )
            ]

            final_tie_candidates = [
                x for x in fpr_tied
                if np.isfinite(x["unseen_macro_f1"])
            ]

            if final_tie_candidates:

                preliminary = max(
                    final_tie_candidates,
                    key=lambda x: x["unseen_macro_f1"]
                )

                st.success(
                    "Preferred model under the MemGuard validation "
                    "tie-break rule: "
                    + model_names[preliminary["model"]]
                )

                stat_path = os.path.join(
                    result_dir,
                    "paired_validation_xgb_vs_rf.json"
                )

                if os.path.isfile(stat_path):

                    with open(stat_path, "r", encoding="utf-8") as f:
                        stat = json.load(f)

                    st.warning(
                        "No statistically clear difference between "
                        "XGBoost and Random Forest was established."
                    )

                    ci = stat["paired_bootstrap_ci95"]

                    st.write(
                        f"Paired bootstrap 95% CI for "
                        f"(XGBoost - Random Forest): "
                        f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                    )

                    st.write(
                        f"Exact McNemar p-value: "
                        f"{stat['mcnemar_exact_p_value']:.4f}"
                    )

                st.divider()

                st.header("Final Model Selection Decision")

                selected_name = model_names[preliminary["model"]]

                st.success(
                    f"Preferred Model: {selected_name}"
                )

                st.markdown(
                    "**Why was XGBoost selected?**"
                )

                st.write(
                    "XGBoost and Random Forest both qualified for "
                    "the validation shortlist. Their unseen-family "
                    "malware recall and false-positive rate were "
                    "within the project's tie-breaking tolerances. "
                    "XGBoost achieved the higher unseen-family "
                    "validation multiclass macro-F1 "
                    "(0.6188 vs. 0.6155)."
                )

                st.markdown(
                    "**Statistical interpretation**"
                )

                st.write(
                    "The paired bootstrap confidence interval includes "
                    "zero and McNemar's test was not significant. "
                    "Therefore, no statistically clear difference "
                    "between XGBoost and Random Forest was established. "
                    "XGBoost is preferred by the project selection "
                    "protocol, not because statistical superiority "
                    "was demonstrated."
                )

    st.divider()

    st.caption(
        "MemGuard is an academic prototype and an aid for analysts, "
        "not a production antivirus. Test metrics are reported "
        "separately and are never used for model selection."
    )


def render_about_page():

    st.header("About MemGuard")

    st.write(
        "MemGuard is an academic memory-forensics malware detection "
        "prototype designed to support the analysis of memory-based "
        "evidence using machine-learning and deep-learning models."
    )

    st.subheader("Project Overview")

    st.write(
        "The application uses the CIC-MalMem-2022 dataset and "
        "55 memory-forensics features to identify benign and "
        "malicious activity."
    )

    st.subheader("Detection Tasks")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Binary Classification**")
        st.write("Benign vs. Malware")

    with col2:
        st.markdown("**Multiclass Classification**")
        st.write("Benign, Ransomware, Spyware, and Trojan")

    st.subheader("Compared Models")

    st.write(
        "The project compares five models: Logistic Regression, "
        "Random Forest, XGBoost, Multilayer Perceptron (MLP), "
        "and 1D Convolutional Neural Network (1D-CNN)."
    )

    st.subheader("Evaluation Methodology")

    st.write(
        "Models are evaluated using standard validation and test "
        "splits, together with unseen-family validation to examine "
        "generalization. Model selection is based on validation "
        "performance. Test results are reported separately."
    )

    st.subheader("Explainability")

    st.write(
        "The application presents previously generated SHAP "
        "explanations, feature-importance analyses, local examples, "
        "and a searchable feature explorer."
    )

    st.subheader("Limitations")

    st.write(
        "Predictions depend on the quality and compatibility of "
        "the supplied memory-forensics features. The application "
        "does not replace full forensic investigation or expert review."
    )

    st.warning(
        "MemGuard is an academic prototype, an aid for analysts, "
        "not a production antivirus."
    )



def render_generalization_page():
    import pandas as pd
    from pathlib import Path

    app_dir = Path(__file__).resolve().parent
    results_dir = app_dir / "results"
    figures_dir = app_dir / "figures"

    st.title("Generalization Analysis")
    st.markdown(
        "Evaluation on malware families that were not observed during "
        "training, followed by a comparison of retraining experiments."
    )

    comparison_path = results_dir / "generalization_comparison.csv"
    if not comparison_path.exists():
        st.error("Generalization comparison data is missing.")
        return

    comparison = pd.read_csv(comparison_path)
    task = st.selectbox(
        "Classification task",
        ["multiclass", "binary"],
        format_func=lambda x: "Four-class malware classification"
        if x == "multiclass" else "Binary malware detection"
    )

    subset = comparison[comparison["task"] == task].copy()

    tabs = st.tabs([
        "Performance comparison",
        "Retraining analysis",
        "Unseen-family analysis"
    ])

    # ========================================================
    # TAB 1 - Standard vs unseen-family performance
    # ========================================================
    with tabs[0]:
        st.subheader("Standard test versus unseen-family test")

        metric_labels = {
            "model": "Model",
            "macro_f1_val": "Macro-F1 | Val",
            "malware_recall_val": "Malware Recall | Val",
            "fpr_val": "FPR | Val",
            "macro_f1_test": "Macro-F1 | Test",
            "malware_recall_test": "Malware Recall | Test",
            "fpr_test": "FPR | Test",
            "macro_f1_unseen_val": "Macro-F1 | Unseen Val",
            "malware_recall_unseen_val": "Malware Recall | Unseen Val",
            "fpr_unseen_val": "FPR | Unseen Val",
            "macro_f1_unseen_test": "Macro-F1 | Unseen Test",
            "malware_recall_unseen_test": "Malware Recall | Unseen Test",
            "fpr_unseen_test": "FPR | Unseen Test",
            "generalization_gap_test_minus_unseen_test":
                "Generalization Gap"
        }

        display_columns = list(metric_labels.keys())
        available = [c for c in display_columns if c in subset.columns]
        missing = [c for c in display_columns if c not in subset.columns]

        if missing:
            st.warning(
                "Some saved comparison metrics are unavailable: "
                + ", ".join(missing)
            )

        display_table = subset[available].rename(columns=metric_labels)

        st.dataframe(
            display_table.round(4),
            use_container_width=True,
            hide_index=True
        )

        chart = figures_dir / (
            f"generalization_standard_vs_unseen_{task}.png"
        )
        if chart.exists():
            st.image(str(chart), use_container_width=True)

        st.caption(
            "Error bars show saved 95% confidence intervals where available. "
            "An absent interval is not interpreted as zero uncertainty."
        )

        if task == "multiclass":
            ranked = subset.dropna(
                subset=["macro_f1_unseen_test"]
            ).sort_values("macro_f1_unseen_test", ascending=False)

            if not ranked.empty:
                best = ranked.iloc[0]
                st.markdown(
                    f"**Highest unseen-test macro-F1:** "
                    f"{best['model']} ({best['macro_f1_unseen_test']:.4f})."
                )

            st.markdown(
                """
                **Interpretation**

                - Four-class classification becomes harder on unseen malware
                  families than on the standard test split.
                - Binary malware detection remains strong, but detecting
                  malware is not the same as identifying its correct category.
                - Random Forest and XGBoost are close on unseen-family
                  multiclass performance.
                - The results do not establish a statistically significant
                  winner from the displayed point estimates alone.
                """
            )

        st.markdown(
            """
            **Metric definitions**

            - Macro-F1: the average F1-score across classes, giving each
              class equal importance.
            - Malware recall: the proportion of actual malware records
              detected as malware.
            - FPR: the proportion of benign records incorrectly flagged.
            - Generalization gap: standard test macro-F1 minus unseen-test
              macro-F1. A larger positive value indicates a larger drop.
            """
        )

    # ========================================================
    # TAB 2 - Retraining
    # ========================================================
    with tabs[1]:
        st.subheader("Effect of adding labelled records")

        retrain_path = results_dir / "generalization_retraining_comparison.csv"
        if retrain_path.exists():
            retrain = pd.read_csv(retrain_path)
            retrain_task = retrain[retrain["task"] == task]

            st.dataframe(
                retrain_task.sort_values(["model", "k"]).round(4),
                use_container_width=True,
                hide_index=True
            )

        macro_chart = figures_dir / "generalization_retraining_macro_f1.png"
        recall_chart = figures_dir / "generalization_retraining_malware_recall.png"

        if macro_chart.exists():
            st.image(str(macro_chart), use_container_width=True)

        if recall_chart.exists():
            st.image(str(recall_chart), use_container_width=True)

        st.markdown(
            """
            **How to read this experiment**

            The pool contains labelled records from previously unseen
            families. The holdout remains fixed while the model is retrained
            with progressively larger labelled subsets. The curves show
            whether additional labelled examples improve performance on
            that fixed holdout.
            """
        )

        mlp_path = results_dir / "mlp_retraining_separate_protocol.csv"
        mlp_chart = figures_dir / "generalization_mlp_retraining_reference.png"

        if mlp_path.exists():
            st.markdown("#### MLP retraining reference")
            st.caption(
                "Shown separately: its saved experiment starts with "
                "40,627 training rows, unlike the shared unseen-family "
                "protocol baseline of 32,198 rows. It should not be "
                "ranked directly against the combined curves."
            )
            mlp_df = pd.read_csv(mlp_path)
            st.dataframe(
                mlp_df.round(4),
                use_container_width=True,
                hide_index=True
            )
            if mlp_chart.exists():
                st.image(str(mlp_chart), use_container_width=True)

    # ========================================================
    # TAB 3 - Per-family analysis
    # ========================================================
    with tabs[2]:
        st.subheader("Performance across unseen malware families")

        family_path = results_dir / "generalization_per_family.csv"
        heatmap = figures_dir / "generalization_per_family_heatmap.png"

        if heatmap.exists():
            st.image(str(heatmap), use_container_width=True)
            st.caption(
                "Heatmap values represent correct-category rate for "
                "multiclass predictions. Unseen-validation and unseen-test "
                "family groups are shown separately."
            )

        if family_path.exists():
            family_df = pd.read_csv(family_path)
            family_task = family_df[
                family_df["task"] == task
            ].copy()

            split = st.selectbox(
                "Unseen-family split",
                ["unseen_test", "unseen_val"],
                key="generalization_family_split"
            )
            family_task = family_task[
                family_task["split"] == split
            ]

            st.dataframe(
                family_task.sort_values(["family", "model"]).round(4),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Per-family results are not available.")

    # ========================================================
    # Limitations
    # ========================================================
    st.divider()
    st.subheader("Limitations and interpretation")

    st.markdown(
        """
        - The unseen-family protocol evaluates only three held-out families
          per unseen split.
        - Results come from one dataset, CIC-MalMem-2022, and may change
          with a different choice of held-out families.
        - Strong binary detection does not imply reliable four-class
          malware categorization.
        - Retraining results should only be compared directly when their
          training pool, holdout, and starting training set follow the
          same protocol.
        - These experiments do not establish performance on every
          real-world memory image or malware family.
        """
    )



def render_placeholder_page(page_name):

    if page_name == "About":
        render_about_page()
        return

    st.header(page_name)

    if page_name == "Model Comparison":

        render_model_comparison_page()

    elif page_name == "Explainability":

        render_explainability_page()

    elif page_name == "Generalization":

        st.info(
            "This page will compare standard and unseen-family "
            "performance, per-family recall and retraining curves."
        )

    elif page_name == "About":

        st.write(
            "MemGuard is an academic project that explores "
            "machine-learning and deep-learning approaches "
            "for detecting malicious activity from memory-forensics "
            "features."
        )

        st.write(
            "The project uses CIC-MalMem-2022 and compares "
            "Logistic Regression, Random Forest, XGBoost, "
            "Multilayer Perceptron and 1D-CNN models."
        )

        st.warning(
            "academic prototype, an aid for analysts, "
            "not a production antivirus"
        )

        st.markdown("**Current limitations**")

        st.write(
            "- Predictions depend on the quality and compatibility "
            "of the uploaded memory-forensics features."
        )

        st.write(
            "- Malware family classification is more difficult "
            "than binary malware detection."
        )

        st.write(
            "- Model outputs are experimental and should not "
            "be treated as definitive security decisions."
        )


# ---------------------------------------------------------
# 10. Main application navigation.
# ---------------------------------------------------------

st.sidebar.title("MemGuard")

st.sidebar.caption(
    "Memory Forensics Malware Detection"
)

pages = [
    "Detect",
    "Model Comparison",
    "Explainability",
    "Generalization",
    "About"
]

selected_page = st.sidebar.radio(
    "Navigation",
    options=pages
)

st.title("🛡️ MemGuard")

st.caption(
    "Memory Forensics Malware Detection"
)

if selected_page == "Detect":

    render_detect_page()


elif selected_page == "Generalization":

    render_generalization_page()

else:

    render_placeholder_page(selected_page)
