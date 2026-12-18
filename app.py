"""Interactive Streamlit Live Prediction GUI for Hotel_ML."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.pipeline.stage_manager import (
    DIMRED_STAGES,
    MODEL_MODES,
    MODEL_REGISTRY,
    OUTPUT_DIR,
    PREPROCESS_STAGES,
    SAVED_MODEL_SPECS,
    artifact_path,
    list_available_saved_models,
    load_clean_dataset,
    load_or_train_bundle,
    load_raw_dataset,
    load_saved_project_bundle,
    predict_with_trace,
    saved_artifact_path,
    train_and_save_bundle,
    validate_stage_compatibility,
)

st.set_page_config(page_title="Hotel_ML Live Predictor", layout="wide")
st.title("Hotel_ML — Live Prediction & Pipeline Stage Explorer")


@st.cache_data(show_spinner=False)
def get_reference_df(use_raw: bool) -> pd.DataFrame:
    return load_raw_dataset() if use_raw else load_clean_dataset()


@st.cache_data(show_spinner=False)
def get_saved_comparison() -> pd.DataFrame:
    path = OUTPUT_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def get_cached_saved_bundle(saved_key: str, version: str):
    return load_saved_project_bundle(saved_key, version)


with st.sidebar:
    st.header("1. Model & Stage Controls")
    task = st.selectbox("Task Type", ["Classification", "Regression", "Clustering"])

    available_saved = list_available_saved_models(task)
    default_mode_idx = 0 if available_saved else 1
    model_mode = st.radio(
        "Model Source",
        MODEL_MODES,
        index=default_mode_idx,
        help=(
            "Saved Project Models load the official .joblib pipelines from artifacts/. "
            "Stage-Comparison Demo Models train separate pipelines in artifacts/live_pipeline/ "
            "to compare Before/After Preprocessing and PCA/LDA."
        ),
    )

    is_saved_mode = model_mode == MODEL_MODES[0]
    compatible = True
    compat_msg = "Compatible"
    train_clicked = False
    bundle = None
    preprocess_stage = "After Preprocessing"
    dimred_stage = "None (Before PCA/LDA)"
    auto_predict = False

    if is_saved_mode:
        if not available_saved:
            st.warning(
                f"No saved project `.joblib` models found in `artifacts/` for **{task}**. "
                "Switch to **Stage-Comparison Demo Models** or run the corresponding training script."
            )
            saved_key = None
            version = None
        else:
            saved_key = st.selectbox(
                "Select Saved Project Model",
                options=list(available_saved.keys()),
                format_func=lambda k: f"{SAVED_MODEL_SPECS[k].display_name} ({SAVED_MODEL_SPECS[k].task})",
            )
            version = st.radio(
                "Saved Version",
                options=list(available_saved[saved_key].keys()),
                index=0,
            )
            spec = SAVED_MODEL_SPECS[saved_key]
            art_file = saved_artifact_path(saved_key, version)

            st.info(
                "Saved project pipelines run their own built-in preprocessing. "
                "Before/After Preprocessing and PCA/LDA switches apply only to **Stage-Comparison Demo Models**."
            )
            auto_predict = st.toggle("Live / Auto-Predict on Change", value=False)

            st.divider()
            st.markdown("**Model Type:** Official Saved Project Pipeline")
            st.markdown(f"**Artifact:** `{art_file.relative_to(OUTPUT_DIR.parent)}`")
            st.markdown(f"**Trained By:** `{spec.source_script}`")
            st.markdown(f"**Target / Output:** {spec.target_description}")
            st.markdown("**Artifact Status:** Ready (Pre-trained)")
    else:
        task_models = {k: v for k, v in MODEL_REGISTRY.items() if v.task == task}
        model_key = st.selectbox(
            "Select Demo Model",
            options=list(task_models.keys()),
            format_func=lambda k: f"{task_models[k].display_name} ({task_models[k].task})",
        )
        spec = MODEL_REGISTRY[model_key]

        preprocess_stage = st.radio("Preprocessing Stage", PREPROCESS_STAGES, index=1)
        dimred_stage = st.radio("Dimensionality Reduction", DIMRED_STAGES, index=0)
        auto_predict = st.toggle("Live / Auto-Predict on Change", value=False)

        compatible, compat_msg = validate_stage_compatibility(spec, preprocess_stage, dimred_stage)
        art_file = artifact_path(model_key, preprocess_stage, dimred_stage)

        st.divider()
        st.markdown("**Model Type:** Separate Stage-Comparison Demo Model")
        st.markdown(f"**Source:** `{spec.source_script}`")
        st.markdown(f"**Demo Cache:** `{art_file.relative_to(OUTPUT_DIR.parent)}`")
        st.markdown(f"**Target / Output:** {spec.target_description}")
        st.markdown(f"**Artifact Status:** {'Ready' if art_file.is_file() else 'Not trained yet'}")

        train_clicked = st.button(
            "Train / Refresh Demo Artifact",
            disabled=not compatible,
            use_container_width=True,
        )

if not compatible:
    st.error(compat_msg)
    st.stop()

if is_saved_mode:
    if available_saved and saved_key and version:
        try:
            bundle = get_cached_saved_bundle(saved_key, version)
        except Exception as exc:
            st.error(f"Failed to load saved artifact: {exc}")
            st.stop()
else:
    if train_clicked:
        with st.spinner(f"Training {spec.display_name} ({preprocess_stage} | {dimred_stage})..."):
            try:
                bundle = train_and_save_bundle(model_key, preprocess_stage, dimred_stage)
                st.success("Demo artifact trained and saved successfully.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.stop()
    else:
        bundle = load_or_train_bundle(model_key, preprocess_stage, dimred_stage, auto_train=False)

col_meta, col_bench = st.columns([1.2, 1.8])
with col_meta:
    st.subheader("Active Pipeline Metadata")
    if bundle is not None:
        meta_payload = {
            "mode": "Saved Project Model" if bundle.get("mode") == "saved_project_model" else "Stage-Comparison Demo Model",
            "model": bundle["display_name"],
            "task": bundle["task"],
            "source": bundle.get("artifact_path") or bundle.get("source_script"),
            "preprocessing": bundle["preprocess_stage"],
            "dimensionality_reduction": bundle["dimred_stage"],
            "raw_input_features": len(bundle["input_columns"]),
            "post_preprocessing_features": bundle["preprocessed_feature_count"],
            "model_input_features": bundle["model_input_feature_count"],
            "eval_metrics": bundle["metrics"],
        }
        st.json(meta_payload)
    else:
        if is_saved_mode:
            st.info(
                f"No saved `.joblib` artifact is currently available in `artifacts/` for **{task}**. "
                "Select **Stage-Comparison Demo Models** in the sidebar to train and inspect a demo pipeline."
            )
        else:
            st.warning(
                "No saved demo artifact found for this exact (Model, Preprocessing, PCA/LDA) combination. "
                "Click **Train / Refresh Demo Artifact** in the sidebar to fit and cache it."
            )

with col_bench:
    if task == "Clustering":
        st.subheader("Clustering Benchmark Reference")
        clustering_files = [
            ("K-Means", OUTPUT_DIR / "kmeans_experiment" / "baseline_vs_tuned.csv"),
            ("HDBSCAN", OUTPUT_DIR / "clustering" / "hdbscan_summary.csv"),
            ("Gaussian Mixture (GMM)", OUTPUT_DIR / "gmm_baseline_vs_tuned.csv"),
        ]
        found_any = False
        for label, csv_path in clustering_files:
            if csv_path.is_file():
                found_any = True
                st.markdown(f"**{label}** (`{csv_path.relative_to(OUTPUT_DIR.parent)}`)")
                df_clu = pd.read_csv(csv_path).rename(columns={"Unnamed: 0": "stage"})
                st.dataframe(df_clu, use_container_width=True, hide_index=True)
        if not found_any:
            st.info("Run the clustering scripts in `src/clustering/` to generate benchmark tables.")
    else:
        st.subheader("Project Benchmark Reference (`outputs/model_comparison.csv`)")
        comp_df = get_saved_comparison()
        if not comp_df.empty:
            sub = comp_df[comp_df["task"] == task].dropna(axis=1, how="all")
            st.dataframe(sub if not sub.empty else comp_df, use_container_width=True, hide_index=True)

st.divider()

preserve_raw_strings = (not is_saved_mode) and (preprocess_stage == "Before Preprocessing")
ref_df = get_reference_df(use_raw=preserve_raw_strings)

tab_single, tab_batch = st.tabs(["Single Booking Form", "Batch CSV Upload"])

with tab_single:
    sample_state_key = f"sample_row__{'raw' if preserve_raw_strings else 'clean'}"
    c1, _ = st.columns([1, 3])
    if c1.button("Random Sample from Dataset", use_container_width=True):
        st.session_state[sample_state_key] = ref_df.sample(1).iloc[0].to_dict()

    if sample_state_key not in st.session_state:
        st.session_state[sample_state_key] = ref_df.iloc[0].to_dict()

    defaults = st.session_state[sample_state_key]
    input_cols = bundle["input_columns"] if bundle else [
        c for c in ref_df.columns
        if c not in {
            "IsCanceled", "ReservationStatus", "ReservationStatusDate",
            "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
            "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
        }
    ]

    user_row = {}
    cols_ui = st.columns(4)
    widget_scope = "raw" if preserve_raw_strings else "clean"
    for idx, col_name in enumerate(input_cols):
        if col_name not in ref_df.columns:
            continue
        series = ref_df[col_name]
        default_val = defaults.get(col_name, series.dropna().iloc[0] if not series.dropna().empty else 0)
        with cols_ui[idx % 4]:
            if pd.api.types.is_numeric_dtype(series):
                val = 0.0 if pd.isna(default_val) else float(default_val)
                user_row[col_name] = st.number_input(col_name, value=val, key=f"num_{widget_scope}_{col_name}")
            else:
                if preserve_raw_strings:
                    # Preserve exact untrimmed raw strings so Before-Preprocessing encoders match training values.
                    options = sorted(series.dropna().astype(str).unique().tolist())[:200]
                    default_str = str(default_val) if pd.notna(default_val) else (options[0] if options else "NULL")
                    if default_str not in options:
                        options = [default_str] + options
                    user_row[col_name] = st.selectbox(
                        col_name,
                        options=options,
                        index=options.index(default_str),
                        format_func=lambda s: f"{s.strip()} (raw)" if s != s.strip() else s,
                        key=f"cat_{widget_scope}_{col_name}",
                    )
                else:
                    options = sorted(series.dropna().astype(str).str.strip().unique().tolist())[:200]
                    default_str = str(default_val).strip() if pd.notna(default_val) else (options[0] if options else "NULL")
                    if default_str not in options:
                        options = [default_str] + options
                    user_row[col_name] = st.selectbox(
                        col_name,
                        options=options,
                        index=options.index(default_str),
                        key=f"cat_{widget_scope}_{col_name}",
                    )

    run_now = (auto_predict if bundle is not None else False) or st.button("Predict", type="primary")
    if run_now:
        if bundle is None:
            st.error("Load a saved project model or train a demo artifact from the sidebar first.")
        else:
            row_df = pd.DataFrame([user_row])
            trace = predict_with_trace(bundle, row_df)
            st.subheader("Live Prediction Output")

            if task == "Classification":
                pred = int(trace["prediction"][0])
                label = "Canceled (1)" if pred == 1 else "Not Canceled (0)"
                st.metric("Predicted Class", label)
                if "probabilities" in trace:
                    prob_df = pd.DataFrame(
                        {"Class": trace["classes"], "Probability": trace["probabilities"][0]}
                    )
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)
            elif task == "Regression":
                st.metric("Predicted ADR", f"{float(trace['prediction'][0]):.2f}")
            else:
                cid = int(trace["prediction"][0])
                st.metric("Assigned Cluster", "Noise (-1)" if cid == -1 else f"Cluster {cid}")
                if "centroid_distances" in trace:
                    st.write("Distances to cluster centroids:", trace["centroid_distances"][0].round(4).tolist())
                if "probabilities" in trace:
                    st.write("Cluster probabilities:", trace["probabilities"][0].round(4).tolist())
                if "nearest_distance" in trace:
                    st.write(f"Nearest training point distance: {float(trace['nearest_distance'][0]):.4f}")

            st.subheader("Step-by-Step Pipeline Inspection")
            if bundle.get("mode") == "saved_project_model":
                t1, t2 = st.tabs([
                    f"1. Raw Booking Input {trace['stage_before_preprocessing'].shape}",
                    f"2. After Saved Pipeline Preprocessing {trace['stage_after_preprocessing'].shape}",
                ])
                t1.dataframe(trace["stage_before_preprocessing"], use_container_width=True)
                t2.dataframe(trace["stage_after_preprocessing"], use_container_width=True)
            else:
                t1, t2, t3 = st.tabs([
                    f"1. Before Preprocessing {trace['stage_before_preprocessing'].shape}",
                    f"2. After Preprocessing {trace['stage_after_preprocessing'].shape}",
                    f"3. After {dimred_stage} {trace['stage_after_dimred'].shape}",
                ])
                t1.dataframe(trace["stage_before_preprocessing"], use_container_width=True)
                t2.dataframe(trace["stage_after_preprocessing"], use_container_width=True)
                t3.dataframe(trace["stage_after_dimred"], use_container_width=True)

with tab_batch:
    uploaded = st.file_uploader("Upload a CSV with booking rows", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(batch_df)} rows.")
        if bundle is None:
            st.warning("Load a saved project model or train a demo artifact from the sidebar to run batch predictions.")
        elif st.button("Run Batch Prediction", type="primary"):
            trace = predict_with_trace(bundle, batch_df)
            out_df = batch_df.copy()
            out_df["Prediction"] = trace["prediction"]
            if "probabilities" in trace and task == "Classification":
                classes = list(trace.get("classes", [0, 1]))
                pos_idx = classes.index(1) if 1 in classes else -1
                out_df["Prob_Canceled"] = trace["probabilities"][:, pos_idx]
            st.dataframe(out_df.head(50), use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hotel_ml_batch_predictions.csv",
                mime="text/csv",
            )
