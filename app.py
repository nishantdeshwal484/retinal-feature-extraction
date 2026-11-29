"""Streamlit frontend for retinal image color and texture feature extraction."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from main import FEATURE_COLUMNS, extract_features, extract_features_from_bytes


PROJECT_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = PROJECT_DIR / "archive"
SPLITS = {
    "Training": ("train_1.csv", "train_images", "train_images"),
    "Validation": ("valid.csv", "val_images", "val_images"),
    "Test": ("test.csv", "test_images", "test_images"),
}
GRADE_NAMES = {
    "0": "No diabetic retinopathy",
    "1": "Mild",
    "2": "Moderate",
    "3": "Severe",
    "4": "Proliferative",
}

st.set_page_config(
    page_title="Retinal feature lab",
    page_icon=":material/visibility:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_manifest(split: str, _modified_time: float) -> pd.DataFrame:
    del _modified_time
    manifest_name, _, _ = SPLITS[split]
    manifest_path = ARCHIVE_DIR / manifest_name
    return pd.read_csv(
        manifest_path,
        dtype={"id_code": "string", "diagnosis": "string"},
    )


@st.cache_data(show_spinner=False)
def cached_path_features(
    image_path: str, _modified_time: float, max_side: int
) -> dict[str, float]:
    del _modified_time
    return extract_features(Path(image_path), max_side=max_side)


@st.cache_data(show_spinner=False)
def cached_upload_features(
    image_bytes: bytes, max_side: int
) -> dict[str, float]:
    return extract_features_from_bytes(image_bytes, max_side=max_side)


def get_manifest(split: str) -> pd.DataFrame:
    manifest_name, _, _ = SPLITS[split]
    manifest_path = ARCHIVE_DIR / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    return load_manifest(split, manifest_path.stat().st_mtime)


def get_image_directory(split: str) -> Path:
    _, parent, child = SPLITS[split]
    return ARCHIVE_DIR / parent / child


def grade_label(value: object) -> str:
    grade = str(value)
    return GRADE_NAMES.get(grade, "Label unavailable")


def render_overview() -> None:
    st.title("Color and texture feature extraction")
    st.write(
        "Explore retinal fundus images and extract interpretable color and "
        "texture descriptors."
    )

    total_images = 0
    training_labels: pd.Series | None = None
    split_counts: list[tuple[str, int]] = []
    try:
        for split in SPLITS:
            manifest = get_manifest(split)
            split_counts.append((split, len(manifest)))
            total_images += len(manifest)
            if split == "Training":
                training_labels = manifest["diagnosis"].astype("string")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the project dataset: {error}")
        return

    metric_columns = st.columns(3)
    metric_columns[0].metric("Images in archive", f"{total_images:,}")
    metric_columns[1].metric("Extracted features per image", len(FEATURE_COLUMNS))
    metric_columns[2].metric("Feature families", "4")

    st.subheader("Dataset overview")
    split_columns = st.columns(3)
    for column, (split, count) in zip(split_columns, split_counts):
        column.metric(f"{split} images", f"{count:,}")

    if training_labels is not None:
        counts = (
            training_labels.value_counts()
            .reindex(list(GRADE_NAMES), fill_value=0)
            .rename_axis("Grade")
            .rename("Images")
            .reset_index()
        )
        counts["Grade"] = counts["Grade"].map(
            lambda grade: f"Grade {grade} · {grade_label(grade)}"
        )
        chart = (
            alt.Chart(counts)
            .mark_bar()
            .encode(
                x=alt.X("Images:Q", title="Number of images"),
                y=alt.Y("Grade:N", sort=None, title="Retinopathy grade"),
                tooltip=["Grade:N", "Images:Q"],
            )
            .properties(height=240)
        )
        st.altair_chart(
            chart,
            alt="Training image counts across the five retinal grade labels",
        )

    st.caption(
        "Dataset labels are shown for educational exploration only. "
        "Extracted features are not a diagnosis."
    )


def render_feature_explorer() -> None:
    st.title("Feature extraction")
    st.write(
        "Choose a dataset image or upload a fundus image. The extractor computes "
        "color statistics, RGB histograms, GLCM texture, and an LBP histogram."
    )

    source = st.segmented_control(
        "Image source",
        options=["Dataset image", "Upload image"],
        default="Dataset image",
        key="image_source",
    )
    if source == "Upload image":
        uploaded_file = st.file_uploader(
            "Choose a retinal image",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            help="The image is processed locally by this app and is not saved.",
        )
        if uploaded_file is None:
            st.info("Upload an image to view its extracted features.")
            return
        image_bytes = uploaded_file.getvalue()
        try:
            features = cached_upload_features(image_bytes, 512)
        except ValueError as error:
            st.error(str(error))
            return
        _render_feature_results(
            features,
            image_bytes,
            f"Uploaded image: {uploaded_file.name}",
            None,
        )
        return

    if source != "Dataset image":
        return

    split = st.selectbox("Dataset split", list(SPLITS), key="image_split")
    try:
        manifest = get_manifest(split)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load {split.lower()} data: {error}")
        return

    grade_options = ["All grades", *GRADE_NAMES.keys()]
    selected_grade = st.selectbox(
        "Filter by grade",
        grade_options,
        format_func=lambda grade: (
            grade if grade == "All grades" else f"Grade {grade} · {grade_label(grade)}"
        ),
    )
    filtered = manifest
    if selected_grade != "All grades":
        filtered = manifest[manifest["diagnosis"].astype(str) == selected_grade]
    if filtered.empty:
        st.warning("No images match this grade in the selected split.")
        return

    image_ids = filtered["id_code"].astype(str).tolist()
    image_id = st.selectbox(
        "Select an image",
        image_ids,
        format_func=lambda value: _format_image_choice(filtered, value),
    )
    image_path = get_image_directory(split) / f"{image_id}.png"
    if not image_path.is_file():
        st.error(f"Image file not found: {image_path}")
        return
    try:
        features = cached_path_features(
            str(image_path), image_path.stat().st_mtime, 512
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not extract image features: {error}")
        return

    row = filtered.loc[filtered["id_code"].astype(str) == image_id].iloc[0]
    diagnosis = grade_label(row["diagnosis"])
    _render_feature_results(
        features,
        str(image_path),
        f"{split} image {image_id}",
        diagnosis,
    )


def _format_image_choice(manifest: pd.DataFrame, image_id: str) -> str:
    match = manifest.loc[manifest["id_code"].astype(str) == image_id]
    if match.empty:
        return image_id
    grade = grade_label(match.iloc[0]["diagnosis"])
    return f"{image_id} · {grade}"


def _render_feature_results(
    features: dict[str, float],
    image: str | bytes,
    image_caption: str,
    diagnosis: str | None,
) -> None:
    st.subheader("Extraction result")
    if diagnosis:
        st.caption(f"Dataset annotation: {diagnosis}")

    image_column, results_column = st.columns([1, 1.4])
    with image_column:
        st.image(
            image,
            caption=image_caption,
            alt="Retinal fundus image selected for feature extraction",
            width="stretch",
        )
        st.metric("Features extracted", len(features))
        st.caption("Images are resized proportionally to a maximum side of 512 pixels.")

    with results_column:
        feature_view = st.segmented_control(
            "Feature group",
            options=["Summary", "Color", "Texture", "All values"],
            default="Summary",
            key="feature_view",
        )
        if feature_view == "Color":
            _render_color_features(features)
        elif feature_view == "Texture":
            _render_texture_features(features)
        elif feature_view == "All values":
            _render_all_features(features)
        else:
            _render_feature_summary(features)


def _render_feature_summary(features: dict[str, float]) -> None:
    rgb, hsv = st.columns(2)
    rgb.metric("Mean red intensity", f"{features['rgb_r_mean']:.1f}")
    hsv.metric("Mean saturation", f"{features['hsv_s_mean']:.1f}")

    texture = pd.DataFrame(
        {
            "GLCM property": [
                "Contrast",
                "Dissimilarity",
                "Homogeneity",
                "Energy",
                "Correlation",
            ],
            "Value": [features[f"glcm_{name.lower()}"] for name in (
                "contrast",
                "dissimilarity",
                "homogeneity",
                "energy",
                "correlation",
            )],
        }
    )
    st.dataframe(  # type: ignore[reportUnknownMemberType]
        texture,
        hide_index=True,
        alt="Summary of GLCM texture features",
    )
    st.caption(
        "Use the feature-group selector to inspect RGB histograms, channel "
        "statistics, and the LBP texture distribution."
    )


def _render_color_features(features: dict[str, float]) -> None:
    statistics = pd.DataFrame(
        [
            {
                "Color space": space.upper(),
                "Channel": channel.upper(),
                "Mean": features[f"{space}_{channel}_mean"],
                "Standard deviation": features[f"{space}_{channel}_std"],
            }
            for space, channels in (("rgb", "rgb"), ("hsv", "hsv"))
            for channel in channels
        ]
    )
    st.dataframe(  # type: ignore[reportUnknownMemberType]
        statistics,
        hide_index=True,
        column_config={
            "Mean": st.column_config.NumberColumn(format="%.2f"),
            "Standard deviation": st.column_config.NumberColumn(format="%.2f"),
        },
        alt="Mean and standard deviation of each RGB and HSV channel",
    )

    histogram = pd.DataFrame(
        {
            "Intensity bin": list(range(8)),
            "Red": [features[f"rgb_hist_r_{index}"] for index in range(8)],
            "Green": [features[f"rgb_hist_g_{index}"] for index in range(8)],
            "Blue": [features[f"rgb_hist_b_{index}"] for index in range(8)],
        }
    )
    histogram = histogram.melt(
        id_vars="Intensity bin", var_name="Channel", value_name="Proportion"
    )
    chart = (
        alt.Chart(histogram)
        .mark_line(point=True)
        .encode(
            x=alt.X("Intensity bin:O", title="Intensity bin"),
            y=alt.Y("Proportion:Q", title="Pixel proportion"),
            color=alt.Color("Channel:N", title="RGB channel"),
            tooltip=["Channel:N", "Intensity bin:O", alt.Tooltip("Proportion:Q", format=".4f")],
        )
        .properties(height=260)
    )
    st.altair_chart(
        chart,
        alt="Normalized red, green, and blue pixel counts across intensity bins",
    )


def _render_texture_features(features: dict[str, float]) -> None:
    glcm = pd.DataFrame(
        {
            "GLCM property": [
                "Contrast",
                "Dissimilarity",
                "Homogeneity",
                "Energy",
                "Correlation",
            ],
            "Value": [
                features[f"glcm_{name}"]
                for name in (
                    "contrast",
                    "dissimilarity",
                    "homogeneity",
                    "energy",
                    "correlation",
                )
            ],
        }
    )
    st.dataframe(  # type: ignore[reportUnknownMemberType]
        glcm,
        hide_index=True,
        column_config={"Value": st.column_config.NumberColumn(format="%.5f")},
        alt="Gray-level co-occurrence matrix texture properties",
    )
    lbp = pd.DataFrame(
        {
            "LBP histogram bin": list(range(10)),
            "Proportion": [features[f"lbp_{index}"] for index in range(10)],
        }
    )
    chart = (
        alt.Chart(lbp)
        .mark_bar()
        .encode(
            x=alt.X("LBP histogram bin:O", title="LBP histogram bin"),
            y=alt.Y("Proportion:Q", title="Pixel proportion"),
            tooltip=["LBP histogram bin:O", alt.Tooltip("Proportion:Q", format=".4f")],
        )
        .properties(height=220)
    )
    st.altair_chart(
        chart,
        alt="Normalized local binary pattern histogram",
    )


def _render_all_features(features: dict[str, float]) -> None:
    table = pd.DataFrame(
        {"Feature": list(features), "Value": list(features.values())}
    )
    st.dataframe(  # type: ignore[reportUnknownMemberType]
        table,
        hide_index=True,
        column_config={"Value": st.column_config.NumberColumn(format="%.6f")},
        alt="All extracted color and texture feature values",
    )
    st.download_button(
        "Download feature values",
        data=table.to_csv(index=False),
        file_name="retinal_image_features.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render_batch_export() -> None:
    st.title("Batch feature export")
    st.write(
        "Extract features from every image in one archive split and download the "
        "results as a CSV for analysis in a spreadsheet or machine-learning workflow."
    )
    with st.form("batch_export_form", border=True):
        split = st.selectbox("Dataset split to process", list(SPLITS))
        max_side = st.select_slider(
            "Maximum image side",
            options=[256, 384, 512, 768],
            value=512,
            help="Larger values retain more image detail but take longer to process.",
        )
        confirmed = st.checkbox(
            "I understand this processes every image in the selected split."
        )
        submitted = st.form_submit_button(
            "Extract split features",
            type="primary",
            icon=":material/analytics:",
        )

    if submitted:
        if not confirmed:
            st.warning("Confirm the full split extraction before starting.")
            return
        try:
            manifest = get_manifest(split)
            image_dir = get_image_directory(split)
            if not image_dir.is_dir():
                raise NotADirectoryError(f"Image directory not found: {image_dir}")

            progress = st.progress(0.0, text="Preparing feature extraction")
            rows: list[dict[str, object]] = []
            with st.status(
                f"Extracting features from {len(manifest):,} {split.lower()} images",
                expanded=True,
            ) as status:
                for index, row in enumerate(manifest.itertuples(index=False), start=1):
                    image_id = str(row.id_code)
                    image_path = image_dir / f"{image_id}.png"
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Dataset image not found: {image_path}")
                    image_features = cached_path_features(
                        str(image_path), image_path.stat().st_mtime, max_side
                    )
                    rows.append(
                        {
                            "id_code": image_id,
                            "diagnosis": str(row.diagnosis),
                            **image_features,
                        }
                    )
                    if index % 10 == 0 or index == len(manifest):
                        progress.progress(
                            index / len(manifest),
                            text=f"Processed {index:,} of {len(manifest):,} images",
                        )
                status.update(
                    label=f"Extracted {len(rows):,} images",
                    state="complete",
                    expanded=False,
                )

            export = pd.DataFrame(rows).to_csv(index=False)
            st.session_state["batch_export"] = {
                "csv": export,
                "filename": f"retinal_{split.lower()}_features.csv",
                "count": len(rows),
                "split": split,
            }
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Batch extraction failed: {error}")

    export_result = st.session_state.get("batch_export")
    if export_result:
        st.success(
            f"Ready: {export_result['count']:,} {export_result['split'].lower()} "
            "images processed."
        )
        st.download_button(
            "Download feature CSV",
            data=export_result["csv"],
            file_name=export_result["filename"],
            mime="text/csv",
            type="primary",
            icon=":material/download:",
        )


def render_methodology() -> None:
    st.title("Project methodology")
    st.write(
        "This project converts a retinal image into a fixed-length numeric feature "
        "vector. It demonstrates classical image processing and does not train a "
        "classifier."
    )

    st.subheader("Feature families")
    st.markdown(
        """
        - **RGB and HSV statistics:** mean and standard deviation for each color
          channel (12 values).
        - **RGB color histograms:** eight normalized intensity bins per channel
          (24 values).
        - **Gray-level co-occurrence matrix (GLCM):** contrast, dissimilarity,
          homogeneity, energy, and correlation averaged over two pixel distances
          and four directions (5 values).
        - **Local binary pattern (LBP):** a normalized 10-bin uniform-pattern
          histogram describing local texture (10 values).
        """
    )
    st.metric("Total descriptors per image", len(FEATURE_COLUMNS))

    st.subheader("Processing steps")
    st.markdown(
        """
        1. Read a color fundus image and resize it proportionally when its longest
           side exceeds 512 pixels.
        2. Convert the image to RGB, HSV, and grayscale representations.
        3. Calculate channel statistics and normalized color histograms.
        4. Quantize grayscale intensity into eight levels for GLCM calculations.
        5. Calculate uniform LBP patterns and normalize their histogram.
        6. Export one row per image with its identifier, available dataset label,
           and numeric descriptors.
        """
    )

    st.warning(
        "This is an educational feature-extraction project, not a medical device. "
        "Its feature values must not be used to diagnose or make treatment decisions."
    )


with st.sidebar:
    st.title("Retinal feature lab", icon=":material/visibility:")
    page = st.segmented_control(
        "Project section",
        options=["Overview", "Feature extraction", "Batch export", "Methodology"],
        default="Overview",
        key="project_section",
    )
    st.caption("Classical image processing · DR dataset")

if page == "Feature extraction":
    render_feature_explorer()
elif page == "Batch export":
    render_batch_export()
elif page == "Methodology":
    render_methodology()
else:
    render_overview()
