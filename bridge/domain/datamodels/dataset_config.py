import os

from pydantic import BaseModel, ConfigDict, Field, model_validator


def gcs_csv_location(path: str) -> tuple[str, str] | None:
    """Return the bucket and blob for a GCS dataset, or None for a local path."""
    if not path.startswith("gs://"):
        return None
    bucket, _, blob = path.removeprefix("gs://").partition("/")
    if not bucket or not blob:
        raise ValueError(f"Expected a bucket and blob in GCS dataset path: {path!r}")
    if not blob.lower().endswith(".csv"):
        raise ValueError(f"GCS datasets must have a .csv extension: {path!r}")
    return bucket, blob


class DatasetConfig(BaseModel):
    # An unknown key is a typo in an experiment config. Ignored, the run does something
    # other than what the file says.
    model_config = ConfigDict(extra="forbid")

    dataset_filepath: str = Field(description="Path to dataset file")
    custom_cmudict_path: str | None = Field(
        default=None,
        description=(
            "Optional path to a custom CMU dictionary file. The dictionary should follow the "
            "nested-by-language shape `{word: {lang_code: [[phonemes]]}}` and is merged on top "
            "of the lexicons shipped under `bridge/core/pronunciation_lexicons/`."
        ),
    )

    @model_validator(mode="after")
    def validate_paths(self):
        path = self.dataset_filepath
        if gcs_csv_location(path) is None and not os.path.exists(path):
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return self
