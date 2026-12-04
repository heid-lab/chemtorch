import os

import pandas as pd
try:
    # Python >= 3.12
    from typing import override  # type: ignore
except ImportError:
    # Python < 3.12
    from typing_extensions import override  # type: ignore

from chemtorch.components.data_pipeline.data_source import AbstractDataSource
from chemtorch.utils import DataSplit


class PreSplitCSVSource(AbstractDataSource):
    def __init__(
        self,
        data_folder: str | None = None,
        train_path: str | None = None,
        val_path: str | None = None,
        test_path: str | None = None,
        test_paths: dict[str, str] | None = None,
    ):
        self.data_folder = data_folder
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.test_paths = test_paths or {}

    @override
    def load(self) -> DataSplit:
        """
        Load presplit data from CSV files in a specified folder.
        The files should be named 'train.csv', 'val.csv', and 'test.csv'.
        """
        if self.data_folder is None and not all([self.train_path, self.val_path, self.test_path]):
            raise ValueError(
                "Set `data_folder` or provide explicit `train_path`, `val_path`, and `test_path`."
            )

        files = {
            "train": self.train_path or os.path.join(self.data_folder, "train.csv"),
            "val": self.val_path or os.path.join(self.data_folder, "val.csv"),
            "test": self.test_path or os.path.join(self.data_folder, "test.csv"),
        }
        missing_files = [path for path in files.values() if not os.path.exists(path)]
        if missing_files:
            raise FileNotFoundError(f"Missing files:\n{chr(10).join(missing_files)}")

        train = pd.read_csv(files["train"])
        val = pd.read_csv(files["val"])
        test = {"test": pd.read_csv(files["test"])}
        for name, path in self.test_paths.items():
            if name == "test":
                raise ValueError("`test_paths` cannot contain the reserved key 'test'.")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing file:\n{path}")
            dataset_key = name if name.startswith("test_") else f"test_{name}"
            test[dataset_key] = pd.read_csv(path)

        if len(test) == 1:
            test = test["test"]
        return DataSplit(train=train, val=val, test=test)
