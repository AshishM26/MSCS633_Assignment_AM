"""Training pipelines and AIF360 datasets."""
import pandas as pd
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from .data import CATEGORICAL, FEATURES

U = [{'age_group': 0}]
P = [{'age_group': 1}]

def dataset(df: pd.DataFrame) -> BinaryLabelDataset:
    return BinaryLabelDataset(df=df[['age_group','label']].astype(float), label_names=['label'], protected_attribute_names=['age_group'], favorable_label=1, unfavorable_label=0)

def weights_for_training(train: pd.DataFrame):
    ds = dataset(train)
    weighted = Reweighing(unprivileged_groups=U, privileged_groups=P).fit_transform(ds)
    return ds, weighted

def make_pipeline(seed: int) -> Pipeline:
    cat = [c for c in FEATURES if c in CATEGORICAL]
    numeric = [c for c in FEATURES if c not in cat]
    return Pipeline([('preprocess', ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore'), cat), ('numeric', StandardScaler(), numeric)])), ('model', LogisticRegression(max_iter=2000, random_state=seed))])
