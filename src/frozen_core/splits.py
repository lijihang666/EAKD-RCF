"""Data and group-aware splits. No feature learning or model training here."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

CORE = ('BCWO','Haberman','Heart','Hepatitis','Mammographic','Pima','Sick','WDBC','WPBC')
EXTERNAL = {'Mammography_OpenML':'mammography_openml_310.csv','Abalone19_KEEL':'abalone19_keel_115.csv'}
GROUPED = ('BCWO','Mammography_OpenML')


def load(dataset, data_dir):
    import core
    if dataset in CORE:
        data = getattr(core.DatasetLoader(str(data_dir)), 'load_' + dataset.lower())()
        source = data.pop('original_row_id').to_numpy()
    elif dataset in EXTERNAL:
        data = pd.read_csv(Path(data_dir) / EXTERNAL[dataset], float_precision='round_trip')
        source = np.arange(len(data))
    else:
        raise ValueError(dataset)
    y = data.pop('target').to_numpy()
    if set(y) != {0, 1} or pd.isna(source).any():
        raise ValueError("invalid labels or missing IDs")
    ids = np.array([f"{dataset}:{v}:{i}" for i,v in enumerate(source)])
    groups = source.copy() if dataset == 'BCWO' else np.arange(len(y))
    if dataset == 'Mammography_OpenML':
        groups = data.groupby(list(data.columns), dropna=False, sort=True).ngroup().to_numpy()
    return data.reset_index(drop=True), y.astype(int), ids, groups


def split(dataset, y, groups, repeat, fold):
    if dataset == "Abalone19_KEEL":
        raise PermissionError("License and class support gate unresolved")
    if dataset not in CORE + ('Mammography_OpenML',) or repeat not in range(5) or fold not in range(5):
        raise ValueError((dataset, repeat, fold))
    seed = 42 + repeat
    grouped = dataset in GROUPED
    def divide(pos, k=None):
        if grouped:
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            pair = list(cv.split(pos, y[pos], groups[pos]))[k or 0]
            a,b = [pos[ix] for ix in pair]
        elif k is None:
            a,b = train_test_split(pos, test_size=.2, stratify=y[pos], random_state=seed)
        else:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            a,b = [pos[ix] for ix in list(cv.split(pos, y[pos]))[k]]
        if set(groups[a]) & set(groups[b]) or set(a) | set(b) != set(pos):
            raise RuntimeError("partition/group conflict")
        if any(len(set(y[z])) != 2 for z in (a,b)):
            raise ValueError("NA: single-class partition")
        return a,b
    train,test = divide(np.arange(len(y)), fold)
    sub,val = divide(train)
    # I is a distinct use of the holdout position; avoid making I identical
    # to the outer Val by using the frozen next five-fold slot within train.
    dev,I = divide(train, 1 if grouped else (fold+1)%5)
    inner_sub,inner_val = divide(dev)
    return dict(train=train,test=test,sub=sub,val=val,I=I,
                inner_sub=inner_sub,inner_val=inner_val)


