"""Patient-grouped, pathology-stratified 70/15/15 split for BUS-BRA.

Every image of a patient (BUS-BRA `Case`) lands in exactly one partition.
Stratification is done at the patient level, so image proportions are
approximate. Same public API as before: make_splits / load_splits /
check_disjoint.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
GROUP_COL = 'case'


def make_splits(df, out_dir='splits', seed=SEED,
                val_frac=0.15, test_frac=0.15, stratify_col='label'):
    assert GROUP_COL in df.columns, f"df needs a '{GROUP_COL}' column"
    os.makedirs(out_dir, exist_ok=True)
    # one row per patient; patient label = modal pathology of its images
    pat = df.groupby(GROUP_COL)[stratify_col].agg(
        lambda s: s.mode().iloc[0]).reset_index()
    strat = pat[stratify_col] if pat[stratify_col].value_counts().min() >= 2 else None
    p_tv, p_test = train_test_split(pat, test_size=test_frac,
                                    random_state=seed, stratify=strat)
    strat2 = p_tv[stratify_col] if strat is not None else None
    p_train, p_val = train_test_split(p_tv, test_size=val_frac / (1 - test_frac),
                                      random_state=seed, stratify=strat2)
    parts = []
    for name, p in [('train', p_train), ('val', p_val), ('test', p_test)]:
        part = df[df[GROUP_COL].isin(p[GROUP_COL])].reset_index(drop=True)
        part.to_csv(os.path.join(out_dir, f'{name}.csv'), index=False)
        parts.append(part)
    check_disjoint(*parts)
    return tuple(parts)


def load_splits(out_dir='splits', df=None):
    paths = {n: os.path.join(out_dir, f'{n}.csv') for n in ('train', 'val', 'test')}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'Missing split files: {missing}. Run make_splits first.')
    parts = [pd.read_csv(paths[n]) for n in ('train', 'val', 'test')]
    for part in parts:
        assert GROUP_COL in part.columns, \
            f'{out_dir} is an old image-wise split (no {GROUP_COL} column); delete it.'
    if df is not None:
        by_name = {os.path.basename(p): (p, m) for p, m in
                   zip(df['image_path'], df['mask_path'])}
        split_names = set()
        for part in parts:
            split_names |= set(os.path.basename(p) for p in part['image_path'])
        if split_names != set(by_name):
            raise ValueError(
                f'Split in {out_dir} does not match the current dataset '
                f'({len(split_names)} vs {len(by_name)} images). Delete {out_dir} to rebuild.')
        for part in parts:
            names = part['image_path'].map(os.path.basename)
            part['image_path'] = names.map(lambda n: by_name[n][0])
            part['mask_path'] = names.map(lambda n: by_name[n][1])
    check_disjoint(*parts)
    return tuple(parts)


def check_disjoint(train, val, test):
    imgs = [set(os.path.basename(p) for p in part['image_path']) for part in (train, val, test)]
    pats = [set(part[GROUP_COL]) for part in (train, val, test)]
    for a, b, lab in [(0, 1, 'train/val'), (0, 2, 'train/test'), (1, 2, 'val/test')]:
        assert not (imgs[a] & imgs[b]), f'{lab} image overlap'
        assert not (pats[a] & pats[b]), f'{lab} PATIENT overlap'
    return {n: f'{len(p)} images / {p[GROUP_COL].nunique()} patients'
            for n, p in zip(('train', 'val', 'test'), (train, val, test))}
