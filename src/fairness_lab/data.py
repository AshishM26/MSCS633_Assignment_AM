"""Load and validate original German Credit rows."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = ['status','month','credit_history','purpose','credit_amount','savings','employment','investment_as_income_percentage','personal_status','other_debtors','residence_since','property','age','installment_plans','housing','number_of_credits','skill_level','people_liable_for','telephone','foreign_worker','credit']
CODES = {'status':range(11,15),'credit_history':range(30,35),'purpose':list(range(40,50))+[410],'savings':range(61,66),'employment':range(71,76),'personal_status':range(91,96),'other_debtors':range(101,104),'property':range(121,125),'installment_plans':range(141,144),'housing':range(151,154),'skill_level':range(171,175),'telephone':range(191,193),'foreign_worker':range(201,203)}
CATEGORICAL = list(CODES.keys())
FEATURES = [c for c in COLUMNS if c not in ('credit','age','personal_status')]

def age_group(age):
    """Return 1 for age 25 and over, otherwise 0."""
    return (age >= 25).astype(int) if hasattr(age, "astype") else int(age >= 25)

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r'\s+', header=None)
    if df.shape != (1000,21): raise ValueError(f'Expected (1000, 21), got {df.shape}')
    df.columns = COLUMNS
    if df.isna().any().any(): raise ValueError('Missing values found')
    if set(df.credit.unique()) != {1,2}: raise ValueError('Unexpected credit labels')
    if not df.age.between(18,100).all(): raise ValueError('Implausible age')
    for col, codes in CODES.items():
        allowed = {'A'+str(x) for x in codes}
        if not set(df[col]).issubset(allowed): raise ValueError(f'Unexpected codes for {col}: {set(df[col])-allowed}')
    df['age_group'] = age_group(df.age)
    df['label'] = df.credit.map({1:1,2:0})
    df.index.name = 'row_id'
    return df

def split_data(df: pd.DataFrame, seed: int, test_size: float):
    strata = df.age_group.astype(str)+'_'+df.label.astype(str)
    if strata.value_counts().min() < 2: raise ValueError('Insufficient rows in a group/label stratum')
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strata)
    if set(train.index) & set(test.index): raise AssertionError('Train/test overlap')
    if len(train.groupby(['age_group','label'])) != 4 or len(test.groupby(['age_group','label'])) != 4: raise ValueError('All strata must appear in both partitions')
    return train, test
