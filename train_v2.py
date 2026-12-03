from pathlib import Path
import pandas as pd
import joblib
import holidays
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'dataset' / 'exhibition_data.xlsx'
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    sheets = pd.read_excel(DATA_PATH, sheet_name=[f'{y}년(전시)' for y in (2023, 2024, 2025)])
    data = pd.concat(sheets.values(), ignore_index=True)
    data.columns = data.columns.str.strip()
    data['일자'] = pd.to_datetime(data['일자'].astype(str).str.replace(r'\.0$', '', regex=True), format='mixed', errors='coerce')
    data['합계'] = pd.to_numeric(data['합계'].astype(str).str.replace(',', ''), errors='coerce')
    data = data.dropna(subset=['일자', '합계']).copy()
    data['연도'] = data['일자'].dt.year
    data['월'] = data['일자'].dt.month
    data['요일'] = data['일자'].dt.dayofweek
    data['주말여부'] = (data['요일'] >= 5).astype(int)
    data['계절'] = (data['월'] % 12 // 3).astype(str)
    kr = holidays.KR(years=[2023, 2024, 2025])
    data['공휴일'] = data['일자'].map(lambda d: int(d.date() in kr))
    # 첫 관측일을 개막일의 근사값으로 사용. 실제 개막일과 다를 수 있음.
    start = data.groupby(['작품명', '공간명', '대관사'], dropna=False)['일자'].transform('min')
    data['경과일수'] = (data['일자'] - start).dt.days
    return data.sort_values('일자').reset_index(drop=True)


def main():
    data = load_data()
    cat = ['공간명', '구분', '대관사', '계절']
    num = ['연도', '월', '요일', '주말여부', '공휴일', '경과일수']
    features = cat + num
    for c in cat:
        data[c] = data[c].fillna('미상').astype(str)
    train = data[data['연도'].isin([2023, 2024])].reset_index(drop=True)
    test = data[data['연도'] == 2025].reset_index(drop=True)
    print('학습 데이터:', len(train), '테스트 데이터:', len(test), flush=True)
    # 2023년 학습 / 2024년 검증: 2025년은 튜닝에 사용하지 않음.
    fit_idx = train.index[train['연도'] == 2023].to_numpy()
    val_idx = train.index[train['연도'] == 2024].to_numpy()
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat),
        ('num', SimpleImputer(strategy='median'), num),
    ])
    candidates = [
        ('릿지회귀', Ridge(), {'model__alpha': [1, 10, 100]}),
        ('랜덤포레스트', RandomForestRegressor(random_state=42, n_jobs=1), {'model__n_estimators': [100], 'model__max_depth': [5, 10, None], 'model__min_samples_leaf': [3, 10]}),
        ('그래디언트 부스팅', GradientBoostingRegressor(random_state=42), {'model__n_estimators': [100, 200], 'model__max_depth': [2, 3], 'model__learning_rate': [0.05, 0.1]}),
    ]
    results = []
    best = None
    best_score = float('-inf')
    for name, model, params in candidates:
        print('학습 중:', name, flush=True)
        pipe = Pipeline([('preprocess', pre), ('model', model)])
        search = GridSearchCV(pipe, params, cv=[(fit_idx, val_idx)], scoring='r2', n_jobs=1, error_score='raise')
        search.fit(train[features], train['합계'])
        results.append({'모델': name, '2024 검증 R²': search.best_score_, '설정': str(search.best_params_)})
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best = search.best_estimator_
            best_name = name
    results_df = pd.DataFrame(results).sort_values('2024 검증 R²', ascending=False)
    print('\n[2024 검증 결과]\n', results_df.to_string(index=False))
    pred = best.predict(test[features]).clip(min=0)
    metrics = {'모델': best_name, 'R²': r2_score(test['합계'], pred), 'MAE': mean_absolute_error(test['합계'], pred), 'RMSE': mean_squared_error(test['합계'], pred)**0.5}
    print('\n[2025 평가 결과]\n', pd.DataFrame([metrics]).to_string(index=False))
    joblib.dump(best, MODEL_DIR / 'exhibition_model_v2.joblib')
    results_df.to_csv(MODEL_DIR / 'model_comparison_v2.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([metrics]).to_csv(MODEL_DIR / 'evaluation_v2.csv', index=False, encoding='utf-8-sig')
    print('모델 저장 완료:', MODEL_DIR / 'exhibition_model_v2.joblib')


if __name__ == '__main__':
    main()