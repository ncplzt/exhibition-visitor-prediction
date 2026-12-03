"""
전시 관람객 수 예측 모델 학습 코드
실행 위치: exhibition 프로젝트 폴더
필요 패키지: panddas, openpyxl, scikit-learn, joblib
"""

from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# 엑셀 파일 경로 설정
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "exhibition_data.xlsx"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 데이터 불러오기
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"엑셀 파일을 찾을 수 없습니다: {DATA_PATH}"
        )

    sheet_names = [
        "2023년(전시)",
        "2024년(전시)",
        "2025년(전시)"
    ]

    sheets = pd.read_excel(
        DATA_PATH,
        sheet_name=sheet_names
    )

    data = pd.concat(sheets.values(), ignore_index=True)

    # 날짜 데이터 변환
    data["일자"] = pd.to_datetime(data["일자"].astype(str).str.replace(r"\.0$", "", regex=True), format="mixed", errors="coerce")
    data = data.dropna(subset=["일자", "합계"])

    # 날짜 관련 변수 생성
    data["연도"] = data["일자"].dt.year
    data["월"] = data["일자"].dt.month
    data["요일"] = data["일자"].dt.dayofweek
    data["주말여부"] = (data["요일"] >= 5).astype(int)

    return data

def main():
    data = load_data()
    # 유료/무료는 합계와 직접 연결되므로 입력 변수에서 제외
    categorical_features = ["공간명", "구분"]
    numeric_features = ["연도", "월", "요일", "주말여부"]
    feature_columns = categorical_features + numeric_features
    target_column = "합계"
    print("전체 데이터 수:", len(data))
    print("연도별 데이터 수:")
    print(data["연도"].value_counts().sort_index())
    # 시간 순서를 지켜 2023~2024년 학습, 2025년 테스트
    train_data = data[data["연도"].isin([2023, 2024])].copy()
    test_data = data[data["연도"] == 2025].copy()

    X_train = train_data[feature_columns]
    y_train = train_data[target_column]
    X_test = test_data[feature_columns]
    y_test = test_data[target_column]

    print(f"학습 데이터: {len(X_train)}건 (2023~2024년)")
    print(f"테스트 데이터: {len(X_test)}건 (2025년)")

    preprocess = ColumnTransformer(
        transformers=[
            ("categorical",
             Pipeline([
                 ("imputer", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore"))
             ]),
             categorical_features),
            ("numeric",
             Pipeline([
                 ("imputer", SimpleImputer(strategy="median"))
             ]),
             numeric_features)
        ]
    )

    models = {
        "선형회귀": LinearRegression(),
        "릿지회귀": Ridge(alpha=1.0),
        "의사결정나무": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=10, random_state=42
        ),
        "랜덤포레스트": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
        "그래디언트부스팅": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=2,
            random_state=42
        )
    }

    results = []
    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocess", preprocess),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5

        results.append({
            "모델": name,
            "R²": round(r2, 4),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2)
        })
        fitted_models[name] = pipeline

    results_df = pd.DataFrame(results).sort_values(
        by="R²", ascending=False
    )
    print("\n[모델 성능 비교]")
    print(results_df.to_string(index=False))

    # R²가 가장 높은 모델 선택
    best_name = results_df.iloc[0]["모델"]
    best_model = fitted_models[best_name]

    model_path = MODEL_DIR / "exhibition_model.joblib"
    joblib.dump(best_model, model_path)

    print(f"\n선정 모델: {best_name}")
    print(f"모델 저장 위치: {model_path}")

    # 재현을 위해 평가 결과도 저장
    results_df.to_csv(MODEL_DIR / "model_comparison.csv",
                      index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()