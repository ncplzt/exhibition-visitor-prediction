import pandas as pd
from pathlib import Path

# 엑셀 파일 위치: exhibition/dataset/exhibition_data.xlsx
DATA_PATH = Path("dataset") / "exhibition_data.xlsx"
SHEETS = ["2023년(전시)", "2024년(전시)", "2025년(전시)"]

def main():
    if not DATA_PATH.exists():
        print(f"엑셀 파일을 찾을 수 없습니다: {DATA_PATH}")
        print("dataset 폴더 안에 exhibition_data.xlsx 파일이 있는지 확인하세요.")
        return

    excel = pd.ExcelFile(DATA_PATH)
    print("전체 시트 목록:")
    print(excel.sheet_names)

    frames = []
    for sheet in SHEETS:
        df = pd.read_excel(DATA_PATH, sheet_name=sheet)
        df["연도_시트"] = sheet
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # 날짜 형식 통일: 20230101 숫자형과 2025-01-01 문자열 모두 처리
    date_text = data["일자"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    data["일자"] = pd.to_datetime(date_text, format="mixed", errors="coerce")
    data["연도"] = data["일자"].dt.year
    data["월"] = data["일자"].dt.month
    data["요일"] = data["일자"].dt.dayofweek
    data["주말여부"] = data["요일"].map(
        lambda x: "주말" if pd.notna(x) and x >= 5 else "평일"
    )

    print("\n[1] 데이터 크기")
    print(f"행: {data.shape[0]}, 열: {data.shape[1]}")

    print("\n[2] 상위 5개 행")
    print(data.head())

    print("\n[3] 열별 자료형")
    print(data.dtypes)

    print("\n[4] 열별 결측치 개수")
    print(data.isna().sum())

    print("\n[5] 완전히 동일한 중복 행 개수")
    print(data.drop(columns=["연도_시트"]).duplicated().sum())

    print("\n[6] 날짜 변환 실패 개수")
    print(data["일자"].isna().sum())

    print("\n[7] 관람객 수 기초 통계 (합계)")
    print(data["합계"].describe())

    print("\n[8] 공간별 관람객 수")
    print(data.groupby("공간명")["합계"].agg(["count", "mean", "median", "min", "max"]).round(1))

    print("\n[9] 운영 구분별 관람객 수")
    print(data.groupby("구분")["합계"].agg(["count", "mean", "median", "min", "max"]).round(1))

    print("\n[10] 월별 관람객 수 평균")
    print(data.groupby("월")["합계"].agg(["count", "mean", "median"]).round(1))

    print("\n[11] 요일별 관람객 수 평균 (월=0, 일=6)")
    print(data.groupby("요일")["합계"].agg(["count", "mean", "median"]).round(1))

    print("\n[12] 평일/주말 관람객 수")
    print(data.groupby("주말여부")["합계"].agg(["count", "mean", "median"]).round(1))

    print("\n[13] 0명 관람 기록")
    zero_count = (data["합계"] == 0).sum()
    print(f"{zero_count}건 ({zero_count / len(data) * 100:.2f}%)")

    print("\n[14] IQR 기준 이상치 참고값")
    q1 = data["합계"].quantile(0.25)
    q3 = data["합계"].quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)
    outlier_count = (data["합계"] > upper).sum()
    print(f"Q1={q1:.2f}, Q3={q3:.2f}, 상한={upper:.2f}")
    print(f"상한 초과 관측치: {outlier_count}건")
    print("※ 실제 고관람일 수 있으므로 자동 삭제하지 않고 원자료를 확인해야 합니다.")

    print("\n[15] 예측 변수 선정 참고")
    print("초기 입력 후보: 공간명, 구분, 연도, 월, 요일, 주말여부")
    print("예측 대상: 합계")
    print("유료/무료는 합계와 직접적으로 연결되므로 입력 변수에서 제외합니다.")

if __name__ == "__main__":
    main()
