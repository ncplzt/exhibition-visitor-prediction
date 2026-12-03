"""전시 관람객 예측 및 운영 지원 CLI 프로그램."""
from pathlib import Path
import joblib
from recommendation import recommend
from comparison import compare
from prediction import get_conditions, show_prediction

BASE = Path(__file__).resolve().parent


def main():
    try:
        models = {v: joblib.load(BASE / 'models' / f'exhibition_model_v{v}.joblib') for v in (2,3)}
    except FileNotFoundError as e:
        print('모델 파일이 없습니다. train_v2.py와 train_v3.py를 먼저 실행하세요.', e)
        return
    last = None
    while True:
        print('\n' + '='*40)
        print('전시 관람객 예측 및 운영 지원 프로그램')
        print('1. 일일 관람객 수 예측\n2. 운영 조건별 관람객 비교\n3. 전시 운영 방식 추천\n0. 종료')
        choice = input('원하는 기능을 선택하세요: ').strip()
        try:
            if choice == '0':
                print('프로그램을 종료합니다.')
                break
            elif choice == '1':
                last = show_prediction(models, get_conditions())
            elif choice == '2':
                compare(models)
            elif choice == '3':
                if last is None or input('직전 예측 결과를 사용하시겠습니까? (y/n): ').lower().strip() != 'y':
                    last = show_prediction(models, get_conditions())
                recommend(last)
            else:
                print('0~3 중 선택하세요.')
        except ValueError as e:
            print('입력 또는 예측 오류:', e)


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n프로그램을 종료합니다.')