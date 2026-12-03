"""전시 관람객 예측 및 운영 지원 CLI 프로그램."""
from pathlib import Path
import joblib
from prediction import VENUES, TYPES, choose, predict, get_conditions, show_prediction

BASE = Path(__file__).resolve().parent


def compare(models):
    print('\n[운영 조건별 비교]')
    row = get_conditions()
    axis = choose('비교할 조건', ['전시 공간', '기획/대관 구분', '요일'])
    print('다른 입력값을 고정한 가상 조건 비교이며 인과효과는 아닙니다.')
    variants = []
    if axis == '전시 공간':
        variants = [(v, dict(row, 공간명=v)) for v in VENUES]
    elif axis == '기획/대관 구분':
        variants = [(v, dict(row, 구분=v)) for v in TYPES]
    else:
        for i, label in enumerate(['월','화','수','목','금','토','일']):
            variants.append((label+'요일', dict(row, 요일=i, 주말여부=int(i>=5))))
        print('요일만 바꾸는 가상 비교: 월, 공휴일, 경과일수 및 과거 기록은 고정합니다.')
    results = [(label, predict(models, variant)[0]) for label, variant in variants]
    for label, count in results:
        print(f'{label}: {count:,}명')
    print(f'최대·최소 예측 차이: {max(v for _,v in results)-min(v for _,v in results):,}명')


def recommend(count):
    print('\n[전시 운영 방식 추천]')
    if count < 500:
        print('소규모 예상: 기본 안내 인력 유지, 홍보 및 관람객 유치 검토')
    elif count < 1000:
        print('중간 규모 예상: 혼잡 시간대 안내 인력 보강, 입장 대기 동선 점검')
    else:
        print('대규모 예상: 시간대별 입장 관리, 대기 공간 및 추가 안내 인력 검토')
    print('500명·1000명은 시연용 기준이며 실제 수용 인원이나 안전 기준이 아닙니다.')
    print('실제 운영은 공간 수용 인원, 시간대별 혼잡도, 시설 안전 규정을 별도로 확인하세요.')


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