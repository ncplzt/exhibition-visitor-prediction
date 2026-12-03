"""전시 관람객 예측 및 운영 지원 CLI 프로그램."""
from pathlib import Path
from datetime import date
import math
import pandas as pd
import joblib
import holidays

BASE = Path(__file__).resolve().parent
VENUES = ['한가람미술관', '서예박물관', '디자인미술관']
TYPES = ['기획', '대관']


def choose(prompt, options):
    while True:
        print(prompt)
        for i, option in enumerate(options, 1):
            print(f'  {i}. {option}')
        value = input('선택: ').strip()
        if value.isdigit() and 1 <= int(value) <= len(options):
            return options[int(value)-1]
        print('목록의 번호를 입력하세요.')


def get_date(prompt):
    while True:
        try:
            return date.fromisoformat(input(prompt + ' (YYYY-MM-DD): ').strip())
        except ValueError:
            print('예: 2026-12-05')


def get_history(max_days):
    if max_days == 0:
        print('개막일 예측: 이전 관람객 기록 없이 진행합니다.')
        return []
    while True:
        print(f'입력 가능한 이전 기록: 최대 {max_days}일치')
        raw = input('예측일 이전의 실제 일별 관람객 수 (오래된 순서, 쉼표 구분, 없으면 Enter): ').strip()
        if not raw:
            return []
        try:
            values = [int(x.strip()) for x in raw.split(',')]
            if min(values) >= 0:
                if len(values) > max_days:
                    print(f'기록이 너무 많습니다. 최대 {max_days}일치만 다시 입력하세요.')
                    continue
                return values
        except ValueError:
            pass
        print('0 이상의 정수를 쉼표로 구분해 입력하세요. 예: 300,450,520')


def make_row(title, venue, kind, organizer, start, target, history):
    if target < start:
        raise ValueError('예측일은 전시 시작일 이후여야 합니다.')
    if len(history) > (target-start).days:
        raise ValueError('이전 일별 기록 수가 전시 경과 일수보다 많습니다.')
    return {'작품명': title, '공간명': venue, '구분': kind, '대관사': organizer,
            '계절': str(target.month % 12 // 3), '연도': target.year,
            '월': target.month, '요일': target.weekday(), '주말여부': int(target.weekday() >= 5),
            '공휴일': int(target in holidays.KR(years=[target.year])),
            '경과일수': (target-start).days,
            '직전기록관람객': history[-1] if history else float('nan'),
            '최근7기록평균': sum(history[-7:])/len(history[-7:]) if history else float('nan'),
            '이전관람객평균': sum(history)/len(history) if history else float('nan'),
            '이전기록유무': int(bool(history))}


def predict(models, row):
    version = 3 if row['이전기록유무'] else 2
    model = models[version]
    frame = pd.DataFrame([row])[list(model.feature_names_in_)]
    result = float(model.predict(frame)[0])
    if not math.isfinite(result):
        raise ValueError('유효한 예측값을 얻지 못했습니다.')
    return max(0, round(result)), version


def get_conditions():
    title = input('전시 작품명: ').strip() or '미상'
    venue = choose('전시 공간', VENUES)
    kind = choose('운영 구분', TYPES)
    organizer = input('대관사 (모르면 Enter): ').strip() or '미상'
    start = get_date('전시 시작일')
    while True:
        target = get_date('예측일')
        if target >= start:
            break
        print('예측일은 전시 시작일과 같거나 이후여야 합니다. 다시 입력하세요.')
    history = get_history((target-start).days)
    return make_row(title, venue, kind, organizer, start, target, history)


def show_prediction(models, row):
    count, version = predict(models, row)
    print(f'\n예상 일일 관람객 수: {count:,}명 (모델 {version}차)')
    if version == 2:
        print('이전 기록이 없는 예측은 불확실성이 높습니다.')
    return count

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