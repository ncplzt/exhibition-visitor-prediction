from datetime import date
import math
import pandas as pd
import holidays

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


