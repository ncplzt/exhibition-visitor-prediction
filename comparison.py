from prediction import VENUES, TYPES, choose, predict, get_conditions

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


