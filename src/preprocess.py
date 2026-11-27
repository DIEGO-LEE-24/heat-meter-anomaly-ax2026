"""
한국지역난방공사 열원격검침 데이터 전처리 모듈

작성: 2026-04-26
프로젝트: 2026 AX 경진대회 - 한난 이상사용 분류 과제

기능:
    1. 원본 60개월 CSV 로딩 + Long format 변환
    2. 4단계 데이터 품질 분류 (Normal/Dormant/Inactive/Error)
    3. Modified Z-score 계산 (MAD 하한 0.5)
    4. 일별 요약 통계 생성
    5. Bad Data 룰 적용
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# ============================================
# 상수 정의
# ============================================

# Bad Data 룰 임계값
IQR_MULTIPLIER = 3.0          # IQR × N (Tukey's fence)
MAD_FLOOR = 0.5               # MAD 하한선 (degenerate 회피)
MOD_Z_THRESHOLD = 3.5         # Modified Z-score 임계값
ZERO_RUN_SHORT = 7            # 단기 0값 연속 일수
ZERO_RUN_LONG = 30            # 장기 0값 연속 일수

# 합리 범위 필터 (시간별 사용량)
HOURLY_MIN = -5
HOURLY_MAX = 200

# Modified Z 상수 (Iglewicz-Hoaglin 1993)
MOD_Z_CONST = 0.6745

# 컬럼 정의
HOUR_COLS = [f'{h}시' for h in range(1, 25)]
ID_COLS = ['날짜', '지사', '고객번호', '건물코드', '건물명',
           '기계실', '설치', '종별', '유형']

# 지사 실명 매핑 (한난 AX추진처 제공)
BRANCH_NAMES = {
    'Branch_0001': '강남', 'Branch_0002': '고양', 'Branch_0003': '광교',
    'Branch_0004': '광주전남', 'Branch_0005': '김해', 'Branch_0006': '대구',
    'Branch_0007': '동탄', 'Branch_0008': '분당', 'Branch_0009': '삼송',
    'Branch_0010': '세종', 'Branch_0011': '수원', 'Branch_0012': '양산',
    'Branch_0013': '용인', 'Branch_0014': '중앙', 'Branch_0015': '청주',
    'Branch_0016': '파주', 'Branch_0017': '판교', 'Branch_0018': '평택',
    'Branch_0019': '화성',
}

# ASOS 관측소 매핑 (지사별 1:1)
ASOS_STATIONS = {
    'Branch_0001': 108,  # 강남 → 서울
    'Branch_0004': 156,  # 광주전남 → 광주
    'Branch_0006': 143,  # 대구
    'Branch_0010': 239,  # 세종
    'Branch_0015': 131,  # 청주
    # 나머지 지사는 인근 ASOS 매핑 필요시 추가
}


# ============================================
# 데이터 로딩 함수
# ============================================

def load_monthly_file(file_path: Path) -> pd.DataFrame:
    """
    월별 gzip CSV 파일 로딩

    Args:
        file_path: anonymized_YYYYMM.csv.gz 경로

    Returns:
        DataFrame with 34 columns
    """
    df = pd.read_csv(file_path, compression='gzip', encoding='utf-8')
    df['날짜'] = pd.to_datetime(df['날짜'])
    return df


def find_all_monthly_files(data_raw_dir: Path) -> list:
    """raw 디렉토리에서 모든 anonymized_*.csv.gz 파일 찾기"""
    return sorted(data_raw_dir.rglob("anonymized_*.csv.gz"))


def filter_reasonable_range(df: pd.DataFrame, 
                             hour_cols: list = None) -> pd.DataFrame:
    """시간별 컬럼이 합리 범위 (-5 ~ 200 Gcal)인 행만 유지"""
    if hour_cols is None:
        hour_cols = HOUR_COLS

    filtered = df.copy()
    for col in hour_cols:
        if col in filtered.columns:
            filtered = filtered[filtered[col].between(HOURLY_MIN, HOURLY_MAX)]
    return filtered


# ============================================
# Bad Data 룰 함수
# ============================================

def detect_negative(series: pd.Series) -> pd.Series:
    """음수값 탐지 (센서 오류)"""
    return series < 0


def calc_iqr_bounds(series: pd.Series, multiplier: float = IQR_MULTIPLIER) -> Tuple[float, float]:
    """
    IQR × N 기반 이상치 경계 계산 (Tukey's fence)

    Returns:
        (lower_bound, upper_bound)
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - multiplier * iqr, q3 + multiplier * iqr


def detect_extreme_iqr(values: pd.Series, 
                        lower: float, 
                        upper: float) -> pd.Series:
    """IQR 기준 극단값 탐지"""
    return (values > upper) | (values < lower)


def calc_zero_runs(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    연속 0값 구간 탐지

    Args:
        daily_df: 일별 데이터 (날짜, 설치, 일_합계 포함)

    Returns:
        zero_runs DataFrame (설치, start_date, end_date, duration)
    """
    df = daily_df.sort_values(['설치', '날짜']).copy()
    df['is_zero'] = (df['일_합계'] == 0)
    df['zero_group'] = (
        df.groupby('설치', observed=True)['is_zero']
        .transform(lambda x: (x != x.shift()).cumsum())
    )

    zero_runs = df[df['is_zero']].groupby(
        ['설치', 'zero_group'], observed=True
    ).agg(
        start_date=('날짜', 'min'),
        end_date=('날짜', 'max'),
        duration=('is_zero', 'count'),
    ).reset_index()

    return zero_runs


# ============================================
# 4단계 품질 분류
# ============================================

def classify_quality(daily_df: pd.DataFrame,
                      zero_runs: pd.DataFrame,
                      install_iqr_bounds: dict,
                      total_days: int = 1826) -> pd.DataFrame:
    """
    4단계 데이터 품질 분류

    Args:
        daily_df: 일별 요약 데이터
        zero_runs: 연속 0값 구간 정보
        install_iqr_bounds: {설치ID: (lower, upper)} 딕셔너리
        total_days: 5년 = 1826일

    Returns:
        quality 컬럼 추가된 DataFrame
        - normal: 정상
        - dormant_short: 7-29일 0값 연속
        - dormant_long: 30일+ 0값 연속
        - inactive_install: 5년 전체 0
        - error_extreme: IQR×3 극단값
        - error_negative: 음수값
    """
    df = daily_df.copy()

    # 1. 음수 플래그
    df['_neg'] = df['일_합계'] < 0

    # 2. 극단값 플래그 (IQR×3)
    df['_extreme'] = False
    for install, (lower, upper) in install_iqr_bounds.items():
        mask = df['설치'] == install
        df.loc[mask, '_extreme'] = (
            (df.loc[mask, '일_합계'] > upper) | 
            (df.loc[mask, '일_합계'] < lower)
        )

    # 3. 0값 구간 매핑
    zero_lookup = {}
    for _, row in zero_runs.iterrows():
        key = row['설치']
        zero_lookup.setdefault(key, []).append(
            (row['start_date'], row['end_date'], row['duration'])
        )

    def get_zero_class(row):
        install = row['설치']
        date = row['날짜']
        if install in zero_lookup:
            for start, end, duration in zero_lookup[install]:
                if start <= date <= end:
                    if duration >= total_days:
                        return 'inactive'
                    elif duration >= ZERO_RUN_LONG:
                        return 'dormant_long'
                    elif duration >= ZERO_RUN_SHORT:
                        return 'dormant_short'
        return ''

    df['_zero_class'] = ''
    zero_mask = df['일_합계'] == 0
    df.loc[zero_mask, '_zero_class'] = df[zero_mask].apply(get_zero_class, axis=1)

    # 종합 분류
    def classify(row):
        if row['_neg']:
            return 'error_negative'
        if row['_extreme']:
            return 'error_extreme'
        if row['_zero_class'] == 'inactive':
            return 'inactive_install'
        if row['_zero_class'] == 'dormant_long':
            return 'dormant_long'
        if row['_zero_class'] == 'dormant_short':
            return 'dormant_short'
        return 'normal'

    df['quality'] = df.apply(classify, axis=1)

    # 임시 컬럼 제거
    df = df.drop(columns=['_neg', '_extreme', '_zero_class'])
    return df


# ============================================
# Modified Z-score 계산
# ============================================

def calc_mad_stats(series: pd.Series) -> dict:
    """열량계별 중앙값 + MAD 계산"""
    median = series.median()
    mad = (series - median).abs().median()
    return {'median_inst': median, 'mad_inst': mad}


def calc_modified_z(values: pd.Series,
                     median: float,
                     mad: float,
                     mad_floor: float = MAD_FLOOR) -> pd.Series:
    """
    Modified Z-score 계산 (Iglewicz-Hoaglin 1993)

    공식: Z = 0.6745 × (x - median) / max(MAD, mad_floor)

    MAD 하한선 적용 → degenerate distribution 회피
    """
    mad_safe = max(mad, mad_floor)
    if mad_safe == 0:
        return pd.Series(0, index=values.index)
    return MOD_Z_CONST * (values - median) / mad_safe


def detect_outliers_modified_z(values: pd.Series,
                                 median: float,
                                 mad: float,
                                 threshold: float = MOD_Z_THRESHOLD,
                                 mad_floor: float = MAD_FLOOR) -> pd.Series:
    """Modified Z >= threshold인 행 탐지"""
    z_scores = calc_modified_z(values, median, mad, mad_floor)
    return z_scores.abs() >= threshold


# ============================================
# 일별 요약 함수
# ============================================

def aggregate_daily_summary(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Long format 데이터 → 일별 요약 통계

    Returns:
        일별 통계: 합계, 평균, 최대, 최소, 표준편차, 피크시간, 유효시간수
    """
    return df_long.groupby(
        ['날짜', '지사', '고객번호', '건물코드', '건물명',
         '기계실', '설치', '종별'],
        observed=True
    ).agg(
        일_합계=('사용량', 'sum'),
        일_평균=('사용량', 'mean'),
        일_최대=('사용량', 'max'),
        일_최소=('사용량', 'min'),
        일_표준편차=('사용량', 'std'),
        일_피크시간=('사용량', lambda s: s.values.argmax() + 1 if len(s) > 0 else -1),
        유효시간수=('사용량', 'count'),
    ).reset_index()


def melt_to_long_format(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wide format (1시~24시 컬럼) → Long format (시간/사용량)
    """
    df = df.copy()
    df['날짜'] = pd.to_datetime(df['날짜'])

    df_long = df.melt(
        id_vars=ID_COLS,
        value_vars=HOUR_COLS,
        var_name='시간_str',
        value_name='사용량'
    )
    df_long['시간'] = df_long['시간_str'].str.replace('시', '').astype(int)
    df_long = df_long.drop(columns=['시간_str'])
    return df_long


# ============================================
# 메모리 최적화
# ============================================

def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame 메모리 최적화
    - 문자열 → category
    - float64 → float32
    - 작은 정수 → int8/int16
    """
    df = df.copy()

    # 카테고리 변환
    cat_cols = ['지사', '고객번호', '건물코드', '건물명', '기계실', '설치', '종별']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')

    # 정수 다운캐스팅
    if '일_피크시간' in df.columns:
        df['일_피크시간'] = df['일_피크시간'].astype('int8')
    if '유효시간수' in df.columns:
        df['유효시간수'] = df['유효시간수'].astype('int8')

    # float 다운캐스팅
    float_cols = ['일_합계', '일_평균', '일_최대', '일_최소', '일_표준편차']
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype('float32')

    return df


# ============================================
# 통합 파이프라인
# ============================================

def process_one_month(file_path: Path) -> Tuple[pd.DataFrame, dict]:
    """
    한 달 파일 전체 처리 파이프라인

    Returns:
        (daily_summary, stats)
        stats: {'total_rows', 'bad_count', 'bad_ratio'}
    """
    # 1. 로딩
    df = load_monthly_file(file_path)

    # 2. Long format 변환
    df_long = melt_to_long_format(df)

    # 3. Bad Data 분리 (NaN, 음수)
    bad_count = (df_long['사용량'].isna() | (df_long['사용량'] < 0)).sum()
    clean = df_long[~(df_long['사용량'].isna() | (df_long['사용량'] < 0))].copy()

    # 4. 일별 요약
    daily_summary = aggregate_daily_summary(clean)

    # 통계
    total = len(df_long)
    stats = {
        'total_rows': total,
        'bad_count': bad_count,
        'bad_ratio': bad_count / total * 100 if total > 0 else 0
    }

    return daily_summary, stats


# ============================================
# 메인 (테스트용)
# ============================================

if __name__ == "__main__":
    print("preprocess.py 모듈 로드 성공")
    print(f"  - IQR 배수: {IQR_MULTIPLIER}")
    print(f"  - MAD 하한: {MAD_FLOOR}")
    print(f"  - Modified Z 임계: {MOD_Z_THRESHOLD}")
    print(f"  - Zero run short: {ZERO_RUN_SHORT}일")
    print(f"  - Zero run long: {ZERO_RUN_LONG}일")
