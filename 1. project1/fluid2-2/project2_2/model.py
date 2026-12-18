"""
model.py — 멀티태스크 신경망 (scikit-learn MLP)
================================================
GM 회귀 + 전복 분류를 동시에 수행하는 모델.

구조:
  - MLPRegressor: GM 예측 (회귀)
  - MLPClassifier: 안정/불안정 분류 (이진)
  - 공통 아키텍처: 6→64→128→64 (ReLU, Adam)

교재 참조: 프로젝트 설명서 평가 루브릭
  - GM 예측 RMSE < 5%
  - 분류 정확도 > 90%
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
)
import joblib


FEATURE_COLS = [
    'shape_rect', 'shape_tri', 'shape_semi',
    'density_ratio', 'aspect_ratio', 'kg_offset',
]


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """데이터 전처리 및 분할."""
    X = df[FEATURE_COLS].values
    y_gm = df['GM'].values
    y_cls = df['stable'].values

    # 특성 정규화
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)

    # GM 정규화 (RMSE % 계산용)
    scaler_y = StandardScaler()
    y_gm_scaled = scaler_y.fit_transform(y_gm.reshape(-1, 1)).ravel()

    # 분할
    (X_train, X_test,
     y_gm_train, y_gm_test,
     y_cls_train, y_cls_test) = train_test_split(
        X_scaled, y_gm, y_cls,
        test_size=test_size, random_state=seed, stratify=y_cls
    )

    return {
        'X_train': X_train, 'X_test': X_test,
        'y_gm_train': y_gm_train, 'y_gm_test': y_gm_test,
        'y_cls_train': y_cls_train, 'y_cls_test': y_cls_test,
        'scaler_X': scaler_X, 'scaler_y': scaler_y,
    }


def train_regressor(data: dict) -> dict:
    """GM 회귀 모델 학습."""
    print("\n" + "="*60)
    print("  GM 회귀 모델 학습 (MLPRegressor)")
    print("="*60)

    reg = MLPRegressor(
        hidden_layer_sizes=(64, 128, 64),
        activation='relu',
        solver='adam',
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42,
        batch_size=32,
    )

    reg.fit(data['X_train'], data['y_gm_train'])

    # 예측 및 평가
    y_pred = reg.predict(data['X_test'])
    rmse = np.sqrt(mean_squared_error(data['y_gm_test'], y_pred))
    r2 = r2_score(data['y_gm_test'], y_pred)

    # RMSE를 GM 범위 대비 백분율로 계산
    gm_range = data['y_gm_test'].max() - data['y_gm_test'].min()
    rmse_pct = (rmse / gm_range) * 100 if gm_range > 0 else 0

    print(f"  RMSE:           {rmse:.4f} m")
    print(f"  RMSE (범위%):   {rmse_pct:.2f}%")
    print(f"  R² Score:       {r2:.4f}")
    print(f"  학습 에포크:     {reg.n_iter_}")

    return {
        'model': reg,
        'y_pred': y_pred,
        'rmse': rmse,
        'rmse_pct': rmse_pct,
        'r2': r2,
    }


def train_classifier(data: dict) -> dict:
    """전복 분류 모델 학습."""
    print("\n" + "="*60)
    print("  전복 분류 모델 학습 (MLPClassifier)")
    print("="*60)

    clf = MLPClassifier(
        hidden_layer_sizes=(64, 128, 64),
        activation='relu',
        solver='adam',
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42,
        batch_size=32,
    )

    clf.fit(data['X_train'], data['y_cls_train'])

    # 예측 및 평가
    y_pred = clf.predict(data['X_test'])
    acc = accuracy_score(data['y_cls_test'], y_pred)
    cm = confusion_matrix(data['y_cls_test'], y_pred)
    report = classification_report(
        data['y_cls_test'], y_pred,
        target_names=['불안정(전복)', '안정'],
    )

    print(f"  정확도:          {acc:.4f} ({acc*100:.1f}%)")
    print(f"  학습 에포크:     {clf.n_iter_}")
    print(f"\n  혼동 행렬:\n{cm}")
    print(f"\n  분류 리포트:\n{report}")

    return {
        'model': clf,
        'y_pred': y_pred,
        'accuracy': acc,
        'confusion_matrix': cm,
        'report': report,
    }


def cross_validate(df: pd.DataFrame):
    """5-fold 교차 검증."""
    print("\n" + "="*60)
    print("  5-Fold 교차 검증")
    print("="*60)

    X = df[FEATURE_COLS].values
    y_gm = df['GM'].values
    y_cls = df['stable'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 회귀 CV
    reg = MLPRegressor(
        hidden_layer_sizes=(64, 128, 64), activation='relu',
        solver='adam', max_iter=500, random_state=42,
    )
    reg_scores = cross_val_score(reg, X_scaled, y_gm,
                                  cv=5, scoring='r2')

    # 분류 CV
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 128, 64), activation='relu',
        solver='adam', max_iter=500, random_state=42,
    )
    clf_scores = cross_val_score(clf, X_scaled, y_cls,
                                  cv=5, scoring='accuracy')

    print(f"  회귀 R² (5-fold):   {reg_scores.mean():.4f} ± {reg_scores.std():.4f}")
    print(f"  분류 Acc (5-fold):  {clf_scores.mean():.4f} ± {clf_scores.std():.4f}")

    return reg_scores, clf_scores


def save_models(reg_result, clf_result, data, path="."):
    """모델 저장."""
    joblib.dump(reg_result['model'], f"{path}/gm_regressor.pkl")
    joblib.dump(clf_result['model'], f"{path}/stability_classifier.pkl")
    joblib.dump(data['scaler_X'], f"{path}/scaler_X.pkl")
    print(f"\n[저장 완료] {path}/gm_regressor.pkl, stability_classifier.pkl, scaler_X.pkl")
