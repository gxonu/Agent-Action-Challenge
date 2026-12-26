"""Macro-F1을 최대화하는 클래스별 bias를 좌표 상승으로 찾는다.

예측은 argmax(probs + bias). 클래스 하나씩 돌아가며 격자 후보 중 Macro-F1이
가장 높아지는 값을 채택하고, 이를 여러 바퀴 반복한다.

주의: 튜닝한 검증셋에서의 점수는 과대평가된다. 모델 비교는 튜닝 전 점수로 하고,
튜닝 후 점수는 제출 기대치로만 쓴다 (docs/validation-playbook.md §3).

사용 예:
    bias, before, after = tune_bias(val_probs, val_labels)
    pred = (test_probs + bias).argmax(axis=1)
"""
import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y_true, probs, bias=None):
    scores = probs if bias is None else probs + bias
    return f1_score(y_true, scores.argmax(axis=1), average="macro")


def tune_bias(probs, y_true, grid=np.linspace(-0.3, 0.3, 13), rounds=3):
    """probs: (N, C) 확률, y_true: (N,) 정답 인덱스.

    반환: (bias (C,), 튜닝 전 Macro-F1, 튜닝 후 Macro-F1)
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    bias = np.zeros(probs.shape[1])
    before = best = macro_f1(y_true, probs)

    for _ in range(rounds):
        improved = False
        for c in range(probs.shape[1]):
            for value in grid:
                trial = bias.copy()
                trial[c] = value
                score = macro_f1(y_true, probs, trial)
                if score > best:
                    best, bias, improved = score, trial, True
        if not improved:
            break
    return bias, before, best
