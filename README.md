# 강화학습 기반 공공 비축물자 재고 관리

서울 공공자전거(따릉이) 실측 수요 데이터를 활용하여, 리드타임과 수요 불확실성이 존재하는
재고 관리 문제를 **Policy Gradient with baseline** 으로 학습한 프로젝트입니다.
학습된 정책이 무주문·고정주문·그리디 등 단순 휴리스틱 대비 우월함을 다중 시드 신뢰구간으로 검증하였습니다.

- **트랙**: 데이터사이언스인공지능 트랙
- **작성자**: A70028 고세영

## 주요 결과

| 전략 | 평균 보상 | 95% 신뢰구간 | 평균 품절량 |
| --- | --- | --- | --- |
| 무주문 | -62,622 | ±1,205 | 12,484 |
| 고정주문 | -12,800 | ±592 | 2,100 |
| 그리디 | -10,682 | ±506 | 1,842 |
| **RL 정책** | **-3,780** | **±614** | **242** |

RL 정책은 가장 강력한 휴리스틱인 그리디 대비 평균 보상 약 65% 향상, 품절량 약 87% 감소를 달성하였습니다.

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `main_rl_inventory.ipynb` | 전처리부터 환경 정의·학습·실험까지 전체 코드 |
| `demand_series.json` | 전처리 결과 (대여소 02715의 일별 수요 353일치) |
| `policy_bike_stock.pt` | 학습된 정책 모델 (가중치) |
| `RL_Project.ppt` | 발표자료 (보고서) |

## 실행 방법

본 코드는 **Google Colab** 환경에서 작성·실행되었습니다.

### 빠른 재현 (권장)
원본 CSV 없이 `demand_series.json`만으로 바로 실행할 수 있습니다.

1. `main_rl_inventory.ipynb`를 Colab에서 엽니다.
2. `demand_series.json`을 Google Drive(`/content/drive/MyDrive/`)에 둡니다.
3. **전처리 셀(원본 CSV를 읽는 앞부분)은 건너뛰고**, 데이터 로드 셀(셀 1)부터
   순서대로 실행합니다. 일부 셀은 앞 셀에서 생성한 변수를 사용하므로 반드시 순서대로 실행해야 합니다.

### 전처리부터 재현
1. [서울 열린데이터광장](https://data.seoul.go.kr/dataList/OA-15245/F/1/datasetView.do)에서
   「서울특별시 공공자전거 이용정보(시간대별)」 2025년 1~12월 CSV를 내려받습니다.
2. CSV들을 Google Drive의 `ddareungi_2025` 폴더에 모은 뒤, 노트북 앞부분의
   전처리 셀을 실행하면 `demand_series.json`이 생성됩니다.

## 학습된 모델

학습된 정책 모델은 `policy_bike_stock.pt`로 저장소에 포함되어 있습니다.

```python
policy = PolicyNet(s_dim=4, a_dim=6)
policy.load_state_dict(torch.load("policy_bike_stock.pt"))
policy.eval()
```

## 실험 환경

- Python 3, PyTorch, NumPy, pandas, Matplotlib
- 강화학습 알고리즘: Policy Gradient with baseline
- 주요 하이퍼파라미터: 에피소드 3,000 / 할인율 0.99 / 학습률 2e-3 / 엔트로피 계수 0.01 / 보상 스케일 0.001
