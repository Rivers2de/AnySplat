# AnySplat Gaussian 후보 축소 ablation 보고서

> 실험 상태: **완료 (100%)**  
> 기존 4-condition zero-shot ablation, SH2/stride2 5k 실험, VGGT 24/18/12/8/6-layer 축소 및 18-layer 1k distillation의 held-out GT 결과 집계까지 완료했다.

## 1. 실험 목적

AnySplat의 입력 해상도와 입력 view 수를 유지하면서 Gaussian 후보 수를 줄였을 때 실제 Gaussian 생성 시간이 감소하는지 확인했다. 후보 수가 같더라도 구조적인 격자 축소와 confidence 기반 비정형 선택의 실행 비용 및 품질이 다른지도 함께 비교했다.

## 2. 실험 설정

- GPU: NVIDIA RTX A6000
- 모델: 공식 `lhjiang/anysplat` checkpoint
- 데이터: RE10K test scene 3개
- 입력: scene당 5 views, 448x448
- 품질 평가: 입력 사이에 위치한 held-out GT 4 views/scene, 총 12장
- 시간 반복: scene당 5회, 조건당 총 15회
- warm-up: 조건별 2회
- 시간 범위: `model.inference`만 포함
- 제외 항목: 모델 로드, JPEG decode, 전처리, target 렌더링, metric 계산, 파일 저장

GT target image는 encoder에 넣지 않았다. AnySplat이 예측한 5개 context camera와 RE10K GT context camera 사이의 Sim(3)을 구한 뒤, 동일 변환을 GT target pose에 적용해 novel view를 렌더링했다. 따라서 기존 `eval_nvs.py`처럼 target image로 target pose를 다시 추정하는 누수는 없다.

## 3. 비교 조건

| 조건 | 후보 비율 | 방식 |
|---|---:|---|
| Baseline | 100% | 모든 픽셀 위치에서 Gaussian 후보 생성 |
| Output stride 2 | 25% | 2x2 규칙 격자를 pooling한 뒤 Gaussian head 실행 |
| Pre-head Top-K 50% | 50% | confidence 상위 절반을 비정형 선택 |
| Pre-head Top-K 25% | 25% | confidence 상위 1/4을 비정형 선택 |

### 3.1 기존 AnySplat 구조

기존 구조의 Gaussian 생성 흐름은 다음과 같다.

```text
5 x 448x448 RGB
  -> VGGT aggregator
  -> camera head + point/depth head
  -> view별 448x448 3D point map과 confidence
  -> full-resolution DPT Gaussian parameter head
  -> 1,003,520 Gaussian 후보 (5 x 448 x 448)
  -> confidence-weighted voxel fusion
  -> Gaussian adapter
  -> 최종 3D Gaussians
```

기존에는 입력 픽셀마다 하나의 Gaussian 후보를 생성한 뒤 voxelization에서 가까운 후보를 합쳤다. 즉 많은 후보가 최종 단계에서 합쳐지더라도, Gaussian parameter head는 그 전에 모든 픽셀 위치를 처리했다.

### 3.2 공통으로 추가한 설정

기존 checkpoint를 그대로 읽을 수 있도록 layer 크기와 학습 parameter는 변경하지 않고 다음 runtime 설정만 추가했다.

| 설정 | 기본값 | 역할 |
|---|---:|---|
| `gaussian_output_stride` | 1 | 규칙 격자 기반 Gaussian 후보 축소 비율 |
| `scale_gaussians_for_output_stride` | `true` | stride 적용 후 Gaussian 크기와 covariance 보정 |
| `prehead_topk` | `false` | confidence 기반 sparse 후보 선택 활성화 |
| `prehead_topk_ratio` | 1.0 | Top-K로 유지할 후보 비율 |

기본값에서는 기존 dense 경로와 동일하게 동작한다. 따라서 baseline과 변형 조건은 동일한 공식 pretrained weight를 사용하며, 이번 ablation을 위해 fine-tuning하거나 weight를 변경하지 않았다.

### 3.3 Output stride 2 구조 변경

Stride 2에서는 point/depth head가 만든 full-resolution 3D point map을 2x2 block으로 묶는다. 각 block의 3D 위치는 confidence-weighted average로 계산하고, 대표 confidence는 block의 최댓값을 사용한다.

```text
기존 공통 front-end: VGGT + camera + point/depth head (448x448 유지)
  -> 2x2 confidence-weighted point pooling
  -> view별 224x224 규칙 point grid
  -> 224x224에서 DPT Gaussian parameter 출력
  -> 250,880 후보 (기존의 25%)
  -> 기존 dense voxel fusion
  -> Gaussian adapter
  -> scale x2, covariance x4 보정
```

Gaussian head 내부에서도 RGB feature와 DPT feature의 최종 출력 크기를 448x448이 아니라 224x224로 맞췄다. 따라서 full-resolution VGGT aggregator와 point/depth 예측은 그대로지만, 최종 Gaussian feature projection과 이후 voxelization 비용은 감소한다.

Stride로 후보 간 간격이 넓어지면 원래 픽셀 사이에 빈 영역이 생길 수 있다. 이를 보완하기 위해 최종 Gaussian scale을 stride만큼 2배, covariance를 stride의 제곱인 4배로 보정했다. Gaussian 중심과 SH color, opacity, rotation은 변경하지 않았다.

### 3.4 Pre-head Top-K 구조 변경

Top-K 방식은 point/depth head에서 나온 full-resolution confidence를 이용해 Gaussian head 직전에 후보를 선택한다.

```text
기존 공통 front-end: VGGT + camera + point/depth head (448x448 유지)
  -> 전체 1,003,520 confidence에서 torch.topk
  -> 선택된 pixel의 3x3 feature neighborhood gather
  -> 선택 위치에만 기존 3x3 + activation + 1x1 Gaussian projection
  -> sparse confidence-weighted voxel fusion
  -> Gaussian adapter
```

기존 Gaussian output convolution의 weight를 그대로 쓰기 위해, 선택 pixel 주변의 3x3 feature를 gather한 뒤 기존 convolution을 동등한 linear projection으로 계산하는 `forward_topk` 경로를 추가했다. 따라서 새로 학습한 sparse layer는 없다.

Top-K 후보는 규칙적인 이미지 격자가 아니므로 기존 dense voxel fusion을 직접 사용할 수 없다. 이에 선택된 point, Gaussian feature, confidence를 index 기반으로 합치는 sparse voxel fusion 경로를 추가했다. Top-K와 output stride는 후보 의미와 tensor 형식이 다르기 때문에 동시에 켤 수 없도록 제한했다.

### 3.5 변경되지 않은 부분

두 변형 모두 다음 부분은 기존과 같다.

- 입력 view 수와 입력 해상도
- VGGT aggregator 전체 계산
- camera pose와 intrinsic 추정
- full-resolution point/depth와 confidence 예측
- Gaussian adapter의 parameter 해석
- pretrained checkpoint와 model weight
- 최종 Gaussian rasterizer

따라서 이번 실험은 AnySplat 전체를 경량화한 것이 아니라 **dense geometry front-end는 유지하고 Gaussian 후보 생성 후단만 축소한 ablation**이다. 이 구조적 범위 때문에 후보를 25%까지 줄여도 전체 시간이 75% 감소하지 않는다.

### 3.6 조건별 실제 변경 및 학습량

이번 AnySplat 실험은 기존 pretrained checkpoint에 runtime 후보 축소 경로만 적용한 **무학습 ablation**이다. 모든 조건의 학습량은 0 step이며, 측정 전에 새 weight를 만들거나 fine-tuning하지 않았다.

| 조건 | 기존 대비 활성화한 변경 | 사용 weight | 추가 학습 | 평가량 |
|---|---|---|---:|---:|
| Baseline | 변경 없음: stride 1, Top-K 비활성 | 공식 AnySplat | 0 step | 3 scenes x 5회 |
| Output stride 2 | 2x2 point pooling, 224x224 Gaussian head 출력, scale/covariance 보정 | 공식 AnySplat | 0 step | 3 scenes x 5회 |
| Top-K 50% | confidence 상위 50% 선택, sparse output projection 및 voxel fusion | 공식 AnySplat | 0 step | 3 scenes x 5회 |
| Top-K 25% | confidence 상위 25% 선택, sparse output projection 및 voxel fusion | 공식 AnySplat | 0 step | 3 scenes x 5회 |

시간은 조건마다 총 15회 측정했다. 품질은 반복 실행 결과가 동일한 deterministic inference이므로 시간 반복과 별도로 조건마다 scene별 held-out GT 4장, 총 12장을 한 번씩 평가했다. 따라서 이 보고서의 결과는 구조 변경 직후의 zero-shot 동작을 나타내며, stride 2 fine-tuning 결과가 아니다.

## 4. 전체 결과

| 조건 | 생성 시간 평균 | Baseline 대비 | 최종 Gaussian 수 | Peak VRAM | held-out GT PSNR | PSNR 변화 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 408.30 ms | 기준 | 708,502 | 4.70 GB | 13.987 dB | 기준 |
| Output stride 2 | **359.15 ms** | **12.04% 단축** | 231,078 | **4.01 GB** | **14.305 dB** | +0.319 dB |
| Pre-head Top-K 50% | 453.49 ms | 11.07% 증가 | 283,905 | 8.65 GB | 10.940 dB | -3.047 dB |
| Pre-head Top-K 25% | 413.79 ms | 1.35% 증가 | **113,141** | 6.28 GB | 8.990 dB | -4.996 dB |

시간 표준편차는 Baseline 2.67 ms, stride 2는 2.45 ms, Top-K 50%는 2.68 ms, Top-K 25%는 2.67 ms였다. 측정 변동이 조건 간 차이보다 충분히 작아, 이번 3-scene pilot에서 시간 차이는 반복 측정 오차만으로 설명되기 어렵다.

## 5. Scene별 held-out GT PSNR

| Scene | Baseline | Stride 2 | Top-K 50% | Top-K 25% |
|---|---:|---:|---:|---:|
| `5aca87f95a9412c6` | 12.505 | **13.233** | 10.752 | 8.141 |
| `67a69088a2695987` | 11.385 | **11.458** | 9.482 | 7.996 |
| `bc95e5c7e357f1b7` | 18.070 | **18.225** | 12.585 | 10.834 |

Stride 2가 세 scene 모두에서 baseline과 동등하거나 소폭 높은 PSNR을 보였다. 다만 scene 수가 3개이고 절대 PSNR이 낮으므로, +0.319 dB를 일반적인 품질 향상으로 단정해서는 안 된다. 현재 결과는 최소한 stride 2가 이 pilot에서 명확한 품질 저하를 만들지 않았다는 근거로 해석하는 것이 안전하다.

## 6. 코드 기반 원인 분석

### 6.1 Stride 2가 빨라진 이유

AnySplat은 먼저 전체 448x448 입력에 대해 aggregator, camera head, depth head와 3D unprojection을 실행한다. 이후 `pool_points_for_gaussian_stride`로 point와 confidence를 2x2 단위로 pooling하고, 축소된 규칙 격자에서 dense Gaussian parameter head를 실행한다.

따라서 stride 2는 Gaussian head, voxelization, Gaussian adapter의 후단 비용을 줄이지만 VGGT aggregator와 depth/camera 추정 비용은 줄이지 못한다. 후보 수가 75% 감소했는데 전체 시간은 12%만 감소한 이유가 여기에 있다. 즉 현재 359 ms 중 상당 부분은 여전히 해상도 448의 dense front-end 고정 비용이다.

Stride 2는 Gaussian scale도 2배 보정해 감소한 격자의 spatial coverage를 보완한다. 규칙적인 2x2 pooling은 장면 전체를 균일하게 남기므로, confidence가 높은 일부 영역만 선택하는 방식보다 coverage 손실이 작다.

### 6.2 Top-K가 느려진 이유

Top-K 경로는 dense aggregator와 depth/camera head를 그대로 실행한 뒤 약 100만 후보를 대상으로 `topk`를 수행한다. 이후 선택된 index로 point, confidence와 Gaussian feature를 gather하고 sparse voxel fusion을 별도로 수행한다.

이 과정에는 다음 추가 비용이 생긴다.

- 전체 confidence tensor에 대한 Top-K 선택
- 비연속 index 기반 feature gather
- Top-K용 Gaussian head 경로의 임시 tensor
- sparse voxel fusion과 padding

그 결과 Top-K 50%의 peak VRAM은 baseline보다 3.94 GB 높았고 시간도 45.19 ms 증가했다. Top-K 25%는 최종 Gaussian 수를 가장 많이 줄였지만, 후보 선택 오버헤드 때문에 baseline보다 빨라지지 않았다.

### 6.3 동일한 25% 후보에서 결과가 다른 이유

Stride 2와 Top-K 25%는 모두 초기 후보를 25%로 줄이지만 처리 구조가 다르다.

- Stride 2: 전체 화면을 규칙적으로 pooling하여 spatial coverage 유지
- Top-K 25%: confidence가 높은 영역에 후보가 몰릴 수 있어 저-confidence 배경과 경계가 사라짐

Stride 2는 voxelization 후 약 23.1만 개가 남았고 Top-K 25%는 약 11.3만 개만 남았다. Top-K 후보가 특정 공간에 집중되면서 voxel collision이 많아지고, 장면 coverage가 추가로 줄어든 것으로 해석할 수 있다. 이 차이가 Top-K 25%의 큰 PSNR 저하와 연결된다.

## 7. 결론 및 다음 단계

현재 ablation에서는 **output stride 2가 유일하게 속도, 메모리, 품질을 동시에 만족한 조건**이다. Pre-head Top-K는 Gaussian 파일 크기나 후속 rasterization 비용을 줄이는 용도로는 검토할 수 있지만, Gaussian 생성 시간을 줄이는 방법으로는 적합하지 않다.

후속 5k distillation 결과까지 고려하면 현재는 학습된 checkpoint보다 zero-shot
stride2 또는 SH2/stride1을 유지하는 편이 낫다. 더 큰 RE10K evaluation set에서
PSNR/SSIM/LPIPS를 재확인할 필요는 있지만, 수십 ms 목표를 달성하려면 후단 후보
축소만으로는 부족하다. 이후에는 dense aggregator와 point/depth head 자체의 token
수, 입력 해상도 또는 backbone 규모를 줄이는 경량화가 필요하다.

### 7.1 MVSplat 결과를 반영한 후속 구조 실험

기존 zero-shot 결과를 출발점으로, MVSplat에서 효과가 컸던 SH coefficient 축소를
AnySplat의 규칙 후보 축소와 결합하는 후속 실험을 구성했다. 기존 표의 결과는
학습하지 않은 runtime ablation이고, 아래 결과는 별도의 Gaussian-head
distillation 실험이므로 두 실험의 학습 조건을 구분해야 한다.

MVSplat의 `D128->D64`는 plane-sweep cost volume의 depth candidate를 줄이는
변경이다. AnySplat은 이와 같은 discrete depth-plane cost volume을 사용하지
않고 VGGT point/depth head에서 dense geometry를 직접 예측하므로, D64 변경을
그대로 옮길 수 없다. 반면 두 모델 모두 SH coefficient를 Gaussian color로
사용하므로 `SH4->SH2`는 직접 대응하는 구조 변경이다.

구조 비교 조건은 다음과 같다.

| 조건 | Stride | SH degree | 목적 | 현재 상태 |
|---|---:|---:|---|---|
| A | 1 | 4 | 공식 baseline | 기존 평가 완료 |
| B | 1 | 2 | SH 축소 효과 분리 | 초기화 일치 검증 완료, 추가 학습 불필요 |
| C | 2 | 4 | 규칙 후보 축소 효과 분리 | zero-shot 및 5k 평가 완료 |
| D | 2 | 2 | SH 축소와 후보 축소 결합 | zero-shot 및 5k 평가 완료 |

SH2를 적용하면 Gaussian adapter의 RGB coefficient가 채널당 25개에서 9개로
줄고 Gaussian parameter head의 최종 출력도 84채널에서 36채널로 감소한다.
기하와 밀도에 해당하는 opacity, scale, rotation 채널 및 각 RGB의 저차 SH
coefficient를 공식 SH4 checkpoint에서 그대로 보존했다. DPT feature 폭은
128채널로 유지해 SH 출력 축소 효과와 hidden-width 변경 효과가 섞이지 않게 했다.

SH2/stride1의 teacher distillation MSE는 `1.65e-10`, raw RMSE는
`1.28e-5`였다. 이는 checkpoint 변환 직후 student가 공식 SH4 출력 중 보존 대상
채널을 수치 오차 범위에서 그대로 재현한다는 뜻이다. 따라서 B 조건에는 별도의
5k 학습을 적용하지 않고 변환된 zero-shot weight를 평가한다.

Stride2는 full-resolution teacher 출력을 2x2 규칙 위치로 downsample한 값을
target으로 사용한다. Student는 동일 aggregator token을 받아 224x224 Gaussian
parameter를 직접 출력하며, `input_merger`와 `scratch.output_conv2`만 학습한다.
VGGT aggregator, camera/point head와 나머지 DPT feature trunk는 고정했다.

학습 loss는 target view를 rasterize하는 RGB reconstruction이 아니라 raw Gaussian
parameter MSE다. 5-view Gaussian 전체를 매 step rasterize하면 학습 비용이 지나치게
커지기 때문에 teacher-student parameter distillation을 사용했다. 다만 최종 품질은
학습 loss로 판단하지 않고, 기존 실험과 동일한 held-out RE10K GT view PSNR로
평가한다.

학습 조건은 C와 D 모두 RE10K train, 5 context views, 448x448, 5,000 step,
AdamW(`lr=1e-5`, `weight_decay=1e-4`)이며 동일 seed와 동일 frame을 사용한다.
RE10K HDD I/O가 step 시간을 왜곡하지 않도록 한 torch chunk를 1,000 step 동안
재사용하고 총 5개 chunk를 순회한다. 모델 로드와 checkpoint 저장 시간은 Gaussian
생성 시간 평가에서 제외한다.

5-view steady-state 학습 step은 C와 D 모두 약 0.33초였고, 모델 준비 시간은 NVMe
checkpoint cache 사용 시 약 12초였다. 5,000 step wall time은 SH4/stride2가
2,240.9초(37분 20.9초), SH2/stride2가 2,237.7초(37분 17.7초)였다. 이 값에는
RE10K chunk I/O와 checkpoint 저장이 포함되며 모델 준비 시간은 제외됐다.

### 7.2 후속 구조 실험 결과

평가는 같은 A6000에서 정방향과 역방향 순서로 실행해 순서 영향을 확인했다.
두 순서에서 반복한 조건은 총 30회 timing, stride2 zero-shot 조건은 역순 실행의
15회 timing을 사용했다. 품질은 앞선 실험과 같은 3 scenes의 held-out GT 12장이다.

| 조건 | 학습 | 생성 시간 | Baseline 대비 | Gaussian 수 | Peak VRAM | GT PSNR | PSNR 변화 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SH4 / stride1 | 0 | 403.00 ms | 기준 | 708,502 | 4.70 GB | 13.987 dB | 기준 |
| SH2 / stride1 | 0 | **393.24 ms** | **2.42% 단축** | 708,502 | 4.49 GB | 13.997 dB | +0.010 dB |
| SH4 / stride2 | 0 | 383.82 ms | 4.76% 단축 | 231,078 | 4.01 GB | **14.305 dB** | +0.319 dB |
| SH2 / stride2 | 0 | 385.67 ms | 4.30% 단축 | 231,078 | 4.01 GB | **14.317 dB** | +0.330 dB |
| SH4 / stride2 | 5k | 379.64 ms | 5.80% 단축 | 231,078 | 4.01 GB | 13.633 dB | -0.353 dB |
| SH2 / stride2 | 5k | 386.58 ms | 4.08% 단축 | 231,078 | 4.01 GB | 13.631 dB | -0.356 dB |

#### SH 축소 효과

Stride1에서 SH4를 SH2로 바꾸면 Gaussian 수는 그대로지만 생성 시간이 9.77 ms,
peak VRAM은 약 0.21 GB 감소했다. PSNR 변화는 +0.010 dB로 사실상 동일하다.
따라서 SH2 checkpoint 변환은 추가 학습 없이 적용 가능한 안전한 소규모
경량화로 볼 수 있다.

다만 stride2에서는 SH2가 SH4보다 일관되게 더 빠르지 않았다. 중간 DPT 폭을
둘 다 128로 유지했기 때문에 SH 축소가 줄이는 부분은 마지막 1x1 projection과
Gaussian harmonics뿐이다. 36채널 출력은 84채널보다 연산량은 적지만 작은 kernel의
고정 launch 비용과 GPU utilization이 지배적이어서 전체 시간 차이가 수 ms 수준에
머문다. 따라서 SH2의 주된 이점은 대폭적인 latency 단축보다 harmonics 저장량과
일부 VRAM 감소다.

#### Stride2 효과

Zero-shot stride2는 후보 수를 708,502개에서 231,078개로 67.4% 줄였지만 전체
생성 시간은 4.3~4.8%만 감소했다. VGGT aggregator, camera/point head와 dense DPT
feature 추출은 여전히 448x448에서 실행되고, stride는 최종 Gaussian projection과
후단 fusion만 줄이기 때문이다. 이는 앞선 zero-shot ablation의 구조 분석과
일치한다.

이번 순차 재평가의 절대 시간은 앞선 단일-process ablation과 다르다. 모델별
재로딩, GPU clock 및 allocator 상태가 달라질 수 있으므로 359.15 ms와 383.82 ms의
절댓값을 직접 섞지 않고, 최종 표에서는 같은 세션에서 순서까지 바꿔 측정한
403.00 ms baseline을 기준으로 비교했다.

#### 5k distillation 평가

학습 MSE는 감소했다. 첫 chunk에서 SH4는 초기 100 step 평균 0.0520에서 마지막
100 step 0.0206으로, SH2는 0.0748에서 0.0293으로 줄었다. 그러나 held-out GT
PSNR은 각 zero-shot stride2보다 SH4에서 0.672 dB, SH2에서 0.686 dB 낮아졌다.

원인은 raw Gaussian parameter MSE와 최종 렌더 품질이 직접 대응하지 않기
때문이다. Density, scale, rotation과 SH는 Gaussian adapter를 거쳐 비선형적으로
해석되며, 모든 raw 채널을 같은 가중치로 맞추면 렌더 결과에 민감한 opacity와
geometry 오차를 충분히 제어하지 못한다. 또한 full-resolution teacher parameter를
격자 downsample한 target은 stride2의 point pooling 및 scale x2 보정과 정확히 같은
분포가 아니다. Context parameter만 모사하고 held-out RGB를 직접 감독하지 않은
점도 novel-view 품질 저하와 연결된다.

같은 구조와 Gaussian 수에서 FT와 zero-shot의 수 ms 시간차는 weight 학습으로
연산량이 바뀐 결과가 아니므로 속도 개선으로 해석하지 않는다. 반면 두 SH 조건
모두에서 약 0.68 dB 저하가 나타난 품질 결과는 일관된다. 따라서 현재 raw-parameter
distillation checkpoint는 채택하지 않고, **SH2/stride1 zero-shot 또는 stride2
zero-shot을 후속 후보로 유지**한다. Fine-tuning을 다시 시도한다면 채널별 loss
정규화와 opacity/geometry 가중치, 저비용 differentiable render loss를 함께 써야 한다.

### 7.3 VGGT aggregator layer 축소 실험

앞선 stride와 SH 실험은 전체 시간의 대부분을 차지하는 VGGT aggregator를 그대로
유지했다. 이 한계를 넘기 위해 frame attention과 global attention의 깊이를 함께
24개에서 18, 12, 8, 6개로 줄였다. 공식 checkpoint의 앞쪽 block을 그대로 보존하는
warm-start 방식이며 SH4, stride1, 5 context views, 448x448 조건은 고정했다.

DPT point/Gaussian head는 네 단계 feature를 필요로 한다. 원래 24-layer 모델의
`[4,11,17,23]`에 대응하도록 상대적 깊이를 유지해 다음 출력을 사용했다.

| Aggregator 깊이 | Frame/Global block | 중간 출력 layer |
|---:|---:|---|
| 24 | 24 / 24 | `[4,11,17,23]` |
| 18 | 18 / 18 | `[3,8,13,17]` |
| 12 | 12 / 12 | `[2,5,8,11]` |
| 8 | 8 / 8 | `[1,3,5,7]` |
| 6 | 6 / 6 | `[1,2,4,5]` |

동일 A6000에서 `24->18->12`와 `12->18->24` 순서로 각각 3 scenes x 5회 측정해
순서 영향을 줄였다. PSNR은 동일 held-out GT 12장으로 평가했다.

| 깊이 | 생성 시간 | 24-layer 대비 | Gaussian 수 | Peak VRAM | GT PSNR | PSNR 변화 |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 399.68 ms | 기준 | 708,502 | 4.70 GB | 13.987 dB | 기준 |
| 18 | 352.78 ms | **11.74% 단축** | 897,374 | 4.42 GB | 11.848 dB | -2.139 dB |
| 12 | 306.46 ms | **23.32% 단축** | 932,678 | 4.14 GB | 10.616 dB | -3.371 dB |
| 8 | 275.72 ms | **31.01% 단축** | 903,070 | 3.95 GB | 9.649 dB | -4.338 dB |
| 6 | **254.43 ms** | **36.34% 단축** | 878,091 | **3.86 GB** | 9.153 dB | -4.834 dB |
| 18 + distill 1k | 356.76 ms | 10.74% 단축 | 894,592 | 4.42 GB | 11.803 dB | -2.183 dB |

Layer를 직접 줄이면 stride2보다 큰 속도 감소가 나타났다. 이는 Gaussian 후단이
아니라 aggregator의 frame/global attention 반복 횟수를 실제로 줄였기 때문이다.
반면 layer가 줄수록 최종 Gaussian 수는 증가했다. 얕은 feature에서 예측한 point와
confidence가 불안정해 가까운 후보의 voxel fusion이 덜 일어나고, 서로 다른 voxel로
분산된 것으로 해석할 수 있다.

Zero-shot 품질 저하는 크다. 18-layer는 약 2.14 dB, 12-layer는 약 3.37 dB,
8-layer는 약 4.34 dB, 6-layer는 약 4.83 dB 낮아졌다. 다만 본 실험의 우선 목표를
품질 보존이 아니라 **Gaussian 생성 추론시간 단축**으로 두면 해석이 달라진다.
이 기준에서는 6-layer가 24-layer보다 36.34% 빠른 현재 최우선 후보이고,
18/12-layer는 품질 저하를 조금 줄인 절충안이다. 초기에는
속도-품질 절충이 상대적으로 나은 18-layer만 distillation 대상으로 선택했다. Student의 경계 block
`[3,8,13,17]`에 해당하는 frame/global attention만 학습하고, 각 출력이 teacher의
`[4,11,17,23]` feature를 MSE로 재현하도록 1,000-step pilot을 실행했다. 나머지
block과 patch embedding은 고정해 학습 비용을 제한했다.

1,000-step 학습은 860.9초(14분 20.9초)가 걸렸다. 24-layer teacher와 18-layer
student를 같은 step에서 실행했으며, steady-state는 약 0.79초/step이었다. 그러나
평균 feature MSE는 scene 차이에 따른 변동이 컸고 초기 100 step 1.504에서 마지막
100 step 1.594로 일관되게 감소하지 않았다. 특히 teacher layer 23과 student layer
17을 맞추는 마지막 stage가 전체 loss 대부분을 차지했다.

최종 GT PSNR도 11.848 dB에서 11.803 dB로 0.045 dB 낮아져 품질 회복이 없었다.
따라서 이 checkpoint를 5k까지 연장하지 않았다. 네 개 경계 block만으로 생략된
6개 frame/global block의 역할을 흡수하기 어렵고, 중간 feature MSE가 camera pose,
point geometry와 novel-view RGB 품질을 직접 보장하지 않는 것이 원인이다.

Layer 축소 자체는 stride/SH보다 큰 속도 이득을 보여 유효한 방향이다. 8/6-layer는
2026-08-20에 같은 A6000에서 `8->6`과 `6->8` 순서로 각각 3 scenes x 5회
측정했다. 두 순서 평균 차이는 8-layer 0.68 ms, 6-layer 2.44 ms였고, 통합 표의
각 조건은 총 30회 timing이다. 따라서 추가 layer 축소에 따른 감소는 실행 순서
잡음보다 충분히 크다. 12->8에서 30.74 ms, 8->6에서 21.29 ms가 추가로
감소했지만, layer가 얕아질수록 줄일 수 있는 절대 시간이 작아지는 경향도 나타났다.

현재 결과 기준 역할은 다음과 같다.

- 24-layer: 품질 및 시간 기준선
- 18-layer: 품질 저하를 일부 제한한 절충 모델
- 12-layer: 속도와 최소한의 품질을 함께 고려한 후보
- 8-layer: 더 큰 품질 손실을 허용하는 중간 후보
- 6-layer: **추론시간 단축을 최우선으로 둔 현재 최속 후보**
- 18-layer 1k distillation: 단순 boundary feature MSE가 속도와 품질 모두 개선하지
  못한다는 음성 결과

다만 6-layer도 254.43 ms로 수십 ms 목표에는 도달하지 못했다. Layer 축소만으로
남은 DPT/Gaussian head와 dense 448x448 token 처리 시간을 없앨 수 없으므로,
더 얕게 만드는 것만으로 수십 ms에 도달하기는 어렵다. Fine-tuning은 속도 자체를
줄이는 수단이 아니라 선택한 얕은 구조의 품질을 회복하는 수단으로 사용해야 한다.

### 7.4 MVSplat 기반과 AnySplat 기반 선택

현재 목표는 품질을 일부 희생하더라도 Gaussian 생성 시간을 수십 ms 수준으로
줄이는 것이다. 이 기준에서 기존 MVSplat 경량화 결과와 이번 AnySplat layer 축소를
함께 정리하면 다음과 같다.

| 기반 | 입력 조건 | 구조 | 생성 시간 | Gaussian 수 | GT PSNR |
|---|---|---|---:|---:|---:|
| MVSplat | 2 views, 256x256, pose 입력 | 공식 D128/SH4 | 55.46 ms | 131,072 | 26.365 dB |
| MVSplat | 2 views, 224x224, pose 입력 | D128/SH4 FT | 50.91 ms | 100,352 | 26.281 dB |
| MVSplat | 2 views, 224x224, pose 입력 | D64/SH2 FT | **43.28 ms** | 100,352 | 25.760 dB |
| MVSplat | 5 views, 224x224, pose 입력 | D128/SH4 FT | 121.47 ms | 250,880 | 23.365 dB |
| AnySplat | 5 views, 448x448, pose-free | 24-layer | 399.68 ms | 708,502 | 13.987 dB |
| AnySplat | 5 views, 448x448, pose-free | 12-layer | 306.46 ms | 932,678 | 10.616 dB |
| AnySplat | 5 views, 448x448, pose-free | 6-layer | **254.43 ms** | 878,091 | 9.153 dB |

이 표의 PSNR 절댓값은 모델 순위로 직접 사용하지 않는다. MVSplat 수치는 알려진
camera pose를 사용한 전체 RE10K evaluation split이고, AnySplat 수치는 pose까지
예측한 뒤 context-only Sim(3) 정렬을 적용한 3-scene held-out GT 12장이다. 입력
해상도도 224/256과 448로 다르다. 따라서 PSNR은 각 모델 내부 baseline 대비
변화만 해석한다.

속도 측면에서는 더 가까운 5-view 비교에서도 MVSplat 224 기준선이 AnySplat
6-layer보다 약 2.09배 빠르다. MVSplat 최종 D64/SH2의 43.28 ms는 수십 ms 목표를
이미 만족하지만 2-view 결과이므로, 5-view AnySplat과 같은 조건의 직접 대조값은
아니다. 반면 AnySplat은 24->6-layer로 36.34% 줄여도 254.43 ms이고 PSNR 손실도
4.83 dB여서, layer 축소만으로 목표를 달성할 가능성이 낮다.

사용 모델은 입력 pose 유무에 따라 결정한다.

- RE10K처럼 camera pose가 제공되는 현재 실험: **MVSplat D64/SH2를 우선 사용**
- pose가 없는 일반 영상에서 단일 모델로 처리: AnySplat이 기능적으로 적합하지만,
  현재 6-layer zero-shot은 속도와 품질 모두 배포 후보로 부족함
- pose-free와 수십 ms를 동시에 목표로 하는 후속 시스템: 첫 frame 또는 scene에서
  pose를 한 번 추정해 캐시하고, Gaussian 생성은 MVSplat으로 수행하는 hybrid가
  가장 현실적임. 이 경우 최종 latency에는 별도 pose 추정 시간을 반드시 포함함

따라서 현 단계의 주 Gaussian 생성기는 MVSplat으로 정하고, AnySplat layer 실험은
pose-free teacher 및 pose 추정 모듈 경량화 연구로 분리하는 것이 적절하다.

## 8. 결과 파일

- 구조 설정: `/home/intern02/AnySplat/config/model/encoder/anysplat.yaml`
- 후보 pooling, Top-K, voxel fusion, scale 보정: `/home/intern02/AnySplat/src/model/encoder/anysplat.py`
- Stride 출력과 sparse Gaussian projection: `/home/intern02/AnySplat/src/model/encoder/heads/vggt_dpt_gs_head.py`
- 평가 코드: `/home/intern02/AnySplat/src/scripts/benchmark_re10k_ablation.py`
- SH checkpoint 변환/모델 로더: `/home/intern02/AnySplat/src/utils/lightweight_anysplat.py`
- RE10K distillation: `/home/intern02/AnySplat/src/scripts/finetune_re10k_lightweight.py`
- 후속 GT 평가: `/home/intern02/AnySplat/src/scripts/evaluate_re10k_lightweight.py`
- 후속 결과 집계: `/home/intern02/AnySplat/src/scripts/summarize_lightweight_anysplat.py`
- SH4/stride2 5k checkpoint: `/home/intern02/anysplat_lightweight_finetuning/sh4_s2/final.pt`
- SH2/stride2 5k checkpoint: `/home/intern02/anysplat_lightweight_finetuning/sh2_s2/final.pt`
- 후속 통합 표: `/home/intern02/anysplat_lightweight_finetuning/combined_summary.csv`
- 순차 평가 원시 결과: `/home/intern02/anysplat_lightweight_finetuning/fair_eval`, `/home/intern02/anysplat_lightweight_finetuning/reverse_eval`
- Aggregator layer 학습: `/home/intern02/AnySplat/src/scripts/finetune_re10k_aggregator_depth.py`
- Layer 실험 집계: `/home/intern02/AnySplat/src/scripts/summarize_anysplat_layer_depth.py`
- 18-layer 1k checkpoint: `/home/intern02/anysplat_layer_depth_experiment/depth18_distill_1k/final.pt`
- Layer 통합 표: `/home/intern02/anysplat_layer_depth_experiment/combined_summary.csv`
- Layer 정·역순 평가: `/home/intern02/anysplat_layer_depth_experiment/forward`, `/home/intern02/anysplat_layer_depth_experiment/reverse`
- 원시 시간: `/data/intern02/anysplat_ablation_20260818/timing_raw.csv`
- 원시 품질: `/data/intern02/anysplat_ablation_20260818/quality_raw.csv`
- 집계표: `/data/intern02/anysplat_ablation_20260818/summary.csv`
- 실험 설정: `/data/intern02/anysplat_ablation_20260818/manifest.json`
- 실행 로그: `/data/intern02/anysplat_ablation_20260818.log`
