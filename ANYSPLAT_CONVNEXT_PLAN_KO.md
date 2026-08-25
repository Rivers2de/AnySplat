# AnySplat ConvNeXt Student 계획

## 목표

AnySplat의 pose-free 기능과 camera/point/depth/Gaussian head는 유지하면서, 무거운 VGGT image backbone과 24-layer Aggregator를 더 작은 ConvNeXt student로 교체한다.

## 구조

| 구성 | 기존 AnySplat | ConvNeXt student |
|---|---:|---:|
| image backbone | DINOv2 ViT-L/14 | ConvNeXt-Tiny |
| Aggregator depth | 24 | 6 |
| 내부 token dimension | 1024 | 384 |
| head 입력 dimension | 2048 | 2048 유지 |
| pose 추정 | 사용 | 사용 유지 |

`ConvNeXtPatchEmbed`는 Tiny의 4개 stage feature를 14-pixel patch grid로 정렬하고 융합한다. 축소된 frame/global Aggregator의 출력은 projection layer를 통해 기존 head가 요구하는 2048차원으로 변환한다.

중간 feature layer는 기존 `[4, 11, 17, 23]`에 대응하도록 6-layer student에서 `[1, 2, 4, 5]`를 사용한다.

## 초기화

`pretrained_weights`에 공식 AnySplat 디렉터리를 지정하면 shape가 일치하는 camera, point/depth, Gaussian head 가중치를 재사용한다. ConvNeXt와 축소 Aggregator는 구조가 다르므로 새로 초기화된다.

현재 검증에서는 공식 checkpoint의 비-Aggregator tensor 243개를 재사용했고, architecture-specific tensor 1,162개를 제외했다.

## 활성화

```bash
python src/main.py \
  +experiment=<dataset_experiment> \
  model/encoder=anysplat_convnext \
  wandb.name=anysplat_convnext_tiny_d6
```

## 평가 항목

- 모델 로드·전처리·파일 저장을 제외한 Gaussian 생성 시간
- 최종 Gaussian 수와 GPU peak memory
- 실제 GT target view 기준 PSNR, SSIM, LPIPS
- predicted pose를 사용한 pose-free 성능
- GT pose를 사용한 고정 카메라 성능

## 검증 상태

- ConvNeXt tokenizer shape test 통과
- frame/global Aggregator 출력 2048차원 호환 확인
- 전체 student 모델 생성 통과
- ConvNeXt Aggregator parameter: 약 52.3M
- 공식 head 가중치 호환 로드 통과

현재 결과는 학습 전 구조 검증이다. 정확도 비교를 위해서는 pose, geometry, rendering loss를 사용한 student 파인튜닝이 필요하다.
