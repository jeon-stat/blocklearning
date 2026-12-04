"""과제 고르기: 큰 틀(분류·회귀 …) → 세부 과제(시계열·표 …) → 대표 모델(템플릿).

딥러닝을 모르는 사람이 '무엇을 하고 싶은지'부터 고르고, 그 과제에 맞는 대표 모델을 받아 블록으로 고치게 한다.
템플릿 블록은 ReLU 활성화를 쓴다. 모든 템플릿은 자기 예시 데이터에서 검사·학습된다 (시험으로 확인).
"""


def _conv(ch, k, d=1):
    b = {"type": "conv", "channels": ch, "kernel": k, "stride": 1}
    if d > 1:
        b["dilation"] = d
    return b


P2 = {"type": "act", "kind": "relu"}          # 활성화 (이름은 예전 그대로 P2)
BN = {"type": "bn"}
GAP = {"type": "global_avg"}
OUT = {"type": "output"}


def _res(*body):
    return {"type": "residual", "body": list(body)}


def _dense(n):
    return {"type": "dense", "units": n}


def _drop(r):
    return {"type": "dropout", "rate": r}


T_CNN = {"id": "cnn", "name": "1D CNN",
         "desc": "신호에서 짧은 모양(봉우리·떨림 같은 파형)을 찾는 필터를 몇 겹 쌓은 기본 모델",
         "when": "처음 시작할 때. 대부분의 신호에서 무난하고 빠름",
         "blocks": [_conv(16, 5), P2, {"type": "repeat", "times": 2, "body": [_res(_conv(16, 3), P2)]}, GAP, OUT]}

T_RESNET = {"id": "resnet1d", "name": "ResNet1D",
            "desc": "1D CNN을 더 깊게 쌓고, 입력을 출력에 바로 더해 주는 지름길(Residual)을 둬서 깊어도 잘 배우는 모델",
            "when": "1D CNN으로 부족할 때. 배우는 값이 10배쯤 많아 학습이 더 오래 걸림",
            "blocks": [_conv(32, 7), BN, P2,
                       {"type": "repeat", "times": 3, "body": [_res(_conv(32, 3), BN, P2, _conv(32, 3), BN)]},
                       P2, GAP, OUT]}

T_INCEPTION = {"id": "inception", "name": "InceptionTime",
               "desc": "짧은 필터와 긴 필터를 나란히 써서, 짧은 모양과 긴 모양을 한 번에 찾아 이어 붙이는 모델",
               "when": "짧은 패턴과 긴 패턴이 섞여 있을 때. 크기는 1D CNN과 비슷",
               "blocks": [_conv(16, 1), {"type": "branch", "branches": [[_conv(8, 3)], [_conv(8, 9)], []]},
                          BN, P2, GAP, OUT]}

T_TCN = {"id": "tcn", "name": "TCN",
         "desc": "칸을 띄엄띄엄 건너뛰며 보는 필터(dilation 2·4·8)를 겹쳐 먼 과거까지 보고, 마지막 시점에서 판단하는 모델",
         "when": "긴 신호에서 오래전 값이 중요할 때. 크기는 1D CNN과 비슷",
         "blocks": [_conv(16, 3), P2, _res(_conv(16, 3, 2), P2), _res(_conv(16, 3, 4), P2),
                    _res(_conv(16, 3, 8), P2), {"type": "last_step"}, OUT]}

T_LSTM = {"id": "lstm", "name": "LSTM",
          "desc": "값을 앞에서부터 하나씩 읽으며 기억을 고쳐 나가는 순환 모델 (순서를 그대로 따라감)",
          "when": "순서·흐름 자체가 중요할 때. 하나씩 차례로 계산해 CNN보다 학습이 느림",
          "blocks": [{"type": "lstm", "hidden": 16, "layers": 1}, OUT]}

T_MLP = {"id": "mlp", "name": "MLP",
         "desc": "모든 열의 값을 섞어 판단하는 층(Dense)을 몇 개 쌓은 가장 기본 모델",
         "when": "처음 시작할 때. 열이 수십 개 이하일 때",
         "blocks": [_dense(32), P2, _dense(16), P2, OUT]}

T_DEEP_MLP = {"id": "deep_mlp", "name": "깊은 MLP",
              "desc": "MLP를 더 깊게 쌓고, 값 크기를 고르게 맞추는 BatchNorm과 외우기(과적합)를 막는 Dropout을 더한 모델",
              "when": "데이터가 많고 MLP로 부족할 때. 배우는 값이 4배쯤 많음",
              "blocks": [_dense(64), BN, P2, _drop(0.2), _dense(32), BN, P2, _drop(0.2), _dense(16), P2, OUT]}


def _c2(ch, k=3):
    return {"type": "conv2d", "channels": ch, "kernel": k, "stride": 1}


P2D = {"type": "pool2d", "size": 2}
GAP2 = {"type": "global_avg2d"}

T_CNN2D = {"id": "cnn2d", "name": "작은 CNN",
           "desc": "3×3 필터로 획·모서리를 찾고, 그림을 줄여 가며 모양을 모으는 기본 이미지 모델",
           "when": "처음 시작할 때. 작은 흑백 그림에서 무난하고 빠름",
           "blocks": [_c2(16), P2, P2D, _c2(32), P2, P2D, _c2(64), P2, P2D, GAP2, OUT]}

T_LENET = {"id": "lenet", "name": "LeNet식",
           "desc": "필터로 찾고 그림을 줄이기를 두 번 한 뒤 Dense로 판단하는 고전 손글씨 모델 (LeNet-5를 작게)",
           "when": "어디에 획이 있는지(위치)가 중요한 그림. Dense 때문에 배우는 값이 많음",
           "blocks": [_c2(6), P2, P2D, _c2(16), P2, P2D, {"type": "flatten"}, _dense(32), P2, OUT]}

T_RESNET2D = {"id": "resnet2d", "name": "작은 ResNet",
              "desc": "지름길(Residual)을 둔 깊은 이미지 모델. 깊어도 잘 배움",
              "when": "작은 CNN으로 부족할 때. 학습이 더 오래 걸림",
              "blocks": [_c2(16), BN, P2, P2D, _res(_c2(16), BN, P2), P2D, _res(_c2(16), BN, P2), GAP2, OUT]}

T_TRANSFER = {"id": "mnv3_transfer", "name": "전이 학습 (MobileNetV3)",
              "desc": "Google이 ImageNet 사진으로 미리 학습한 MobileNetV3-Small로 특징 1024개를 뽑고, 끝 층만 학습",
              "when": "그림이 적거나 학습이 오래 걸릴 때. 아주 작은 그림(28×28 등)에서는 효과가 적을 수 있음",
              "blocks": [{"type": "mnv3s", "size": 128}, {"type": "dropout", "rate": 0.2}, OUT]}


T_DET_SMALL = {"id": "det_small", "name": "작은 탐지 모델",
               "desc": "3×3 필터로 모양을 찾으며 그림을 세 번 줄여 8칸 격자로 만든 뒤, 칸마다 '사물이 있나·상자·종류'를 맞히는 "
                       "YOLO 첫 버전식 모델",
               "when": "처음 시작할 때. 배경이 단순한 작은 그림(부품·결함 위치)에서 빠르게 학습",
               "blocks": [_c2(16), P2, P2D, _c2(32), P2, P2D, _c2(32), P2, P2D, _c2(32), P2, OUT]}

T_DET_PRE = {"id": "det_mnv3", "name": "전이 학습 탐지 (MobileNetV3)",
             "desc": "Google이 ImageNet으로 미리 학습한 MobileNetV3-Small의 앞부분으로 그림 8픽셀마다 특징 48개(특징 지도)를 뽑고, "
                     "그 위의 작은 합성곱만 학습해 칸마다 '사물이 있나·상자·종류'를 맞힘",
             "when": "처음부터 학습하는 탐지 모델이 느리거나 부족할 때. 특징을 한 번만 뽑아 빠름",
             "blocks": [{"type": "mnv3s", "out": "map"}, _c2(64), P2, OUT]}

T_DET_RES = {"id": "det_res", "name": "깊은 탐지 모델",
             "desc": "작은 탐지 모델에 BatchNorm과 지름길(Residual)을 더해 더 깊게 쌓아, 더 크고 복잡한 모양도 보는 모델",
             "when": "작은 탐지 모델로 부족할 때. 학습이 2–3배 오래 걸림",
             "blocks": [_c2(16), BN, P2, P2D, _c2(32), BN, P2, P2D, _res(_c2(32), BN, P2), _c2(64), BN, P2, P2D,
                        _res(_c2(64), BN, P2), OUT]}


# Transformer 계열: 위치(토큰)마다 값 c개인 줄 (c, T)에 Encoder 블록을 쌓음.
# Encoder 블록 = LayerNorm → Self-attention + 지름길 → LayerNorm → FFN(4배·GELU, 1×1) + 지름길 (Pre-LN, ViT·GPT식)
LN = {"type": "layernorm"}
GELU = {"type": "act", "kind": "gelu"}


def _encoder(c, heads):
    return [_res(LN, {"type": "mha", "heads": heads}), _res(LN, _conv(c * 2, 1), GELU, _conv(c, 1))]


T_TRANSFORMER = {"id": "transformer", "name": "Transformer",
                 "desc": "필터로 짧은 모양을 찾아 줄인 뒤, 위치마다 '다른 어느 위치를 볼지'를 스스로 정하는 Self-attention을 두 번 "
                         "쌓은 모델. 학습 뒤 샘플 따라가기에서 어디를 봤는지(어텐션 열지도)가 보임",
                 "when": "먼 위치끼리의 관계가 중요할 때. 데이터가 적으면 CNN보다 덜 배울 수 있음",
                 "blocks": [_conv(32, 5), P2, {"type": "max_pool", "size": 2}, {"type": "pos_enc", "mode": "sin"},
                            *_encoder(32, 4), *_encoder(32, 4), LN, GAP, OUT]}

T_FT_TRANSFORMER = {"id": "ft_transformer", "name": "FT-Transformer식",
                    "desc": "열 하나를 토큰 하나로 보고(값 → 16개 값, 열마다 다른 위치 값을 더함), 열끼리 서로 보며 섞는 "
                            "Self-attention을 쌓은 표 데이터 Transformer. 어느 열이 어느 열을 봤는지가 보임",
                    "when": "열끼리 얽힌 관계가 중요할 때. MLP보다 느리고, 행이 적으면 MLP가 나을 수 있음",
                    "blocks": [{"type": "reshape", "channels": 1}, _conv(16, 1), {"type": "pos_enc", "mode": "learned"},
                               *_encoder(16, 2), *_encoder(16, 2), LN, GAP, OUT]}

T_VIT = {"id": "vit", "name": "ViT (Vision Transformer)",
         "desc": "그림을 4×4 조각으로 잘라 조각마다 토큰으로 만들고, 맨 앞 요약 자리(CLS)와 함께 Self-attention을 쌓은 뒤 "
                 "CLS 자리로 판단하는 모델. 요약 자리가 그림의 어느 조각을 봤는지가 보임",
         "when": "Transformer를 그림에 써 보고 싶을 때. 작은 데이터에서는 CNN보다 정확도가 낮고 학습이 느림",
         "blocks": [{"type": "patch_embed", "patch": 4, "dim": 32}, {"type": "cls_token"}, {"type": "pos_enc", "mode": "learned"},
                    *_encoder(32, 4), *_encoder(32, 4), LN, {"type": "first_step"}, OUT]}

T_HYBRID = {"id": "cnn_transformer", "name": "CNN + Transformer",
            "desc": "CNN으로 그림을 줄여 특징 지도를 만든 뒤, 지도의 칸들을 한 줄(토큰)로 펴서 Self-attention으로 칸끼리 "
                    "보게 하는 모델 (DETR·하이브리드 ViT식). 어느 칸을 봤는지가 보임",
            "when": "ViT가 잘 안 배울 때. CNN이 먼저 모양을 찾아 줘서 작은 데이터에서도 무난",
            "blocks": [_c2(16), P2, P2D, _c2(32), P2, P2D, {"type": "to_seq"}, {"type": "pos_enc", "mode": "learned"},
                       *_encoder(32, 4), LN, GAP, OUT]}


# 시계열 예측: 출력은 '다음 H개' (출력층 Dense가 H개를 냄)
T_FC_LINEAR = {"id": "fc_linear", "name": "선형 (DLinear식)",
               "desc": "지난 값들에 가중치를 곱해 더하는 것만으로 다음 값들을 내는 가장 단순한 모델. 단순해도 주기가 뚜렷한 "
                       "신호에서 깊은 모델만큼 잘 맞히는 경우가 많아 기준으로 좋음",
               "when": "처음 시작할 때. 아주 빠름",
               "blocks": [OUT]}
T_FC_CNN = {"id": "fc_cnn", "name": "1D CNN",
            "desc": "필터로 신호의 짧은 모양을 찾은 뒤, 위치마다의 결과를 그대로 펼쳐 다음 값들을 냄 (어느 때의 모양인지가 남음)",
            "when": "모양(패턴)이 반복되는 신호",
            "blocks": [_conv(16, 5), P2, _conv(16, 5), P2, {"type": "max_pool", "size": 2}, {"type": "flatten"}, OUT]}
T_FC_MLP = {"id": "fc_mlp", "name": "MLP",
            "desc": "지난 값들을 Dense 층 몇 개로 섞어 다음 값들을 내는 모델. 선형보다 굽은 관계도 배움",
            "when": "선형으로 부족할 때",
            "blocks": [{"type": "flatten"}, _dense(64), P2, _dense(64), P2, OUT]}

# 이상 탐지 (오토인코더): 좁은 가운데(병목)로 줄였다가 출력층에서 입력 값 전부를 되살림
T_AE_DENSE = {"id": "ae_dense", "name": "Dense 오토인코더",
              "desc": "신호를 Dense 층으로 16개 값까지 줄였다가(요약) 다시 원래 길이로 되살리는 모델. 정상의 모양만 배워서, "
                      "평소와 다른 신호는 잘 못 되살림 → 되살린 오차가 이상 점수",
              "when": "처음 시작할 때. 빠름",
              "blocks": [{"type": "flatten"}, _dense(64), P2, _dense(16), P2, _dense(64), P2, OUT]}
T_AE_CONV = {"id": "ae_conv", "name": "Conv 오토인코더",
             "desc": "필터로 짧은 모양을 찾으며 줄인 뒤 16개 값으로 요약하고, 출력층에서 신호 전체를 되살리는 모델. "
                     "충격·떨림 같은 짧은 모양의 이상에 강함",
             "when": "Dense 오토인코더로 부족할 때",
             "blocks": [_conv(16, 7), P2, {"type": "max_pool", "size": 2}, _conv(8, 5), P2, {"type": "max_pool", "size": 2},
                        {"type": "flatten"}, _dense(16), P2, OUT]}
T_AE_IMG_DIST = {"id": "ae_img_dist", "name": "사전학습 특징 + 정상과의 거리",
                 "desc": "Google이 ImageNet으로 미리 학습한 MobileNetV3-Small로 그림마다 특징 1024개를 뽑고, 정상 그림들의 특징 분포에서 "
                         "얼마나 떨어졌는지를 이상 점수로 씀. 경사 학습 없이 정상 그림의 분포만 한 번 계산함",
                 "when": "그림 이상 탐지를 처음 할 때. 정상 그림이 수십 장 이상이면 됨",
                 "blocks": [{"type": "mnv3s", "size": 128}, {"type": "output", "head": "distance"}]}
T_AE_TAB = {"id": "ae_tab_dense", "name": "오토인코더",
            "desc": "측정 항목들을 4개 값까지 줄였다가 다시 모든 항목을 되살리는 모델. 정상의 항목끼리 관계만 배워서, "
                    "평소와 다른 조합은 잘 못 되살림",
            "when": "열이 수십 개 이하인 표 데이터",
            "blocks": [_dense(16), P2, _dense(4), P2, _dense(16), P2, OUT]}

# 생성 (VAE): 줄였다가 되살리면서 가운데 잠재 공간을 정규분포에 맞춤 → 정규분포에서 뽑아 디코더로 새 샘플
LATENT = {"type": "vae_latent", "dim": 16, "beta": 1.0}
T_VAE_DENSE = {"id": "vae_dense", "name": "VAE (Dense)",
               "desc": "입력을 Dense 층으로 줄여 잠재 값 16개(정규분포 위의 점)로 요약하고, 거기서 다시 입력 전체를 되살리는 모델. "
                       "학습 뒤 정규분포에서 뽑은 점을 뒷부분(디코더)에 넣어 새 샘플을 만듦",
               "when": "처음 시작할 때. 시계열·작은 그림·표 데이터 모두",
               "blocks": [{"type": "flatten"}, _dense(256), P2, _dense(64), P2, LATENT, _dense(64), P2, _dense(256), P2, OUT]}
T_VAE_CONV = {"id": "vae_conv", "name": "VAE (Conv)",
              "desc": "Conv2D로 그림을 4분의 1 크기로 줄여 잠재 값 16개로 요약하고, Reshape로 (16, 8, 8) 그림 모양을 만든 뒤 "
                      "ConvTranspose2D로 32×32까지 키워 되살리는 모델. 그림의 모양을 더 잘 살림",
              "when": "그림 데이터 (32×32 안팎)",
              "blocks": [{"type": "conv2d", "channels": 16, "kernel": 3, "stride": 2}, P2,
                         {"type": "conv2d", "channels": 32, "kernel": 3, "stride": 2}, P2, {"type": "flatten"}, LATENT,
                         _dense(1024), P2, {"type": "reshape", "channels": 16, "height": 8},
                         {"type": "conv_t2d", "channels": 16, "kernel": 2, "stride": 2}, P2,
                         {"type": "conv_t2d", "channels": 1, "kernel": 2, "stride": 2}, OUT]}
COND = {"type": "class_cond", "classes": 10}
CLATENT = dict(LATENT, beta=2.0)                  # 조건부: KL을 조금 무겁게 → 잠재 값이 클래스를 덜 담고 클래스 조건을 씀
TIME = {"type": "time_embed"}
T_CVAE_DENSE = {"id": "cvae_dense", "name": "조건부 VAE (Dense)",
                "desc": "VAE (Dense)의 인코더와 디코더에 '클래스 조건'을 더한 모델. 만들 때 클래스를 고르면 그 클래스를 닮은 샘플을 만듦",
                "when": "클래스(정상·이상 등)가 있는 데이터에서 원하는 클래스만 만들고 싶을 때",
                "blocks": [{"type": "flatten"}, COND, _dense(256), P2, _dense(64), P2, CLATENT, COND, _dense(64), COND, P2, _dense(256), COND, P2, OUT]}
T_CVAE_CONV = {"id": "cvae_conv", "name": "조건부 VAE (Conv)",
               "desc": "VAE (Conv)의 잠재 공간 앞뒤에 '클래스 조건'을 더한 모델. 만들 때 클래스(예: 숫자 7)를 고르면 그 클래스의 그림을 만듦",
               "when": "클래스 폴더로 나뉜 그림 데이터에서 원하는 클래스만 만들고 싶을 때",
               "blocks": [{"type": "conv2d", "channels": 16, "kernel": 3, "stride": 2}, P2,
                          {"type": "conv2d", "channels": 32, "kernel": 3, "stride": 2}, P2, {"type": "flatten"}, COND, CLATENT, COND,
                          _dense(1024), COND, P2, {"type": "reshape", "channels": 16, "height": 8},
                          {"type": "conv_t2d", "channels": 16, "kernel": 2, "stride": 2}, COND, P2,
                          {"type": "conv_t2d", "channels": 1, "kernel": 2, "stride": 2}, OUT]}
# 확산 (DDPM): 잡음을 섞은 입력에서 원래 값을 맞히도록 학습 → 순수한 잡음에서 200번 잡음을 걷어 내 새 샘플
T_DDPM_MLP = {"id": "ddpm_mlp", "name": "확산 모델 (MLP)",
              "desc": "잡음을 섞은 신호와 시점(얼마나 섞었나)을 보고 원래 신호를 맞히는 Dense 모델. 새 샘플은 순수한 잡음에서 시작해 "
                      "200번에 걸쳐 잡음을 걷어 내 만듦. 클래스가 있으면 고른 클래스로 만듦",
              "when": "VAE보다 또렷한 샘플이 필요할 때. 학습은 더 오래(50 epoch 이상) 걸림",
              "blocks": [{"type": "flatten"}, _dense(256), TIME, COND, P2, _dense(256), TIME, P2, _dense(256), P2, OUT]}
T_DDPM_UNET = {"id": "ddpm_unet", "name": "확산 모델 (U-Net)",
               "desc": "잡음을 섞은 그림과 시점을 보고 원래 그림을 맞히는 작은 U-Net (한 번 줄였다 키우고, 줄이기 전 값과 이어 붙임). "
                       "새 샘플은 순수한 잡음에서 시작해 200번에 걸쳐 잡음을 걷어 내 만듦. 클래스가 있으면 고른 클래스로 만듦",
               "when": "그림 데이터에서 VAE보다 또렷한 그림이 필요할 때. 학습은 더 오래(30 epoch 이상) 걸림",
               "blocks": [{"type": "conv2d", "channels": 32, "kernel": 3}, TIME, COND, P2,
                          {"type": "branch", "branches": [[], [
                              {"type": "conv2d", "channels": 64, "kernel": 3, "stride": 2}, TIME, COND, P2,
                              {"type": "conv2d", "channels": 64, "kernel": 3}, P2,
                              {"type": "conv_t2d", "channels": 32, "kernel": 2, "stride": 2}, COND, P2]]},
                          {"type": "conv2d", "channels": 32, "kernel": 3}, TIME, COND, P2, {"type": "conv2d", "channels": 1, "kernel": 3}, OUT]}

# 구간 분할: 길이를 줄이지 않고 시점마다 상태를 맞힘 (출력 블록이 시점마다 1×1 필터)
T_SEG_TCN = {"id": "seg_tcn", "name": "TCN (팽창 합성곱)",
             "desc": "칸을 1·2·4·8·16칸씩 건너뛰며 보는 필터를 겹쳐, 길이를 그대로 둔 채 시점마다 앞뒤 약 2초를 보고 상태를 맞힘",
             "when": "처음 시작할 때. 빠르고 무난함",
             "blocks": [_conv(32, 5), P2, _conv(32, 5, 2), P2, _conv(32, 5, 4), P2, _conv(32, 5, 8), P2, _conv(32, 5, 16), P2, OUT]}
T_SEG_UNET = {"id": "seg_unet", "name": "U-Net식",
              "desc": "신호를 두 번 줄여 넓게 보고 다시 키운 뒤, 줄이기 전의 자세한 값과 이어 붙여 시점마다 상태를 맞힘 (U-Net 한 단계)",
              "when": "구간 경계를 정확히 맞혀야 할 때",
              "blocks": [_conv(16, 5), P2, {"type": "branch", "branches": [[], [
                  {"type": "pool", "size": 2}, _conv(32, 5), P2, {"type": "pool", "size": 2}, _conv(32, 5), P2,
                  {"type": "upsample", "mode": "linear"}, {"type": "upsample", "mode": "linear"}]]},
                  _conv(32, 5), P2, OUT]}
T_SEG_GRU = {"id": "seg_bigru", "name": "양방향 GRU",
             "desc": "신호를 앞에서 뒤로, 뒤에서 앞으로 함께 읽어 시점마다의 기억으로 상태를 맞힘 (return_sequences)",
             "when": "상태의 순서·흐름이 중요할 때. 학습이 더 느림",
             "blocks": [_conv(16, 5), P2, {"type": "gru", "hidden": 32, "layers": 1, "bidirectional": True, "return_sequences": True}, OUT]}


# 정답 여러 개: 모든 정답이 같은 몸통을 함께 쓰고, 출력 블록이 정답마다 머리를 냄
T_MULTI_MLP = {"id": "multi_mlp", "name": "MLP (몸통 함께 쓰기)",
               "desc": "Dense 층 몸통을 모든 정답이 함께 쓰고, 마지막 출력 블록이 정답마다 머리(분류는 클래스 점수, 값은 숫자 하나)를 냄",
               "when": "처음 시작할 때. 정답끼리 관련이 있으면 함께 배워 서로 도움",
               "blocks": [_dense(64), P2, _dense(32), P2, OUT]}
T_MULTI_DEEP = {"id": "multi_deep_mlp", "name": "깊은 MLP (몸통 함께 쓰기)",
                "desc": "몸통을 더 깊게 쌓고 BatchNorm·Dropout을 더한 모델",
                "when": "MLP로 부족할 때",
                "blocks": [_dense(128), BN, P2, _drop(0.1), _dense(64), BN, P2, _dense(32), P2, OUT]}


def _soon(id_, name, input_, examples_text, desc):
    return {"id": id_, "name": name, "input": input_, "available": False, "desc": desc,
            "examples_text": examples_text}


CATALOG = [
    {"id": "classification", "name": "분류", "icon": "🏷️",
     "desc": "데이터가 어느 종류(클래스)에 속하는지 맞힙니다",
     "subtasks": [
         {"id": "cls_ts", "name": "시계열 분류", "input": "timeseries", "available": True, "task": "classification",
          "desc": "시간에 따라 측정한 신호 한 구간을 보고 종류를 맞힘",
          "examples_text": "심전도 정상·부정맥, 설비 진동 정상·결함, 센서 파형으로 공정 상태 판별",
          "example_data": [["bearing", "베어링 진동 — 정상·내륜·외륜·볼·복합 결함 (제조)"], ["ecg", "심전도 박동 정상·이상 (의료)"]],
          "templates": [T_CNN, T_RESNET, T_INCEPTION, T_TCN, T_LSTM, T_TRANSFORMER]},
         {"id": "cls_tab", "name": "표 데이터 분류", "input": "tabular", "available": True, "task": "classification",
          "desc": "한 행(여러 측정값)을 보고 종류를 맞힘",
          "examples_text": "공정 조건으로 불량 판정, 검사 수치로 질환 여부 판별",
          "example_data": [["iris", "붓꽃 3종 — 꽃잎·꽃받침의 길이와 너비 4가지"],
                           ["steel_plates", "강판 결함 7종 — 결함 영역의 모양·밝기 27가지 (제조)"]],
          "templates": [T_MLP, T_DEEP_MLP, T_FT_TRANSFORMER]},
         {"id": "cls_img", "name": "이미지 분류", "input": "image", "available": True, "task": "classification",
          "desc": "흑백 그림 한 장을 보고 종류를 맞힘",
          "examples_text": "손글씨 숫자 읽기, 제품 사진으로 양품·불량 판정, 현미경 사진 분류",
          "example_data": [["steelblast", "강판 표면 양호·불량 (제조, 64×64)"],
                           ["pneumonia", "흉부 X-ray 정상·폐렴 (의료, 28×28)"], ["digits", "손글씨 숫자 0–9 (32×32)"],
                           ["doodles", "낙서 20종 — 사과·집·해 등 (28×28)"]],
          "templates": [T_CNN2D, T_LENET, T_RESNET2D, T_TRANSFER, T_HYBRID, T_VIT]},
         # 소리: 로그 멜 (멜 32칸 × 시간 칸)을 채널 32개의 시계열로 학습 (audio.py). 그림 템플릿보다 시간 순서를 잘 씀
         {"id": "cls_audio", "name": "소리 분류", "input": "audio", "available": True, "task": "classification",
          "desc": "짧은 소리 한 토막을 스펙트로그램(시간 × 높낮이)으로 바꿔 종류를 맞힘",
          "examples_text": "설비 소리로 정상·고장 판별, 말한 단어 알아듣기, 기침·새소리 구분",
          "example_data": [["speech_words", "영어 단어 4개 (yes·no·left·right) (1초)"]],
          "templates": [T_RESNET, T_TRANSFORMER, T_CNN]},
     ]},
    {"id": "regression", "name": "회귀", "icon": "📈",
     "desc": "숫자 값(수율, 수명, 수치)을 예측합니다",
     "subtasks": [
         {"id": "reg_ts", "name": "시계열 회귀", "input": "timeseries", "available": True, "task": "regression",
          "desc": "신호 한 구간을 보고 숫자 하나를 예측",
          "examples_text": "진동 신호로 남은 수명(RUL) 예측, 생체 신호로 수치 추정",
          "example_data": [["hydraulic_valve", "유압 압력 신호 → 밸브 상태 % (제조)"]],
          "templates": [T_RESNET, T_CNN, T_TCN, T_LSTM, T_TRANSFORMER]},
         {"id": "reg_tab", "name": "표 데이터 회귀", "input": "tabular", "available": True, "task": "regression",
          "desc": "한 행(여러 측정값)을 보고 숫자 하나를 예측",
          "examples_text": "공정 조건으로 수율 예측, 검사 수치로 위험 점수 추정",
          "example_data": [["concrete", "콘크리트 배합 → 압축강도 MPa (제조)"]],
          "templates": [T_MLP, T_FT_TRANSFORMER]},
         _soon("reg_multi", "여러 값 동시 예측", "tabular", "공정 조건으로 두께·강도·수율을 한 번에 예측",
               "숫자 여러 개를 한 모델로 예측"),
     ]},
    {"id": "detection", "name": "객체 탐지", "icon": "🎯",
     "desc": "그림 속 사물이 어디에 있는지 상자로 찾고 종류를 맞힙니다",
     "subtasks": [
         {"id": "det_img", "name": "이미지 객체 탐지", "input": "image", "available": True, "task": "detection",
          "desc": "그림 한 장에서 사물마다 위치(상자)와 종류를 찾음. 정답은 라벨링에서 상자·다각형·원으로 그림",
          "examples_text": "부품 위치 찾기·개수 세기, 표면 결함 위치 표시, 현미경 사진에서 세포 찾기",
          "example_data": [["pcb_det", "PCB 결함 위치 찾기 — 6종 (제조, 64×64)"]],
          "templates": [T_DET_SMALL, T_DET_RES, T_DET_PRE]},
     ]},
    {"id": "anomaly", "name": "이상 탐지", "icon": "🚨",
     "desc": "정상 데이터만으로 학습해, 평소와 다른 데이터를 찾아냅니다",
     "subtasks": [
         {"id": "ae_ts", "name": "시계열 이상 탐지 (오토인코더)", "input": "timeseries", "available": True, "task": "anomaly",
          "desc": "정상 신호만 되살리도록 학습하고, 잘 못 되살리는 신호를 이상으로 봄. 이상 샘플이 적거나 없어도 됨",
          "examples_text": "정상 진동만 학습해 고장 전조 찾기, 정상 심전도와 다른 박동 찾기",
          "example_data": [["bearing_ae", "베어링 진동 — 정상만 학습해 결함 찾기 (제조)"]],
          "templates": [T_AE_DENSE, T_AE_CONV]},
         {"id": "ae_tab", "name": "표 데이터 이상 탐지", "input": "tabular", "available": True, "task": "anomaly",
          "desc": "정상 행만 되살리도록 학습하고, 되살린 오차가 큰 행(평소와 다른 측정값 조합)을 이상으로 봄",
          "examples_text": "평소와 다른 공정 조건 조합 찾기, 센서 값 이상 조합 찾기",
          "example_data": [["hydraulic_ae", "유압 시스템 — 정상만 학습해 냉각기·밸브·펌프 고장 찾기 (제조)"]],
          "templates": [T_AE_TAB]},
         {"id": "ae_img", "name": "이미지 이상 탐지", "input": "image", "available": True, "task": "anomaly",
          "desc": "정상 그림만으로 정상의 모습을 익히고, 평소와 다른 그림(결함·불량)을 이상으로 봄. 불량 그림이 적거나 없어도 됨",
          "examples_text": "양품 사진만으로 표면 결함 찾기, 정상 부품 사진과 다른 부품 찾기",
          "example_data": [["steelblast_ae", "강판 표면 — 양호만 학습해 불량 찾기 (제조, 64×64)"],
                           ["pneumonia_ae", "흉부 X-ray — 정상만 학습해 폐렴 찾기 (의료, 28×28)"]],
          "templates": [T_AE_IMG_DIST]},
     ]},
    {"id": "forecast", "name": "예측 (미래 값)", "icon": "🔮",
     "desc": "지금까지의 흐름으로 앞으로의 값을 예측합니다",
     "subtasks": [
         {"id": "fc_ts", "name": "시계열 예측", "input": "timeseries", "available": True, "task": "forecast",
          "desc": "긴 신호 하나의 지난 구간을 보고 다음 몇 시점의 값을 예측. test는 신호의 뒤쪽 구간 (미래를 미리 보지 않게)",
          "examples_text": "다음 날 공장 전력 사용량, 다음 1시간 설비 온도, 다음 주 생산량",
          "example_data": [["steel_power", "철강 공장 전력 사용량 — 지난 일주일로 다음 하루 (제조, 1시간마다)"]],
          "templates": [T_FC_LINEAR, T_FC_MLP, T_FC_CNN, T_LSTM, T_TRANSFORMER]},
     ]},
    {"id": "segmentation", "name": "구간 분할", "icon": "✂️",
     "desc": "긴 신호의 시점마다 어떤 상태인지 표시합니다",
     "subtasks": [
         {"id": "seg_ts", "name": "시계열 구간 분할", "input": "timeseries", "available": True, "task": "segmentation",
          "desc": "신호의 시점 하나하나에 상태(공정 단계 등)를 붙임. 길이를 줄이지 않는 모델로 시점마다 맞힘",
          "examples_text": "설비 전류로 지금 어떤 공정 단계인지 나누기, 심전도에서 박동 구간 표시",
          "example_data": [["pneumatic_seg", "출하 검사 기계 전류 — 시점마다 공정 단계 5묶음 (제조, 100Hz)"],
                           ["pneumatic_seg2", "같은 기계 전류 + 공압 압력 (두 채널) — 시점마다 공정 단계 (제조, 100Hz)"]],
          "templates": [T_SEG_TCN, T_SEG_UNET, T_SEG_GRU]},
     ]},
    {"id": "generation", "name": "생성 (새 샘플 만들기)", "icon": "✨",
     "desc": "데이터를 닮은 새 샘플을 만들어 냅니다 (VAE)",
     "subtasks": [
         {"id": "gen_img", "name": "이미지 생성", "input": "image", "available": True, "task": "generation",
          "desc": "그림들을 닮은 새 그림을 만듦 (VAE·확산 모델). 정답은 필요 없음 (그림만 든 폴더도 됨). 클래스 폴더로 나뉘어 있으면 클래스를 골라 만들 수도 있음",
          "examples_text": "부족한 불량 사진 늘려 보기, 손글씨·부품 그림의 변형 만들기, 데이터가 어떤 모양들로 이뤄졌는지 보기",
          "example_data": [["digits_gen", "손글씨 숫자 — 새 숫자 그림 만들기 (32×32)"]],
          "templates": [T_VAE_CONV, T_CVAE_CONV, T_DDPM_UNET, T_VAE_DENSE]},
         {"id": "gen_ts", "name": "시계열 생성", "input": "timeseries", "available": True, "task": "generation",
          "desc": "신호들을 닮은 새 신호를 만듦 (VAE·확산 모델). 정답 열이 클래스면 클래스를 골라 만들 수도 있음",
          "examples_text": "모의 센서 신호 만들기, 정상 신호의 변형 만들기",
          "example_data": [["ecg_gen", "심전도 박동 — 새 박동 모양 만들기 (의료, 진단용 아님)"]],
          "templates": [T_VAE_DENSE, T_CVAE_DENSE, T_DDPM_MLP]},
     ]},
    {"id": "multi", "name": "여러 정답 동시에", "icon": "🧩",
     "desc": "한 입력으로 여러 정답(분류·숫자 섞어서)을 함께 맞힙니다",
     "subtasks": [
         {"id": "multi_tab", "name": "표 데이터 여러 정답", "input": "tabular", "available": True, "task": "multi",
          "desc": "한 행(여러 측정값)을 보고 정답 여러 개를 한 모델로 함께 예측. 정답마다 손실을 따로 조립할 수 있음",
          "examples_text": "설비 부품마다의 상태를 한 번에 진단, 공정 조건으로 품질 지표 여러 개 예측",
          "example_data": [["hydraulic_multi", "유압 시스템 — 냉각기·펌프 상태(분류)와 밸브 %·축압기 압력(숫자)을 한 번에 (제조)"]],
          "templates": [T_MULTI_MLP, T_MULTI_DEEP]},
     ]},
]


DEFAULT_TEMPLATES = [T_CNN, T_LSTM, T_INCEPTION, T_MLP]      # 과제를 고르지 않았을 때 ③ 모델의 예시 버튼


def _view(t: dict) -> dict:
    """화면에 보내는 템플릿: 블록 목록 대신 그래프."""
    from blocklearning.graph import from_blocks
    return dict({k: v for k, v in t.items() if k != "blocks"}, graph=from_blocks(t["blocks"]))


def catalog_view() -> dict:
    """/api/tasks 응답: 과제 목록(템플릿은 그래프로)과 기본 예시."""
    fams = [dict(f, subtasks=[dict(s, templates=[_view(t) for t in s["templates"]]) if "templates" in s else dict(s)
                              for s in f["subtasks"]]) for f in CATALOG]
    return {"families": fams, "defaults": [_view(t) for t in DEFAULT_TEMPLATES]}


def find(family, subtask, template):
    """(큰 틀, 세부 과제, 템플릿)을 돌려준다. 없거나 준비 중이면 KeyError."""
    fam = next((f for f in CATALOG if f["id"] == family), None)
    sub = fam and next((s for s in fam["subtasks"] if s["id"] == subtask and s["available"]), None)
    t = sub and next((t for t in sub["templates"] if t["id"] == template), None)
    if t is None:
        raise KeyError(f"{family}/{subtask}/{template}")
    return fam, sub, t
