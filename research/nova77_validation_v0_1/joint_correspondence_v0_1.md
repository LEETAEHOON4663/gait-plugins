# GPJATK 및 Dual-System MoCap 관절 대응 v0.1

Nova-77 인덱스는 0부터 시작한다. GPJATK 주 평가에서는 Vicon 모델의 세그먼트 원점 8점을 사용한다. C3D 좌표와 인접 해부 마커를 대조해 원점을 해석했다. 두 모델의 관절 중심 정의 차이도 측정 오차에 반영된다.

| 부위 | Nova-77 좌 / 우 | GPJATK C3D 좌 / 우 | Dual-System TRC 좌 / 우 | 평가 용도 |
| --- | --- | --- | --- | --- |
| 골반 | 0 Hips | PELO | LASI·RASI·LPSI·RPSI 평균 | 골반 정렬 기준. TRC 평균은 표면 마커 대리점 |
| 어깨 | 12 LeftArm / 40 RightArm | LSHO / RSHO | LSHO / RSHO | 표면 마커 대리점 |
| 팔꿈치 | 13 LeftForeArm / 41 RightForeArm | LHUO / RHUO | LELB / RELB | GPJATK 주 평가. Dual-System은 표면 마커 |
| 손목 | 14 LeftHand / 42 RightHand | LRAO / RRAO | (LWRA+LWRB)/2 / (RWRA+RWRB)/2 | GPJATK 주 평가. Dual-System은 손목 두 마커 중점 |
| 무릎 | 68 LeftShin / 73 RightShin | LFEO / RFEO | LKNE / RKNE | GPJATK 주 평가. Dual-System은 표면 마커 |
| 발목 | 69 LeftFoot / 74 RightFoot | LTIO / RTIO | LANK / RANK | GPJATK 주 평가. Dual-System은 표면 마커 |
| 발끝 | 71 LeftToeEnd / 76 RightToeEnd | LTOE / RTOE | LTOE / RTOE | 표면 마커 대리점 |
| 고관절·뒤꿈치 | 67 LeftLeg / 72 RightLeg, 뒤꿈치 전용 점 없음 | 고관절 중심은 별도 계산, 뒤꿈치 LHEE / RHEE | 고관절 중심은 별도 계산, 뒤꿈치 LHEE / RHEE | 직접 대응 점수에서 제외 |

GPJATK의 LFEO/RFEO는 대퇴 세그먼트의 원위 원점으로 무릎, LTIO/RTIO는 하퇴 세그먼트의 원위 원점으로 발목에 대응한다. 어깨와 발끝은 표면 마커 오차로 분리한다. Dual-System의 TRC는 미터 단위 광학 마커다. 해당 열은 후보 대응이며, 모델 기반 관절 중심을 평가할 경우 OpenSim 기준점 계산이 필요하다.

[GPJATK 원 논문](https://doi.org/10.1007/s11042-019-07945-y) · [Dual-System 논문](https://www.nature.com/articles/s41597-026-07862-4) · [Nova-77 출력 형식](https://docs.nvidia.com/nim/maxine/body-pose/basic-inference#output-format)
