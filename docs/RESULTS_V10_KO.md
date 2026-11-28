# v10 결과 요약

## 종합 결론

v10은 모델 점수와 최종 인증·배포 성능을 분리해 평가한 연구 동결본이다. 네 방향 모두 사전에 정한 전체 승급 기준을 완전히 통과하지는 못했지만, PHT·ABC·C에서 제한적으로 지지되는 결과를 확보했다.

## 방향별 결과

### A. 에이전트 검증

상태: `UNCERTIFIED`

조건부 partial-feedback 정책은 baseline 대비 안전 완료율을 29.145%p 높이고 stop을 크게 줄였지만, harm은 0.310%p 증가하고 비용은 0.6879 증가했다. 특히 content fault에서 위해가 악화됐고 직접 인증은 5개 seed 모두 실패했다. 따라서 배포 가능한 성능 개선으로 승급하지 않았다.

### PHT. 단절 강건 정비 경보

상태: `CERTIFIED_NO_GAIN`

약한 amplitude 정책은 synthetic 조기 정비 waste를 0.082216에서 0.078785로 낮춰 4.17% 상대 감소를 기록했다. 상대 위험 guardrail은 유지했으나, 사전에 정한 7% 실용 개선 기준에 미달해 최종 정책은 constant로 유지됐다. 공개 C-MAPSS subset에서는 일반화가 입증되지 않았다.

### ABC. 박스 보정

상태: `CERTIFIED_NO_GAIN`

Object-structured incremental-risk router는 가장 깨끗한 결과를 보였다. Scalar 보정 대비 image risk를 5.502%에서 4.555%로 낮추고, excess area를 5.76% 줄였으며, F1을 1.496% 상대 개선했다. Per-edge 보정은 이미지의 69.25%에 적용됐다. 다만 사전 기준인 excess 7% 감소와 F1 1.5% 상대 개선에는 미세하게 미달했다.

### C. 복구 적응

상태: `CERTIFIED_NO_GAIN`

Cross-fitted feature-family selection은 mixture shift에서 utility를 약 0.019~0.023, 안전 완료율을 약 2.4~2.6%p 개선했다. Response shift에서는 추가 이득이 없었고, reversible execution은 비용 증가를 상쇄할 만큼 일관된 이득을 만들지 못했다. Low-recoverability에서는 현재 행동집합으로 인증 기준을 충족하지 못했다.

### A-C 통합

상태: `SKIPPED_PREREQUISITE`

두 standalone 방향이 승급 조건을 통과하지 못했기 때문에 통합 실험은 사전 규칙에 따라 실행하지 않았다.

## 검증 기록

- 회귀·계약 테스트 248개 통과
- 집계값 검증 2,567개 통과
- 원시 결과 4,161,200행 재집계
- 최대 절대 집계 오차 8.88e-16
- Clean-directory quick reproduction 통과
- Release ZIP CRC 검사 통과

Quick reproduction은 전체 수치의 독립 재실행이 아니라 축소된 smoke-level 계약 검사다.