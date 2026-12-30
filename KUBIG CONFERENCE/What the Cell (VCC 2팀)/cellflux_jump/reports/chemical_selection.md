# Chemical 기술 파일럿 선정

사용자 승인 후 5개 조건의 입력 검증을 완료했다. 최종 생물학적 평가 subset은 아직 정하지 않았다.

Compound 40개를 같은 split·plate의 DMSO 존재 여부, plate당 최소 test 이미지 수 내림차순, 전체 test 이미지 수 내림차순, BROAD_SAMPLE 오름차순으로 정렬했다.

|조건|train|test|plate당 최소 test|
|---|---:|---:|---:|
|pentostatin|490|130|31|
|efaproxiral|414|128|26|
|dalbavancin|381|129|25|
|nilvadipine|426|115|25|
|orantinib|428|112|25|

선정 조건의 test treated는 614개, 같은 4개 plate의 test DMSO는 6,486개다. plate마다 DMSO well 64개가 있다. 모든 후보가 train/test에서 같은 4개 plate/well을 공유하므로 held-out well 또는 unseen perturbation 평가가 아니다. 이미지 수를 독립 생물학적 반복 수나 phenotype 강도로 해석하지 않는다.

dose/timepoint/cell_line 열이 없다. U2OS는 공식 설정과 배포 설명 근거다. 생물학적 반복 여부와 최종 subset은 추가 조사 후 결정한다.

20 treated + 4 DMSO의 [입력 검증](../input_validation/README.md)을 완료했다. 모델 생성은 아직 실행하지 않았다.

재현: cellflux_jump 폴더에서 python scripts/fetch_metadata.py 실행 후 python scripts/select_chemical_candidates.py 실행. 전체 순위, plate별 집계, 원본 해시는 chemical_candidates.csv, chemical_plate_counts.csv, chemical_selection.json에 기록된다.
