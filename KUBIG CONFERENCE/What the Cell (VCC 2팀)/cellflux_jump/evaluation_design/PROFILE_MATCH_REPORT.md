# 공개 실제 profile 확보 및 연결 결과 (2026-12-02)

두 plate의 normalized_negcon profile를 Lightning에 확보했다. 압축 파일 합계 14,037,819 bytes. 각 384well, 5,803열이며 Cells/Cytoplasm/Nuclei feature는 5,792개다. Metadata_control_type=negcon은 각 64well이다. solvent=DMSO만으로 음성 대조군을 식별하면 약물 처리군까지 섞일 수 있으므로 control_type과 compound metadata를 사용해야 한다.

후보 9종 x 2plate = 18well 모두 Metadata_Plate + Metadata_Well로 유일하게 연결되며 Broad sample ID가 정확히 일치한다. profile_candidate_matches.csv와 profile_join_validation.json에 기록했다. 확인한 profile는 원본 full-field 기반 공개 실험 결과이며 축소된 NPY와 동일한 세포 집합이라는 뜻은 아니다.

source_manifest.json에는 고정된 원본 Git commit, 다운로드 URL, LFS SHA256 및 크기를 기록했다. 두 파일 모두 다운로드 바이트 수와 SHA256이 LFS 포인터와 일치한다. 원본 압축 표는 public_profiles/.gitignore로 Git 추적에서 제외했다. 데이터는 로컬 컴퓨터로 받지 않았다.

재현: python cellflux_jump/scripts/fetch_evaluation_profiles.py 이후 python cellflux_jump/scripts/match_evaluation_profiles.py. 기존 source_manifest가 있으면 같은 commit을 사용한다.

현재 범위는 실제 profile 확보 및 ID 검증이다. 강약 기준, feature 선택/결측치 처리, plate 일관성 검사는 다음 단계다. 강약 결과를 아직 부여하지 않았다. 5,792개 전체 feature를 독립 특성으로 가정하지 않으며 feature 상관/유효성 검토가 필요하다. B의 최종 fidelity는 동일한 real/control/generated 이미지 처리와 feature 추출 기준으로 별도 수행한다. 공개 profile를 generated crop feature와 바로 비교하지 않는다.

다음 제안: 생성 결과를 사용하지 않고 실제 profile에서 공통 유효 feature와 대조군 변동을 점검한 뒤, 9종의 반응 크기 및 plate 간 일관성을 요약한다. 이를 강약 후보 선정 참고표로 제시하고 최종 기준은 팀이 승인한다. GPU 사용 없음.
