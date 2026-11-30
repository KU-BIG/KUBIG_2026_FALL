"""One-off audit of the saved 1B artifacts; run after both prescribed grids finish."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = '11291c484fe9137de76179f10101f51b096fa841'
DEST = ROOT / 'docs/one_b_results'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(kind):
    folder = ROOT / 'results' / f'{kind}_verified_11291c4'
    cases = read_json(folder / 'cases.json')
    metadata = read_json(folder / 'metadata.json')
    assert read_json(folder / 'completion.json') == {'completed': True, 'cases': 12}
    assert metadata['git_revision'] == REVISION and metadata['git_dirty'] is False
    assert len(cases) == len({c['case_id'] for c in cases}) == 12
    assert {(c['seed'], c['actual_strength']) for c in cases} == {
        (s, a) for s in (42, 43, 44) for a in (.2, .5, .8, 1.)}
    for name, digest in metadata['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    fingerprints = {}
    rank_changes = 0
    for c in cases:
        assert fingerprints.setdefault(c['seed'], c['initial_fingerprint']) == c['initial_fingerprint']
        a, b = c['branches']['assumed_full'], c['branches']['known_actual']
        assert a['actual_strength'] == b['actual_strength'] == c['actual_strength']
        assert a['assumed_strength'] == 1 and b['assumed_strength'] == c['actual_strength']
        assert a['error_before'] == b['error_before']
        assert c['error_full_minus_known'] == a['error_after'] - b['error_after']
        for branch in (a, b):
            assert branch['improvement'] == branch['error_before'] - branch['error_after']
        ranks = {arm: [{k: v for k, v in r.items() if k != 'arm'}
                       for r in c['ranks'] if r['arm'] == arm]
                 for arm in ('assumed_full', 'known_actual')}
        n_candidates = 8 if kind == 'development' else 3
        for arm, rows in ranks.items():
            assert len(rows) == len({r['target'] for r in rows}) == n_candidates
            assert [r['rank'] for r in rows] == list(range(1, n_candidates + 1))
            assert [r['target'] for r in rows] == [r['target'] for r in sorted(rows, key=lambda r: (-r['score'], r['target']))]
            assert rows[0]['target'] == c['branches'][arm]['target']
        rank_changes += [r['target'] for r in ranks['assumed_full']] != [r['target'] for r in ranks['known_actual']]
        if c['same_choice']:
            assert a['target'] == b['target'] and a['observed_delta'] == b['observed_delta']
            assert c['error_full_minus_known'] == 0
        if c['actual_strength'] == 1:
            assert ranks['assumed_full'] == ranks['known_actual'] and c['same_choice']
    if kind == 'team':
        import torch  # before setuptools in the original module
        sys.path.insert(0, str(ROOT / '1A_bayesdag_extension/scripts'))
        from bayesdag_extension import load_scm
        laboratory = load_scm()
        for c in cases:
            parent = folder / f"backend_seed{c['seed']}"
            initial = np.loadtxt(parent / 'initial/training.csv', delimiter=',', skiprows=1)
            i = (.2, .5, .8, 1.).index(c['actual_strength'])
            records = []
            for arm_index, arm in enumerate(('assumed_full', 'known_actual')):
                branch = c['branches'][arm]
                out = parent / f'update_{2*i+arm_index:03d}'
                record = read_json(out / 'one_b_update.json')
                info = read_json(out / 'fit.json')
                assert record['n_rows'] == 160 and record['n_new'] == 32
                assert record['seed'] == c['seed'] and record['actual_strength'] == c['actual_strength']
                assert record['target'] == branch['target']
                assert info['likelihood_mode'] == 'masked' and info['alpha_in_likelihood'] is False
                x = np.loadtxt(out / 'training.csv', delimiter=',', skiprows=1)
                m = np.loadtxt(out / 'intervention_mask.csv', delimiter=',', skiprows=1)
                expected = laboratory(n_cells=32, seed=c['seed'] + 3000,
                                     target=branch['target'], alpha=c['actual_strength']).values
                np.testing.assert_allclose(x[:128], initial, atol=1e-12, rtol=0)
                np.testing.assert_allclose(x[128:], expected, atol=1e-12, rtol=0)
                assert m.shape == (160, 4) and np.sum(m) == 32 and not m[:128].any()
                assert m[128:, 'ABCD'.index(branch['target'])].sum() == 32 and not m[:, 1].any()
                records.append(record)
            if c['same_choice']:
                assert records[0]['state_fingerprint'] == records[1]['state_fingerprint']
            for offset, expected_error in enumerate((c['branches']['assumed_full']['error_before'],
                                                       c['branches']['assumed_full']['error_after'],
                                                       c['branches']['known_actual']['error_after'])):
                with (parent / f'evaluation_{3*i+offset:03d}.csv').open(encoding='utf-8') as f:
                    rows = list(csv.DictReader(f))
                assert len(rows) == 8
                assert all((r['included_in_rmse'] == 'True') == (r['gene'] != 'B') for r in rows)
                rmse = np.sqrt(np.mean([(float(r['predicted_change']) - float(r['true_change']))**2
                                       for r in rows if r['gene'] != 'B']))
                assert abs(rmse - expected_error) < 1e-12
    stats = {'cases': len(cases), 'rank_order_changes': int(rank_changes),
             'selection_changes': sum(not c['same_choice'] for c in cases),
             'known_lower_error': sum(c['error_full_minus_known'] > 0 for c in cases),
             'known_higher_error': sum(c['error_full_minus_known'] < 0 for c in cases),
             'equal_error': sum(c['error_full_minus_known'] == 0 for c in cases),
             'candidate_rows': sum(len(c['ranks']) for c in cases),
             'full_controls_equal': True, 'same_choice_controls_equal': True,
             'source_sha256_verified': True, 'saved_data_and_evaluation_audited': kind == 'team'}
    (folder / 'audit.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    return folder, cases, metadata, stats


def document(kind, folder, cases, metadata, stats):
    DEST.mkdir(parents=True, exist_ok=True)
    for filename in ('summary.csv', 'candidate_ranks.csv', 'responses.csv', 'metadata.json', 'audit.json'):
        shutil.copyfile(folder / filename, DEST / f'{kind}_{filename}')
    title = '개발용 1B 실행 검증' if kind == 'development' else '팀 BayesDAG 연결 1B 진단'
    lines = [f'# {title} — 2026-11-22', '',
             f'- 코드: `{REVISION}`, 실행 당시 dirty=False.',
             f'- Python {metadata["python"]}, NumPy {metadata["numpy"]}, Windows, seeds 42/43/44, 실제 억제율 .2/.5/.8/1, 각 분기 32표본.',
             '- 기존 ZIP의 실행 기록을 검증된 것으로 가정하지 않고 현재 환경에서 새로 실행했다.',
             '- 개발용 비선형 모의 DAG·bootstrap 회귀 앙상블이며 팀 모델·BayesDAG/GNW 결과가 아니다.' if kind == 'development' else
             '- 실제 팀 1A BayesDAG 확장 함수를 호출한 작은 모의 진단이다. GNW 본실험·논문 acquisition 재현 결과가 아니다.',
             f'- 전체 12개 중 후보 순서가 바뀐 비교 {stats["rank_order_changes"]}개, 선택이 달라진 비교 {stats["selection_changes"]}개.',
             f'- 실제 값 제공 분기의 오차가 낮은 비교 {stats["known_lower_error"]}개, 높은 비교 {stats["known_higher_error"]}개, 같은 비교 {stats["equal_error"]}개.',
             f'- 두 가정의 모든 후보 {stats["candidate_rows"]}행과 24개 분기 요약·반응을 [one_b_results/](one_b_results/)에 보존한다.',
             '- 100% 조건 3개와 동일 선택 조건은 순위 대조/데이터 재사용/오차 일치 검증을 통과했다. 동일 선택의 순위 전체가 같다는 뜻은 아니다.', '',
             '| seed | 실제 억제율 | full 선택 | known 선택 | E_before | E_after full | E_after known | 개선 full | 개선 known | full−known |',
             '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for c in cases:
        a, b = c['branches']['assumed_full'], c['branches']['known_actual']
        values = [a['error_before'], a['error_after'], b['error_after'], a['improvement'], b['improvement'], c['error_full_minus_known']]
        lines.append(f"| {c['seed']} | {c['actual_strength']:.0%} | {a['target']} | {b['target']} | " + ' | '.join(f'{v:.9f}' for v in values) + ' |')
    lines += ['', '개선량은 E_before−E_after, 분기 차이는 E_after(full)−E_after(known)이다. 추천 점수와 오차 개선량은 직접 빼지 않는다.', '',
              '## 20% 억제의 사전 지정 3개 사례', '']
    for c in cases:
        if c['actual_strength'] != .2:
            continue
        a, b = c['branches']['assumed_full'], c['branches']['known_actual']
        if c['same_choice']:
            interpretation = '두 가정이 같은 표적을 선택했고 같은 추가 자료·재학습 seed에서 오차도 같았다. 점수의 크기가 달라도 첫 선택은 유지될 수 있다.'
        elif c['error_full_minus_known'] < 0:
            interpretation = '실제 값을 제공하면 선택이 바뀌었지만, 100% 가정의 선택 쪽이 재학습 후 오차가 더 작았다. 실제 값 제공이 항상 유리하지 않다.'
        else:
            interpretation = '실제 값을 제공한 선택의 재학습 후 오차가 더 작았다. 다만 초기 오차 대비 개선 여부는 별도로 읽어야 한다.'
        if a['improvement'] < 0 and b['improvement'] < 0:
            interpretation += ' 이 사례에서는 두 분기 모두 초기보다 악화했다.'
        lines.append(f"- seed {c['seed']}: full={a['target']}, known={b['target']}, 초기 {a['error_before']:.6f} → {a['error_after']:.6f}/{b['error_after']:.6f}. {interpretation}")
    lines += ['', '## 해석과 재현 범위', '',
              '- 전체 grid를 보존했다. 3개 seed와 한 망 계열의 결과로 일반적인 우월성이나 통계적 유의성을 주장하지 않는다.',
              '- 1B는 추천 가정의 효과를 분리한다. 같은 예산의 무작위 선택보다 유리한지는 이 두 분기만으로 답할 수 없다.',
              '- 새 조절망에서 검증할 가설: 실제 억제율이 낮을수록 100% 가정과 실제 값 제공 사이의 추천 순위 및 재학습 후 예측 오차 차이가 커질 수 있다.',
              '- 실제 데이터, GNW 망, 독립 반복 수 및 최종 acquisition 기준은 팀과 맞춰야 한다.',
              '- 재현 명령과 의존성은 [README](../README.md), 조건 차이는 [PROTOCOL](PROTOCOL.md), 실제 실행 이력과 한계는 [HANDOFF_CHATGPT](HANDOFF_CHATGPT.md)에 기록한다.']
    if kind == 'team':
        lines += ['', '팀 조건: 4 genes, 초기 128개, 후보 A/C/D, 평가 B(.5/1), 비표적 반응 RMSE, 16 epochs, 4 chains, 8 posterior draws × 128 MC. 추천 점수는 프로젝트 반응 불일치이며 논문의 edge-entropy에는 alpha 입력이 없다.',
                  '추가 자료 24개, 각 160행 학습 자료/조작 표지, 36개 평가표의 RMSE를 저장된 파일에서 독립 재계산해 확인했다. 이 seed들은 기존 팀 실행 20261119/20261120과 다르다.',
                  'PyTorch 2.2.2 CPU. 초기 snapshot/학습 예산이 작은 진단으로 posterior 수렴과 예측 성능을 입증하지 않는다. 학습 로그의 SHD/NLL 등의 nan은 정답 그래프/validation 분할을 전달하지 않은 미산출 진단이며, 실제 비교 RMSE와 예측은 유한함을 검사했다.']
    filename = 'DEVELOPMENT_RUN.md' if kind == 'development' else 'TEAM_RUN.md'
    (ROOT / 'docs' / filename).write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    checked = [(kind, *audit(kind)) for kind in ('development', 'team')]
    # Do not change tracked documentation until all runs and audits succeed.
    for kind, folder, cases, metadata, stats in checked:
        document(kind, folder, cases, metadata, stats)
        print(kind, json.dumps(stats))
