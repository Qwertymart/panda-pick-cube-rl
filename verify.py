"""Проверка комплекта без PyTorch и GPU."""
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path
from statistics import mean

from train import ROOT, RUNS


def table(name):
    with (ROOT / 'results' / name).open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def main():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename
    for p in ROOT.rglob('*.py'):
        if not any(s in p.parts for s in ('.venv','replay','evaluations')):
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
    for cell in json.loads((ROOT / 'practice2.ipynb').read_text())['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']), 'practice2.ipynb', 'exec')
    summary = table('summary.csv')
    episodes = table('episodes.csv')
    rewards = table('rewards.csv')
    assert [row['run'] for row in summary] == list(RUNS)
    assert len(episodes)==60
    for row in summary:
        name = row['run']
        checkpoint = ROOT / row['checkpoint']
        assert checkpoint.stem == 'model_' + str(int(row['iterations']) - 1)
        with zipfile.ZipFile(checkpoint) as z:
            assert z.testzip() is None
        info = json.loads((ROOT/'experiments'/name/'inference.json').read_text())
        data = [e for e in episodes if e['run']==name]
        assert [int(e['seed']) for e in data] == list(range(42,52))
        for ep, orig in zip(data,info['episodes'],strict=True):
            assert all(str(val)==ep[key] for key,val in orig.items())
            assert (float(ep['distance_m'])<0.05)==(ep['success']=='True')
        assert float(row['distance_cm']) == round(100*mean(float(e['distance_m']) for e in data),2)
        assert float(row['eval_reward']) == round(mean(float(e['reward']) for e in data),2)
        assert int(row['successes']) == sum(e['success']=='True' for e in data) == info['successes']
        assert int(row['grasps']) == sum(e['grasp']=='True' for e in data) == info['grasps']
        assert float(row['sr']) == info['successes']/10
        assert any(p['run']==name for p in rewards)
    for doc in ('README.md','REPORT.md'):
        for link in re.findall(r'\]\(([^)]+)\)',(ROOT/doc).read_text()):
            if not link.startswith('https://'):
                assert (ROOT/link).exists(), link
    print('OK: 6 чекпоинтов, 60 эпизодов, таблицы, ссылки и контрольные суммы')


if __name__ == '__main__':
    main()
