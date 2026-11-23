"""Archive known notebooks/packages and clear disposable caches, never dataset/run data."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import shutil

KNOWN=['notebooks','benchmark_tutti_modelli','zuco1_tre_task_pronto','old',
       'benchmark_tutti_modelli.zip','zuco1_tre_task_pronto.zip','zuco1_tre_task_fix_duplicati.zip']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def plan(project):
    project=Path(project).resolve()
    if not (project/'analysis/physical_window_readers.py').is_file() or not (project/'models').is_dir():
        raise ValueError('La cartella non è il progetto ZuCo atteso.')
    if ((project/'old/runs').exists() and not (project/'runs').exists()) or ((project/'old/analysis').exists() and not (project/'analysis/zuco_three_tasks.py').is_file()):
        raise ValueError('Codice o risultati attivi dentro old: eseguire prima python ripristina_struttura.py --apply.')
    paths=[project/name for name in KNOWN]
    paths+=list(project.glob('*.ipynb'))
    guide=project/'docs/USO_SCRIPT.md'
    if guide.is_file() and (project/'README.md').is_file() and (project/'README.md').read_bytes()!=guide.read_bytes():
        paths.append(project/'README.md')
    return sorted({p for p in paths if p.exists() and not p.is_symlink()})


def cleanup(project,apply=False):
    project=Path(project).resolve();paths=plan(project)
    for p in paths:print(('ARCHIVIA: ' if apply else 'DA ARCHIVIARE: ')+str(p.relative_to(project)))
    if not apply:
        print('Anteprima: nessuna modifica. Dataset, runs, modelli e helper Python non sono candidati.')
        return None
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination=project/'archive'/f'cleanup_{stamp}'
    destination.mkdir(parents=True,exist_ok=False)
    records=[]
    for p in paths:
        files=sorted(v for v in p.rglob('*') if v.is_file() and not v.is_symlink()) if p.is_dir() else [p]
        # Record every original byte before moving a folder, never copy the recordings.
        entries=[dict(path=str(v.relative_to(project)),size=v.stat().st_size,sha256=sha(v)) for v in files]
        target=destination/p.relative_to(project);target.parent.mkdir(parents=True,exist_ok=True)
        p.rename(target)
        for entry in entries:
            if sha(destination/entry['path'])!=entry['sha256']:
                raise ValueError(f'Archivio da controllare: {entry["path"]}')
        records.append(dict(original=str(p.relative_to(project)),archived=str(target.relative_to(project)),files=entries))
        (destination/'manifest.json').write_text(json.dumps(dict(moves=records,complete=False),indent=2))
    guide=project/'docs/USO_SCRIPT.md'
    if guide.is_file():(project/'README.md').write_bytes(guide.read_bytes())
    purged=[]
    for base in [project,project/'analysis',project/'models',project/'tcformer',project/'tests']:
        for name in ['__pycache__','.pytest_cache','.DS_Store']:
            p=base/name
            if p.is_symlink():continue
            if p.is_dir():shutil.rmtree(p);purged.append(str(p.relative_to(project)))
            elif p.is_file():p.unlink();purged.append(str(p.relative_to(project)))
    (destination/'manifest.json').write_text(json.dumps(dict(moves=records,complete=True,purged_disposable_caches=purged),indent=2))
    print('Archivio verificato:',destination)
    print('Sono stati eliminati soltanto cache Python/pytest e .DS_Store; nessun MAT, input, checkpoint o risultato.')
    return destination
