"""Create and verify a non-destructive research archive; never delete datasets."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import zipfile
from analysis.task_reader_network import sha256


def candidates(project):
    project=Path(project)
    paths=[]
    for name in ['analysis','models','tcformer','notebooks','docs','references','tests','archive','reports']:
        for p in (project/name).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in {
                '.py','.ipynb','.md','.json','.csv','.bib','.txt','.yaml','.yml','.sha256','.pt','.pth','.tex','.zip'}:
                paths.append(p)
    paths += [p for p in project.iterdir() if p.is_file() and
              (p.suffix in {'.py','.md'} or p.name in {'pyproject.toml','uv.lock','requirements-audit.txt','ripristino_manifest.json'})]
    for p in (project/'runs').rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        relative=p.relative_to(project/'runs')
        compact = (relative.parts[0].startswith('three_tasks_') and 'inputs' in relative.parts)
        if p.suffix in {'.csv','.json','.pt','.png','.pdf','.md','.txt','.sha256'} or (compact and p.suffix=='.npz'):
            paths.append(p)
    return sorted(set(paths))


def archive(project, output):
    project=Path(project).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    if not output.parent.is_dir():raise FileNotFoundError(output.parent)
    paths=candidates(project)
    if output in paths:raise ValueError('La destinazione non deve essere un input.')
    required=sum(p.stat().st_size for p in paths)
    if shutil.disk_usage(output.parent).free < required*1.05:
        raise OSError(f'Spazio prudenziale richiesto per archivio: {required*1.05/1e9:.2f} GB')
    manifest={str(p.relative_to(project)):dict(size=p.stat().st_size,sha256=sha256(p)) for p in paths}
    env=dict(python=sys.version,platform=platform.platform(),
             packages=sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()))
    note={'scope':'Code, notebooks, run outputs/checkpoints and new compact inputs; no original MATs or old waveform caches.',
          'not_self_contained_for_whole_signal_analysis':True,
          'source_data_not_deleted':True}
    temporary=output.with_suffix(output.suffix+'.partial')
    if temporary.exists():raise FileExistsError(temporary)
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for p in paths:
            archive.write(p,str(p.relative_to(project)))
        archive.writestr('ARCHIVE_MANIFEST.json',json.dumps(manifest,indent=2))
        archive.writestr('ARCHIVE_ENVIRONMENT.json',json.dumps(env,indent=2))
        archive.writestr('ARCHIVE_SCOPE.json',json.dumps(note,indent=2))
    with zipfile.ZipFile(temporary) as archive:
        for name,record in manifest.items():
            digest=hashlib.sha256()
            with archive.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=record['sha256']:raise ValueError(f'Verifica fallita: {name}')
            # Detect source changes while an experiment is still running.
            if sha256(project/name)!=record['sha256']:raise ValueError(f'File cambiato durante archivio: {name}')
    temporary.replace(output)
    digest=sha256(output)
    output.with_suffix(output.suffix+'.sha256').write_text(f'{digest}  {output.name}\n')
    print(f'Archivio verificato: {output}\nFile: {len(manifest)}; dimensione {output.stat().st_size/1e9:.3f} GB')
    print('Nessun dato eliminato. Verificare anche la copia esterna prima della rimozione manuale dei MAT.')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).parents[1])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();archive(args.project,args.output)

if __name__=='__main__':main()
