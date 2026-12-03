"""Reuse recorded-prefix sampling; only RGB images cross the provider boundary."""
from pathlib import Path
from .tail_sampler import sample
from .state import atomic, signature
from evaluation.data.egolife_index import SegmentedVideo


def source_identity(task):
    video = task.video_path
    if isinstance(video, SegmentedVideo):
        return {'root': str(video.root.resolve()), 'index_sha256': video.index_sha256}
    path = Path(video).resolve()
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def cache_key(task, settings):
    return signature({'stream': task.stream_id, 'query': task.query_time_sec,
                      'settings': settings, 'source': source_identity(task)})


def prepare(root, task, settings, cache_root=None):
    key = cache_key(task, settings)
    directory = Path(cache_root)/key if cache_root else Path(root)/'media'/key
    directory.mkdir(parents=True, exist_ok=True)
    if cache_root:
        (Path(root)/'media'/key).mkdir(parents=True, exist_ok=True)
    audit_path = directory/'audit.json'
    if audit_path.exists():
        import json
        audit = json.loads(audit_path.read_text())
        if audit.get('media_key') != key or audit.get('settings') != settings:
            raise ValueError('Shared image cache metadata mismatch')
        check_files(root, audit)
        if cache_root:
            atomic(Path(root)/'media'/key/'audit.json', audit)
        return audit
    from PIL import Image
    frames, audit = sample(task.video_path, task.query_time_sec, settings['num_frames'])
    images = []
    for i, frame in enumerate(frames):
        rgb = frame.convert('RGB')
        original = list(rgb.size)
        rgb.thumbnail((settings['max_side'], settings['max_side']), Image.Resampling.LANCZOS)
        target = directory/f'{i:04d}.jpg'
        rgb.save(target, format='JPEG', quality=settings['jpeg_quality'])
        images.append({'path': str(target.resolve()) if cache_root else str(target.relative_to(root)),
                       'original_size': original, 'size': list(rgb.size)})
    audit.update(images=images, media_key=key, settings=settings)
    atomic(audit_path, audit)
    if cache_root:
        atomic(Path(root)/'media'/key/'audit.json', audit)
    return audit


def check_files(root, audit):
    for row in audit['images']:
        path = Path(root)/row['path']
        if not path.is_file():
            raise FileNotFoundError(f'Prepared image is missing: {path}')
