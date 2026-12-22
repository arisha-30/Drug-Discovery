import csv
import math
import os
from pathlib import Path

def read_history():
    path = Path(os.getenv('TRAINING_HISTORY', 'logs/metrics.csv'))
    if not path.is_file():
        return {'available': False, 'source': path.name, 'message': 'Supply logs/metrics.csv (Lightning CSVLogger) or set TRAINING_HISTORY to a TensorBoard event file. No history is reconstructed from weights.', 'series': []}
    try:
        series = []
        if path.name.startswith('events.out.tfevents'):
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events = EventAccumulator(str(path), size_guidance={'scalars': 0}).Reload()
            for tag in events.Tags()['scalars']:
                if any(s in tag for s in ['loss', 'val_', 'test_']):
                    series.append({'metric': tag, 'axis': 'step', 'points': [{'x': v.step, 'value': v.value} for v in events.Scalars(tag) if math.isfinite(v.value)]})
        else:
            with path.open(newline='', encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            if not rows: raise ValueError('Empty CSV')
            axis = 'step' if 'step' in rows[0] else 'epoch' if 'epoch' in rows[0] else None
            if axis is None: raise ValueError('CSV needs step or epoch column')
            for metric in rows[0]:
                if metric in ['step','epoch'] or not any(s in metric for s in ['loss','val_','test_']): continue
                points = []
                for row in rows:
                    try:
                        x,y = float(row[axis]), float(row[metric])
                        if math.isfinite(x) and math.isfinite(y): points.append({'x': x, 'value': y})
                    except (ValueError, TypeError): pass
                if points: series.append({'metric': metric, 'axis': axis, 'points': sorted(points, key=lambda p:p['x'])})
        return {'available': bool(series), 'source': path.name, 'series': series, 'checkpoint_marker': None,
                'message': 'Historical source; checkpoint/run correspondence has not been verified. Missing points are omitted.'}
    except Exception as e:
        return {'available': False, 'source': path.name, 'series': [], 'message': 'History could not be parsed. Verify CSV numeric columns and step/epoch axes, or TensorBoard event format.'}
