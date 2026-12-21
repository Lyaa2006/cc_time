"""Shared EIA task metadata for profiles and forecasting agents."""
import json
from pathlib import Path

TASK_CONTEXT = Path(__file__).resolve().parents[1] / 'prompts/tasks/eia930.json'

def load_task_context():
    return json.loads(TASK_CONTEXT.read_text(encoding='utf-8'))

def fev_task_descriptions():
    context = load_task_context()
    return {'task_description': context['task_description'],
            'column_descriptions': context['column_descriptions']}
