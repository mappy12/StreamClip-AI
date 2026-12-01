from collections import defaultdict
import math

from .settings import AppError


VERSION = 1
DEFAULT_MINUTES = 30
MIN_MINUTES = 5
MAX_MINUTES = 120


def validate_minutes(minutes):
    if (type(minutes) not in (int, float) or not MIN_MINUTES <= minutes <= MAX_MINUTES
            or minutes != int(minutes)):
        raise AppError(f'Укажите длину обзора от {MIN_MINUTES} до {MAX_MINUTES} минут.')
    return int(minutes)


def select_episodes(candidates, duration, minutes):
    budget = min(duration, 60 * validate_minutes(minutes))
    chapters = max(1, min(math.ceil(duration / 1800), math.ceil(budget / 90)))
    groups = defaultdict(list)
    ranked = sorted(candidates, key=lambda row: (-row['score'], row['end'] - row['start'], row['start'], row['id']))
    for row in ranked:
        center = (row['start'] + row['end']) / 2
        group = min(chapters - 1, int(chapters * center / duration))
        groups[group].append(row)

    selected = []
    selected_ids = set()
    spent = 0.

    def take_best(pool, allowance):
        nonlocal spent
        for row in pool:
            start, end = row['start'], row['end']
            if end - start > min(allowance, budget - spent) + 1e-6 or row['id'] in selected_ids:
                continue
            if any(start < other['end'] and end > other['start'] for other in selected):
                continue
            selected.append({**row, 'status': 'approved', 'edit_mode': 'tight'})
            selected_ids.add(row['id'])
            spent += end - start
            return end - start
        return 0.

    # Give each stretch of the stream a chance before spending the rest on stronger episodes.
    allowance = budget / max(1, len(groups))
    for index, group in enumerate(sorted(groups)):
        fair_share = (budget - spent) / (len(groups) - index)
        take_best(groups[group], fair_share)
    for group in groups.values():
        chosen = sum(row['end'] - row['start'] for row in group if row['id'] in selected_ids)
        while chosen < allowance:
            length = take_best(group, allowance - chosen)
            if not length:
                break
            chosen += length
    while take_best(ranked, budget - spent):
        pass
    return sorted(selected, key=lambda row: (row['start'], row['end'], row['id']))
