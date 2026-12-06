import re
from dataclasses import dataclass
from itertools import combinations
from math import comb


COUNTS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5}
PROMPT = re.compile(
    r'(?:independently verify this optimization puzzle\.\s*)?'
    r'(?:pick|choose|select) exactly (\d{1,2}|one|two|three|four|five) (?:different )?items? to maximize value '
    r'(?:under|with) a total weight limit of (\d{1,9})\.\s*(.+?)(?:\s+explain ties\.)?', re.I,
)
ITEM = re.compile(r'([A-Za-z][A-Za-z0-9_-]{0,23}) has weight (\d{1,9}) and value (-?\d{1,9})', re.I)


@dataclass(frozen=True)
class Selection:
    count: int
    capacity: int
    items: tuple[tuple[str, int, int], ...]


def parse_selection(prompt: str) -> Selection | None:
    match = PROMPT.fullmatch(prompt.strip())
    if not match:
        return None
    count_text, capacity, items_text = match.groups()
    count = int(count_text) if count_text.isdigit() else COUNTS[count_text.lower()]
    entries = re.split(r'\s*[,;]\s*(?:and\s+)?', items_text.rstrip('.'), flags=re.I)
    if not 1 <= count <= len(entries) <= 20 or comb(len(entries), count) > 10_000:
        return None
    items = []
    for entry in entries:
        item = ITEM.fullmatch(entry)
        if not item:
            return None
        name, weight, value = item.groups()
        items.append((name, int(weight), int(value)))
    if len({name.casefold() for name, _, _ in items}) != len(items):
        return None
    return Selection(count, int(capacity), tuple(items))


def solve_selection(selection: Selection) -> str:
    best_value = None
    best = []
    feasible = 0
    for group in combinations(selection.items, selection.count):
        weight = sum(item[1] for item in group)
        if weight > selection.capacity:
            continue
        feasible += 1
        value = sum(item[2] for item in group)
        if best_value is None or value > best_value:
            best_value = value
            best.clear()
        if value == best_value:
            best.append((' + '.join(item[0] for item in group), weight))
    if not best:
        return f'No feasible selection of {selection.count} items fits the weight limit of {selection.capacity}.'
    choices = '; '.join(f'{names} (weight {weight})' for names, weight in best[:20])
    if len(best) > 20:
        choices += f'; {len(best) - 20} more tied selections'
    return f'Maximum value: {best_value}. Optimal selections: {choices}. Checked {feasible} feasible selections.'
