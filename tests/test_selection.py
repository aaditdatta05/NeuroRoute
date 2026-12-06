from neuroroute.selection import parse_selection, solve_selection


def test_selection_reports_ties_and_infeasibility():
    prompt = 'Choose exactly one item to maximize value under a total weight limit of 3. A has weight 2 and value -1, B has weight 3 and value -1.'
    result = solve_selection(parse_selection(prompt))
    assert 'Maximum value: -1' in result
    assert 'A (weight 2)' in result and 'B (weight 3)' in result
    assert solve_selection(parse_selection(prompt.replace('limit of 3', 'limit of 1'))).startswith('No feasible selection')


def test_selection_rejects_unsupported_constraints_and_search_size():
    prompt = 'Choose exactly 10 items to maximize value under a total weight limit of 3. '
    entries = ', '.join(f'Item{i} has weight 1 and value 1' for i in range(20))
    assert parse_selection(prompt + entries) is None
    assert parse_selection(prompt.replace('10 items', 'one item') + entries + '. Include Item0.') is None
