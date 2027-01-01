"""Normalize UCI scores exactly once, before applying screen orientation."""
import math


def eval_share(info, white_to_move):
    if not isinstance(info, dict):
        return None
    kind = info.get('score_kind', 'cp')
    try:
        score = float(info['score'])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(score) or kind not in ('mate', 'cp'):
        return None
    turn = info.get('_turn')
    white = turn == 'w' if turn in ('w', 'b') else white_to_move
    value = score if white else -score
    if kind == 'mate':
        if not value.is_integer():
            return None
        if value == 0:
            return float(not white), 'mate'
        return float(value > 0), f'#{int(value)}'
    cp = max(-8000., min(8000., value))
    return 1 / (1 + math.exp(-0.00368208 * cp)), f'{(value or 0)/100:+.2f}'
