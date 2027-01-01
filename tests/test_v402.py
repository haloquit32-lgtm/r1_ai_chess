import threading
import chess
import numpy as np
import pytest
from boardvlm import launcher_r1, live, settings, tray, updater


@pytest.mark.parametrize('bad', [None, 'nan', float('inf'), 'bad'])
def test_invalid_score(bad):
    assert live.eval_share({'score': bad}, True) is None


def test_turn_and_mate():
    assert live.eval_share({'score': 28, '_turn': 'b'}, True)[1] == '-0.28'
    assert live.eval_share({'score_kind': 'mate', 'score': -2}, False) == (1, '#2')


def test_change_discards_last_bar_and_panic_disarms():
    s = live.LiveSession(None, None, '', play=True, log=lambda *_: None)
    s.board = chess.Board()
    s.frame = np.zeros((900, 1000, 3), dtype=np.uint8)
    s.quad = np.array([(100,50),(900,50),(900,850),(100,850)], dtype=np.float32)
    s.engine = {1: {'score': 38, 'score_kind': 'cp'}}
    assert s._eval_bar()['text'] == '+0.38'
    s.engine.clear()
    s.board.push_san('e4')
    assert s._eval_bar() is None
    s.panic_stop()
    s.request_move()
    assert not s.toggle_autoplay() and not s._move_requests
    s.panic_resume()
    assert not s.play


def test_persist(tmp_path):
    settings.save({'overlay_glow': False, 'backend': 'DirectML'}, tmp_path)
    st = settings.load(tmp_path)
    assert st['overlay_glow'] is False
    assert [r['id'] for r in launcher_r1.backends(st['backend']) if r['on']] == ['DirectML']


def test_menu():
    event = threading.Event()
    icon = tray.TrayIcon('4', on_exit=lambda: None, on_restore=event.set)
    next(row[2] for row in icon.menu_spec() if row[0] == 'restore')()
    assert event.is_set()


def test_single_check():
    gate = threading.Event()
    calls = []
    def check(*args, **kwargs):
        calls.append(kwargs)
        gate.wait(2)
        return {'status':'staged','version':'5'}
    checks = updater.ReleaseChecks('4', check=check)
    checks.poll()
    checks.poll(True)
    gate.set()
    assert checks.finish() and len(calls) == 1 and not calls[0]['apply_now']
    assert 'ready' in checks.label()


def test_missing_digest_fails_closed(tmp_path, monkeypatch):
    rel = updater.Release(version='5', tag='v5', asset_url='https://example.org/a.zip',
                          asset_name=updater.ASSET_NAME, sha256=None, sha_url=None)
    monkeypatch.setattr(updater, 'latest_release', lambda *a, **kw: rel)
    monkeypatch.setattr(updater, 'download_asset', lambda *a, **kw: pytest.fail('download'))
    result = updater.auto_update('4', install_dir=tmp_path, state_path=tmp_path/'state', force=True)
    assert result['status'] == 'error' and 'SHA-256' in result['error']


def test_mirrors_legal_positions():
    import train
    from boardvlm import play_net as pn
    orig = train.synthetic_dataset(80, 71)
    ds = train.augment(orig, 7)
    for i, idx in enumerate(ds['y']):
        board = pn.unpack_board(ds['pieces'][i], ds['flags'][i])
        assert board.is_valid() and int(idx) in pn.legal_indices(board)


def test_all_tabs_render_without_network(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    monkeypatch.setattr(settings, 'load', lambda: dict(settings.DEFAULTS))
    win = launcher_r1.LauncherR1('4.0.2')
    win.cv = MagicMock()
    win.checks = updater.ReleaseChecks('4', enabled=False)
    for tab in launcher_r1.TABS:
        win._click('tab:' + tab)
        assert 'play' in win.hit and 'updates' in win.hit
