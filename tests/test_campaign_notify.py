"""Keep long event payloads from becoming unsent TUI composer text."""
from unittest import mock

from orchestrate.campaign import notify


def test_submit_waits_for_literal_paste_to_settle():
    order = []
    with mock.patch.object(notify, '_session_exists', return_value=True), \
         mock.patch.object(notify.subprocess, 'run', side_effect=lambda args, **kwargs: order.append(args)), \
         mock.patch.object(notify.time, 'sleep', side_effect=lambda seconds: order.append(seconds)):
        assert notify.notify('example', 'long worker event')
    assert order == [
        ['tmux', 'send-keys', '-t', 'enginetailor-mgr-example', '-l', 'long worker event'],
        0.5,
        ['tmux', 'send-keys', '-t', 'enginetailor-mgr-example', 'Enter'],
    ]


def test_inventory_events_do_not_echo_back_into_manager():
    with mock.patch.object(notify, 'notify') as send:
        assert not notify.notify_event('example', {'type': 'memory_classified'})
        send.assert_not_called()


def test_worker_event_still_wakes_manager():
    with mock.patch.object(notify, 'notify', return_value=True) as send, \
         mock.patch.object(notify.events, 'one_line', return_value='verified worker'):
        assert notify.notify_event('example', {'type': 'verified'})
        send.assert_called_once_with('example', 'EVENT verified worker')
