from unittest.mock import mock_open, patch

from data.coco import get_label_map


def test_get_label_map_closes_file():
    m = mock_open(read_data='1,2\n3,4\n')
    with patch('builtins.open', m):
        result = get_label_map('dummy_label.txt')
    assert result == {1: 2, 3: 4}
    m.assert_called_once_with('dummy_label.txt', 'r')
    m.return_value.__enter__.assert_called_once()
    m.return_value.__exit__.assert_called_once()
