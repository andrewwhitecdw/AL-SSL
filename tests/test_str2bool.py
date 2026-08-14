import os
import sys

# test.py parses sys.argv at import time, so provide a minimal argv.
sys.argv = [os.path.join(os.path.dirname(__file__), '..', 'test.py')]

import test  # noqa: E402


def test_str2bool_helper():
    assert test.str2bool(True) is True
    assert test.str2bool(False) is False
    assert test.str2bool('False') is False
    assert test.str2bool('false') is False
    assert test.str2bool('FALSE') is False
    assert test.str2bool('TRUE') is True
    assert test.str2bool('0') is False
    assert test.str2bool('1') is True


def test_cuda_flag_parsing():
    parser = test.argparse.ArgumentParser()
    parser.add_argument('--cuda', default=True, type=test.str2bool)
    assert parser.parse_args([]).cuda is True
    assert parser.parse_args(['--cuda=False']).cuda is False
    assert parser.parse_args(['--cuda=true']).cuda is True
