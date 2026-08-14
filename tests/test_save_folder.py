import importlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestSaveFolderCreation(unittest.TestCase):
    def test_nested_save_folder_is_created(self):
        saved_argv = sys.argv[:]
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, 'a', 'b', 'c')
            sys.argv = ['train.py', '--save_folder', nested]
            try:
                if 'train' in sys.modules:
                    importlib.reload(sys.modules['train'])
                else:
                    importlib.import_module('train')
                self.assertTrue(os.path.isdir(nested))
                # Re-importing with the same folder must be idempotent.
                importlib.reload(sys.modules['train'])
                self.assertTrue(os.path.isdir(nested))
            finally:
                sys.argv = saved_argv


if __name__ == '__main__':
    unittest.main()
