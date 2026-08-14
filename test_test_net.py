import unittest
import ast


class TestTestNetFixes(unittest.TestCase):
    def test_thresh_used_and_no_index_shadowing(self):
        with open('test.py') as f:
            source = f.read()
        tree = ast.parse(source)
        func = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == 'test_net':
                func = node
                break
        self.assertIsNotNone(func)

        lines = source.splitlines()
        end_line = getattr(func, 'end_lineno', len(lines))
        func_source = '\n'.join(lines[func.lineno - 1:end_line])

        # The threshold argument must be used, not the hard-coded 0.6.
        self.assertIn('>= thresh', func_source)
        self.assertNotIn('>= 0.6', func_source)

        # The inner class loop must not shadow the outer image loop variable i.
        loop_targets = []
        for node in ast.walk(func):
            if isinstance(node, ast.For):
                loop_targets.append(node.target.id)
        self.assertGreaterEqual(len(loop_targets), 2)
        self.assertIn('i', loop_targets)
        self.assertNotEqual(loop_targets[0], loop_targets[1])

