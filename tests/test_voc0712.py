import unittest

from data.voc0712 import VOCDetection


class TestPseudoLabelIndices(unittest.TestCase):
    def test_none_returns_empty_list(self):
        dataset = object.__new__(VOCDetection)
        dataset.pseudo_labels = None
        self.assertEqual(dataset.get_pseudo_label_indices(), [])

    def test_dict_returns_keys(self):
        dataset = object.__new__(VOCDetection)
        dataset.pseudo_labels = {0: 'a', 5: 'b'}
        self.assertEqual(dataset.get_pseudo_label_indices(), [0, 5])

    def test_membership_on_none_is_safe(self):
        dataset = object.__new__(VOCDetection)
        dataset.pseudo_labels = None
        indices = dataset.get_pseudo_label_indices()
        self.assertIsInstance(indices, list)
        self.assertNotIn(0, indices)


if __name__ == '__main__':
    unittest.main()
