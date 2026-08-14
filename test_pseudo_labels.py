import unittest
import numpy as np
import torch

from pseudo_labels import get_pseudo_labels


class FakeTestset:
    def __init__(self, height=300, width=300):
        self.height = height
        self.width = width

    def pull_image(self, idx):
        return np.random.randint(0, 255, (self.height, self.width, 3), dtype=np.uint8)


class FakeNet:
    def __init__(self, detections):
        self.detections = detections

    def __call__(self, x):
        return self.detections


class TestPseudoLabels(unittest.TestCase):
    def test_background_class_is_not_emitted(self):
        labels = ["cat", "dog"]
        # SSD detection tensor shape: [batch, num_classes, top_k, 5].
        # Index 0 is background; real classes are 1..2.
        detections = torch.zeros(1, 3, 2, 5)

        # Background with a high score must be ignored.
        detections[0, 0, 0, 0] = 0.99
        detections[0, 0, 0, 1:] = torch.tensor([0.1, 0.1, 0.5, 0.5])

        # "cat" (real class id 0) with a high score must be emitted.
        detections[0, 1, 0, 0] = 0.99
        detections[0, 1, 0, 1:] = torch.tensor([0.2, 0.2, 0.6, 0.6])

        # "dog" below threshold must not be emitted.
        detections[0, 2, 0, 0] = 0.3

        boxes = get_pseudo_labels(
            FakeTestset(), FakeNet(detections), labels,
            unlabeled_set=[7], threshold=0.5, voc=1,
        )

        self.assertIn(7, boxes)
        preds = boxes[7]
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0][1], 0)  # label id for cat
        self.assertEqual(preds[0][2], "cat")


if __name__ == "__main__":
