"""Headless regression checks for the previously missing plotting helpers."""
import tempfile
from pathlib import Path
import unittest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from compare_primary_selection import natural_key, plot_images, plot_positions


class SelectionPlots(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_numeric_frame_order(self):
        self.assertEqual(sorted(['frame_10.png', 'frame_2.png'], key=natural_key),
                         ['frame_2.png', 'frame_10.png'])

    def test_figures_render_with_single_primary_and_no_supports(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'frame.png'
            plt.imsave(path, np.zeros((3, 4, 3)))
            images = plot_images('Inputs', [0], np.array([[1, 2]]),
                                 [path] * 3, ['p', 's1', 's2'])
            images.canvas.draw()
            self.assertEqual(len(images.axes), 3)
            positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
            figure = plot_positions(positions, [('Primary only', [0, 1], []),
                                                 ('Support', [0], [[1, 2]])])
            figure.canvas.draw()
            self.assertEqual(len(figure.axes), 2)


if __name__ == '__main__':
    unittest.main()
