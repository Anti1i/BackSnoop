import numpy as np


class KeyboardLayout:
    def __init__(self):
        self.scale = 10.0
        self.layout = {}
        for i, c in enumerate('qwertyuiop'):
            self.layout[c] = (i * 2, 0)
        for i, c in enumerate('asdfghjkl'):
            self.layout[c] = (i * 2 + 1, 1)
        for i, c in enumerate('zxcvbnm'):
            self.layout[c] = ((i + 1) * 2, 2)
        self.layout[' '] = (10, 3)

    def pos(self, c):
        x, y = self.layout.get(c.lower(), (10, 3))
        return np.array([x * self.scale, y * self.scale], dtype=np.float32)


KB = KeyboardLayout()
