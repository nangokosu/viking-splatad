"""Recording stand-ins for the pyvista module, shared by the PyVista drawing tests (no PyVista needed)."""

from types import SimpleNamespace

import numpy as np

STUB_IMAGE_SIDE = 4
CHANNELS = 3


class RecordingPolyData:
    """Stand-in for ``pyvista.PolyData``: remembers points, scalars and glyph arguments."""

    def __init__(self, points, lines=None, faces=None):
        """Store points (and line or face cells)."""
        self.points = np.asarray(points)
        self.lines = lines
        self.faces = faces
        self.point_data = {}
        self.glyph_kwargs = None

    def __setitem__(self, name, values):
        """Record a point scalar array."""
        self.point_data[name] = np.asarray(values)

    def glyph(self, **glyph_kwargs):
        """Record the glyph arguments and return self (the cubes keep the scalars)."""
        self.glyph_kwargs = glyph_kwargs
        return self


class RecordingPlotter:
    """Stand-in for ``pyvista.Plotter`` that records the calls the renderers use."""

    instances = []

    def __init__(self, **kwargs):
        """Record constructor arguments and register the instance."""
        self.kwargs = kwargs
        self.meshes = []
        self.texts = []
        self.subplots = []
        self.linked = False
        self.closed = False
        self.camera_position = None
        self.background = None
        RecordingPlotter.instances.append(self)

    def add_mesh(self, mesh, **mesh_kwargs):
        """Record one mesh."""
        self.meshes.append((mesh, mesh_kwargs))

    def add_text(self, text, **text_kwargs):
        """Record one text."""
        self.texts.append(text)

    def subplot(self, row, column):
        """Record a subplot activation."""
        self.subplots.append((row, column))

    def set_background(self, colour):
        """Record the background colour."""
        self.background = np.asarray(colour)

    def link_views(self):
        """Record that views were linked."""
        self.linked = True

    def enable_depth_peeling(self):
        """No-op."""

    def screenshot(self, return_img=False):
        """Return a dummy uint8 image."""
        return np.zeros((STUB_IMAGE_SIDE, STUB_IMAGE_SIDE, CHANNELS), dtype=np.uint8)

    def close(self):
        """Record the close."""
        self.closed = True


class FakePyvista:
    """Stand-in for the ``pyvista`` module."""

    PolyData = RecordingPolyData
    Plotter = RecordingPlotter

    @staticmethod
    def Cube(**cube_kwargs):
        """Return the cube arguments as a namespace."""
        return SimpleNamespace(**cube_kwargs)
