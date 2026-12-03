"""ThangaBalls v5 inspection library.

ballprep      find the ball, crop it to a fixed size, ring/mask geometry
features      ResNet18 (layer1-3) feature extractor running on ONNX Runtime
radial_padim  radial PaDiM: one Gaussian per ring around the ball centre
detector      frame scoring, ball verdict (OK / REWORK) and suspected defect type
"""

__version__ = "5.0.0"
