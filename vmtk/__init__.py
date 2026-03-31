"""VMTK — Vascular Modeling Toolkit.

Vessel segmentation, centerline extraction, and CFD preprocessing
for medical image analysis.

Usage:
    from vmtk import vmtkscripts
    centerlines = vmtkscripts.vmtkCenterlines()
    centerlines.Surface = my_surface
    centerlines.Execute()
"""
__version__ = "1.5.1"

try:
    from vmtkScripts import *
except ImportError:
    pass
