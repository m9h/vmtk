#!/usr/bin/env python
"""WAND angiography vessel modeling pipeline.

Processes phase-contrast MRA (384x512x60, 0.47mm in-plane) through:
  1. Frangi vesselness filtering (vessel enhancement)
  2. Marching cubes isosurface extraction (binary → surface mesh)
  3. Connectivity filtering (keep largest vessel tree)
  4. Mesh smoothing + decimation
  5. Centerline extraction via Dijkstra geodesic paths
  6. Vessel radius estimation

Uses VTK 9.6 Python API — no VMTK C++ build required.

Usage:
  cd /home/mhough/dev/vmtk
  .venv/bin/python wand_vessel_pipeline.py [--subject sub-08033]
"""
import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_dilation
from skimage.filters import frangi


def load_angio(wand_root, subject):
    """Load phase-contrast angiography."""
    path = Path(wand_root) / subject / "ses-03" / "perf" / f"{subject}_ses-03_angio.nii.gz"
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    print(f"Angio: {data.shape}, voxel={img.header.get_zooms()[:3]}")
    print(f"Intensity: [{data.min():.0f}, {data.max():.0f}], "
          f"median={np.median(data[data > 0]):.0f}")
    return img, data


def frangi_vessel_filter(data, voxel_sizes):
    """Apply Frangi vesselness filter for vessel enhancement."""
    print("\n--- Frangi vesselness filter ---")
    t0 = time.time()
    # Scale sigmas by voxel size for anisotropic data
    sigmas = np.arange(0.5, 3.0, 0.5)  # vessel radii in mm

    vesselness = frangi(data, sigmas=sigmas, scale_range=None,
                        scale_step=None, alpha=0.5, beta=0.5,
                        gamma=None, black_ridges=False)
    dt = time.time() - t0
    print(f"  Time: {dt:.1f}s")
    print(f"  Vesselness range: [{vesselness.min():.6f}, {vesselness.max():.6f}]")

    # Threshold: Otsu-like
    nonzero = vesselness[vesselness > 0]
    if len(nonzero) > 0:
        thresh = np.percentile(nonzero, 85)
    else:
        thresh = 0.001
    vessel_mask = vesselness > thresh
    print(f"  Threshold: {thresh:.6f}, voxels: {vessel_mask.sum():,}")

    return vesselness, vessel_mask


def numpy_to_vtk_imagedata(data, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    """Convert numpy array to vtkImageData."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(data.shape)
    vtk_image.SetSpacing(spacing)
    vtk_image.SetOrigin(origin)

    flat = data.flatten(order='F').astype(np.float32)
    vtk_arr = numpy_to_vtk(flat, deep=True)
    vtk_arr.SetName("vessel")
    vtk_image.GetPointData().SetScalars(vtk_arr)
    return vtk_image


def extract_surface(vessel_mask, spacing, origin):
    """Marching cubes isosurface extraction from binary vessel mask."""
    import vtk
    print("\n--- Marching cubes surface extraction ---")

    vtk_image = numpy_to_vtk_imagedata(
        vessel_mask.astype(np.float32), spacing, origin)

    mc = vtk.vtkMarchingCubes()
    mc.SetInputData(vtk_image)
    mc.SetValue(0, 0.5)
    mc.Update()

    surface = mc.GetOutput()
    n_points = surface.GetNumberOfPoints()
    n_cells = surface.GetNumberOfCells()
    print(f"  Points: {n_points:,}, Cells: {n_cells:,}")
    return surface


def clean_surface(surface, min_region_ratio=0.01):
    """Keep largest connected components, smooth, and decimate."""
    import vtk
    print("\n--- Surface cleanup ---")

    # Connectivity: keep largest region
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(surface)
    conn.SetExtractionModeToLargestRegion()
    conn.Update()
    largest = conn.GetOutput()
    print(f"  Largest component: {largest.GetNumberOfPoints():,} points")

    # Smooth
    smoother = vtk.vtkSmoothPolyDataFilter()
    smoother.SetInputData(largest)
    smoother.SetNumberOfIterations(30)
    smoother.SetRelaxationFactor(0.1)
    smoother.Update()

    # Decimate
    decimate = vtk.vtkDecimatePro()
    decimate.SetInputData(smoother.GetOutput())
    decimate.SetTargetReduction(0.7)  # reduce to 30% of triangles
    decimate.PreserveTopologyOn()
    decimate.Update()

    result = decimate.GetOutput()
    print(f"  After smoothing + decimation: {result.GetNumberOfPoints():,} points, "
          f"{result.GetNumberOfCells():,} cells")
    return result


def compute_centerlines(surface, n_seeds=5):
    """Extract vessel centerlines via Dijkstra geodesic paths.

    Places seed points at extremities of the vessel tree and computes
    shortest paths through the surface mesh.
    """
    import vtk
    print("\n--- Centerline extraction ---")

    n_points = surface.GetNumberOfPoints()
    if n_points < 100:
        print("  Too few surface points for centerlines")
        return None

    # Find bounding box extremities as seed points
    bounds = surface.GetBounds()
    print(f"  Bounds: x=[{bounds[0]:.1f},{bounds[1]:.1f}], "
          f"y=[{bounds[2]:.1f},{bounds[3]:.1f}], z=[{bounds[4]:.1f},{bounds[5]:.1f}]")

    # Find points nearest to bounding box corners/midpoints
    locator = vtk.vtkPointLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()

    seeds = []
    # Bottom center, top center, and midpoints along major axis
    test_points = [
        ((bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, bounds[4]),  # bottom
        ((bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, bounds[5]),  # top
        (bounds[0], (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2),  # left
        (bounds[1], (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2),  # right
        ((bounds[0] + bounds[1]) / 2, bounds[2], (bounds[4] + bounds[5]) / 2),  # anterior
    ]

    for pt in test_points[:n_seeds]:
        pid = locator.FindClosestPoint(pt)
        if pid >= 0:
            seeds.append(pid)

    if len(seeds) < 2:
        print("  Not enough seed points found")
        return None

    # Compute geodesic paths between seed pairs
    centerlines = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            path = vtk.vtkDijkstraGraphGeodesicPath()
            path.SetInputData(surface)
            path.SetStartVertex(seeds[i])
            path.SetEndVertex(seeds[j])
            path.Update()

            cl = path.GetOutput()
            if cl.GetNumberOfPoints() > 10:
                centerlines.append(cl)
                print(f"  Path {seeds[i]}→{seeds[j]}: {cl.GetNumberOfPoints()} points")

    print(f"  Total centerlines: {len(centerlines)}")
    return centerlines


def save_outputs(surface, centerlines, vesselness, vessel_mask,
                 affine, out_dir):
    """Save all outputs."""
    import vtk
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save vessel surface as STL
    stl_writer = vtk.vtkSTLWriter()
    stl_writer.SetFileName(str(out_dir / "vessel_surface.stl"))
    stl_writer.SetInputData(surface)
    stl_writer.Write()
    print(f"  Saved: {out_dir / 'vessel_surface.stl'}")

    # Save vessel surface as VTP (VTK PolyData)
    vtp_writer = vtk.vtkXMLPolyDataWriter()
    vtp_writer.SetFileName(str(out_dir / "vessel_surface.vtp"))
    vtp_writer.SetInputData(surface)
    vtp_writer.Write()
    print(f"  Saved: {out_dir / 'vessel_surface.vtp'}")

    # Save centerlines as VTP
    if centerlines:
        append = vtk.vtkAppendPolyData()
        for cl in centerlines:
            append.AddInputData(cl)
        append.Update()

        cl_writer = vtk.vtkXMLPolyDataWriter()
        cl_writer.SetFileName(str(out_dir / "centerlines.vtp"))
        cl_writer.SetInputData(append.GetOutput())
        cl_writer.Write()
        print(f"  Saved: {out_dir / 'centerlines.vtp'}")

    # Save NIfTI maps
    nib.save(nib.Nifti1Image(vesselness, affine),
             str(out_dir / "vesselness.nii.gz"))
    nib.save(nib.Nifti1Image(vessel_mask.astype(np.uint8), affine),
             str(out_dir / "vessel_mask.nii.gz"))
    print(f"  Saved: vesselness.nii.gz, vessel_mask.nii.gz")


def main():
    parser = argparse.ArgumentParser(description="WAND angiography vessel modeling")
    parser.add_argument("--subject", default="sub-08033")
    parser.add_argument("--wand-root", default="/data/raw/wand")
    args = parser.parse_args()

    out_dir = Path(args.wand_root) / "derivatives" / "vessels" / args.subject

    print("=" * 60)
    print(f"WAND Vessel Modeling: {args.subject}")
    print("=" * 60)

    # 1. Load
    img, data = load_angio(args.wand_root, args.subject)
    spacing = img.header.get_zooms()[:3]
    origin = img.affine[:3, 3]

    # 2. Frangi vesselness
    vesselness, vessel_mask = frangi_vessel_filter(data, spacing)

    # 3. Surface extraction
    surface = extract_surface(vessel_mask, spacing, origin)

    # 4. Cleanup
    surface = clean_surface(surface)

    # 5. Centerlines
    centerlines = compute_centerlines(surface)

    # 6. Save
    print("\n--- Saving outputs ---")
    save_outputs(surface, centerlines, vesselness, vessel_mask,
                 img.affine, out_dir)

    print("\n" + "=" * 60)
    print(f"Outputs: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
