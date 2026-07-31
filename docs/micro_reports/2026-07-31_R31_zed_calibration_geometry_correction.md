# R31 Micro Report: ZED Calibration Geometry Correction

Date: 2026-07-31  
Status: manually approved, frozen, and used by the July 29 evaluation replay  
Scope: calibration geometry only; recognition results are reported separately

## What was done

The July 29 ZED annotation was converted from an ideal four-sided target into
two complementary geometric representations:

- a four-point planar reference for the homography and millimetre coordinate system;
- a six-vertex observed board-boundary polygon for actual inside/overlap/outside tests.

The front-left fixed blue fixture was also changed from a convex hull to a
14-vertex concave polygon, preserving usable board space beside its clip.

## Why it matters

The physical baseplate has rounded corners. Treating it only as a quadrilateral
can shift the boundary near BL and BR. A convex fixture exclusion can also
remove valid blue-board pixels. These errors are especially important for
small boundary overlaps, where a few pixels may change the class.

## How it was done

1. The yellow board stroke was joined across tiny gaps caused by the overlapping
   rear-fixture annotation.
2. The complete user-drawn contour was simplified without forcing it into four
   vertices.
3. Concavity was retained for fixture polygons instead of applying a convex hull.
4. Method B and the July 29 replay adapter were extended to accept the exact
   board-boundary polygon while retaining the four-point homography.
5. After the final enlarged-overlay review, the TL boundary was moved 6 pixels
   forward so that it sits just in front of, rather than on top of, the rear
   fixed-fixture annotation.

## Verification result

- Python syntax checks: PASS.
- Exact board boundary: 6 vertices.
- Front-left fixture exclusion: 14 vertices.
- Exact boundary versus ideal quadrilateral: 10,845 pixels differ.
- Valid concave space preserved versus the previous convex hull: 6,524 pixels.
- Legacy four-point default behaviour: PASS.
- Final TL forward correction: 6 pixels.
- Formal calibration approval: PASS (`manually_approved_after_overlay_review`).
- Frozen configuration SHA-256:
  `73df4d9f7f55490cb6e8815de5f3949003800f7aae5497b22cbc9100348b5f99`.
- Frozen configuration:
  `./config\lab_2026_07_29_zed_setup_calibration.json`.

## Meaning of the result

This is a calibration-input correction, not evidence that LEGO recognition
accuracy improved. It removes a known source of boundary-label error before
formal evaluation, so later metric changes can be attributed more honestly.

## Next step

The approved geometry has been frozen. Prediction-blind ground-truth validation
and the Method A/B replay were subsequently completed; their results are kept in
separate reports so that calibration evidence is not confused with recognition
accuracy.

## Knowledge to learn

- **Homography**: maps the camera image to planar board coordinates.
- **Polygon containment**: tests whether a footprint lies inside an observed region.
- **Convex hull vs. concave polygon**: a convex hull fills inward notches and can
  over-exclude valid space.
- **Regression test**: verifies that a correction works without breaking the old
  default behaviour.
