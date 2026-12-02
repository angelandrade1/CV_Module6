# Data

## The two videos (not in the repository)

The Part A scripts read the two original recordings from `data/videos/`. They are not committed because
`IMG_0468.mov` is larger than GitHub's 100 MiB file limit, and they are not available for download. The outputs
of the steps that read them are committed in `output/`.

| File | Video | Length | Size |
|---|---|---|---|
| `IMG_0468.mov` | Video 1, stationary camera | 69.6 s, 2087 frames | 134 MB |
| `IMG_0470.mov` | Video 2, moving camera | 52.8 s, 1584 frames | 102 MB |

iPhone 17 Pro main camera, 1920 x 1080 H.264, 30 fps, SDR.

`validate.py` (from the committed outputs), Part B (`partB/sfm.py`, `partB/figures.py`) and
`lk_track.py --image1/--image2` do not need the videos.

## Files

- `recordings.json`: everything noted while recording: segment times, measured distances, the person's height,
  the checkerboard (9 x 6 inner corners, 25 mm squares)
- `parallax_rois.json`: which object in Video 2 at t = 34 s is at which measured depth (boxes marked by eye)
- `references.json`: every source cited in the report, with links and what each is used for (`validate.py`
  copies it into `summary.json`)
- `partB/images/`: the four Part B photos, unchanged, renamed `<view>_<original name>.jpg` (2576 x 1932)
- `partB/views.json`: where each photo was taken (tape measure), the box's size, the panel's corners marked by eye
- `partB/photo_calibration.json`: the photo-mode intrinsics from the Module 2 calibration (also used by
  `calibrate_video.py`, for comparison only)
