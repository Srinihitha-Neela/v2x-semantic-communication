"""
Poster Step 2:
Object Tracking using ByteTrack + per-track short-gap interpolation.
"""

import logging

import numpy as np
import pandas as pd
import supervision as sv

import config as C


LOG = logging.getLogger(__name__)


# ============================================================
# BYTE TRACK INITIALIZATION
# ============================================================

def _make_tracker():
    """
    Create a ByteTrack tracker.

    Compatible with supervision 0.22.x.
    """

    return sv.ByteTrack(
        track_activation_threshold=C.TRACK_THRESH,
        lost_track_buffer=C.TRACK_BUFFER,
        minimum_matching_threshold=C.MATCH_THRESH,
        frame_rate=int(C.PROCESS_FPS),
    )


# ============================================================
# SHORT GAP INTERPOLATION
# ============================================================

def _interpolate_short_gaps(df):
    """
    Interpolate short missing-frame gaps independently
    for each ByteTrack track.

    Example:

        frame:     1  2  3  4  5  6
        track 7:   X  X  -  -  X  X

    If MAX_INTERP_GAP >= 2, frames 3 and 4 are interpolated.

    Important:
    - Tracks are processed independently.
    - Only INTERNAL gaps are interpolated.
    - Leading/trailing gaps are never created.
    - Gaps longer than MAX_INTERP_GAP are left untouched.
    """

    if df.empty:
        return df

    result = []

    # --------------------------------------------------------
    # Process every object track independently
    # --------------------------------------------------------

    for track_id, g in df.groupby("track_id"):

        g = (
            g.sort_values("frame_idx")
            .drop_duplicates(subset=["frame_idx"], keep="first")
            .copy()
        )

        start_frame = int(g["frame_idx"].min())
        end_frame = int(g["frame_idx"].max())

        # Complete frame sequence for this track
        full_frames = pd.DataFrame(
            {
                "frame_idx": np.arange(
                    start_frame,
                    end_frame + 1,
                    dtype=int,
                )
            }
        )

        # Missing rows now represent frames where the object
        # was temporarily not associated/detected.
        x = full_frames.merge(
            g,
            on="frame_idx",
            how="left",
            sort=True,
        )

        missing = x["track_id"].isna().to_numpy()

        fill_mask = np.zeros(
            len(x),
            dtype=bool,
        )

        # ----------------------------------------------------
        # Locate consecutive missing-frame runs
        # ----------------------------------------------------

        i = 0

        while i < len(x):

            if not missing[i]:
                i += 1
                continue

            gap_start = i

            while i < len(x) and missing[i]:
                i += 1

            gap_end = i

            gap_length = gap_end - gap_start

            # Gap must have a valid observation on BOTH sides.
            has_left_observation = gap_start > 0
            has_right_observation = gap_end < len(x)

            if (
                has_left_observation
                and has_right_observation
                and gap_length <= C.MAX_INTERP_GAP
            ):
                fill_mask[gap_start:gap_end] = True

        # ----------------------------------------------------
        # Interpolate continuous/numeric values
        # ----------------------------------------------------

        numeric_cols = [
            "timestamp",
            "x1",
            "y1",
            "x2",
            "y2",
            "confidence",
            "frame_w",
            "frame_h",
        ]

        numeric_cols = [
            col
            for col in numeric_cols
            if col in x.columns
        ]

        if numeric_cols:

            interpolated = x[numeric_cols].interpolate(
                method="linear",
                limit_area="inside",
            )

            x.loc[
                fill_mask,
                numeric_cols,
            ] = interpolated.loc[
                fill_mask,
                numeric_cols,
            ]

        # ----------------------------------------------------
        # Propagate identity/categorical information
        # ----------------------------------------------------

        categorical_cols = [
            "video_id",
            "track_id",
            "class_name",
        ]

        for col in categorical_cols:

            if col not in x.columns:
                continue

            propagated = (
                x[col]
                .ffill()
                .bfill()
            )

            x.loc[
                fill_mask,
                col,
            ] = propagated.loc[
                fill_mask
            ]

        # ----------------------------------------------------
        # Keep:
        #   1. original observations
        #   2. approved interpolated observations
        #
        # Drop long gaps.
        # ----------------------------------------------------

        x = x[
            (~missing) | fill_mask
        ].copy()

        # Restore appropriate data types
        if "track_id" in x.columns:
            x["track_id"] = (
                x["track_id"]
                .round()
                .astype(int)
            )

        if "frame_idx" in x.columns:
            x["frame_idx"] = (
                x["frame_idx"]
                .astype(int)
            )

        if "frame_w" in x.columns:
            x["frame_w"] = (
                x["frame_w"]
                .round()
                .astype(int)
            )

        if "frame_h" in x.columns:
            x["frame_h"] = (
                x["frame_h"]
                .round()
                .astype(int)
            )

        result.append(x)

    # --------------------------------------------------------
    # Combine all tracks
    # --------------------------------------------------------

    if not result:
        return df.iloc[0:0].copy()

    output = pd.concat(
        result,
        ignore_index=True,
    )

    output = (
        output
        .sort_values(
            ["frame_idx", "track_id"]
        )
        .reset_index(drop=True)
    )

    return output


# ============================================================
# TRACK ONE VIDEO
# ============================================================

def track_video(row, force=False):
    """
    Run ByteTrack on cached YOLO detections for one video.

    Input:
        cache/detections/{video_id}.parquet

    Output:
        cache/tracks/{video_id}.parquet
    """

    vid = str(row.video_id).zfill(5)

    output_path = (
        C.CACHE_DIR
        / "tracks"
        / f"{vid}.parquet"
    )

    # --------------------------------------------------------
    # Use cached result unless force=True
    # --------------------------------------------------------

    if output_path.exists() and not force:
        return output_path

    detection_path = (
        C.CACHE_DIR
        / "detections"
        / f"{vid}.parquet"
    )

    if not detection_path.exists():
        raise FileNotFoundError(
            f"Detection cache not found for video {vid}: "
            f"{detection_path}"
        )

    detections_df = pd.read_parquet(
        detection_path
    )

    # --------------------------------------------------------
    # No YOLO detections
    # --------------------------------------------------------

    if detections_df.empty:

        empty = detections_df.copy()

        empty["track_id"] = pd.Series(
            dtype="int64"
        )

        empty.to_parquet(
            output_path,
            index=False,
        )

        LOG.warning(
            "No detections available for video %s",
            vid,
        )

        return output_path

    # --------------------------------------------------------
    # Initialize ByteTrack
    # --------------------------------------------------------

    tracker = _make_tracker()

    records = []

    # ByteTrack requires integer class IDs.
    class_to_id = {
        name: i
        for i, name in enumerate(
            sorted(C.KEEP_CLASSES)
        )
    }

    # --------------------------------------------------------
    # Determine frame range directly from detections.
    #
    # This is safer than estimating the number of frames
    # using the video window duration.
    # --------------------------------------------------------

    max_frame = int(
        detections_df["frame_idx"].max()
    )

    # --------------------------------------------------------
    # Process sampled frames in temporal order
    # --------------------------------------------------------

    for frame_idx in range(max_frame + 1):

        frame_detections = detections_df[
            detections_df["frame_idx"]
            == frame_idx
        ]

        # ----------------------------------------------------
        # Convert pandas detections -> supervision Detections
        # ----------------------------------------------------

        if not frame_detections.empty:

            xyxy = frame_detections[
                ["x1", "y1", "x2", "y2"]
            ].to_numpy(dtype=float)

            confidence = frame_detections[
                "confidence"
            ].to_numpy(dtype=float)

            class_id = np.array(
                [
                    class_to_id[name]
                    for name
                    in frame_detections["class_name"]
                ],
                dtype=int,
            )

            detections = sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id,
            )

        else:

            detections = sv.Detections.empty()

        # ----------------------------------------------------
        # ByteTrack update
        # ----------------------------------------------------

        tracked = tracker.update_with_detections(
            detections
        )

        if len(tracked) == 0:
            continue

        # ----------------------------------------------------
        # Record tracked objects
        #
        # ByteTrack returns tracker IDs. We associate each
        # returned box with its closest source detection.
        # ----------------------------------------------------

        if frame_detections.empty:
            continue

        source_boxes = frame_detections[
            ["x1", "y1", "x2", "y2"]
        ].to_numpy(dtype=float)

        for j, tracked_box in enumerate(
            tracked.xyxy
        ):

            if (
                tracked.tracker_id is None
                or tracked.tracker_id[j] is None
            ):
                continue

            track_id = int(
                tracked.tracker_id[j]
            )

            # Find closest YOLO source box.
            distances = np.linalg.norm(
                source_boxes - tracked_box,
                axis=1,
            )

            source_index = int(
                np.argmin(distances)
            )

            source_row = (
                frame_detections.iloc[
                    source_index
                ]
            )

            records.append(
                {
                    "video_id": vid,
                    "frame_idx": int(frame_idx),
                    "timestamp": float(
                        source_row["timestamp"]
                    ),
                    "track_id": track_id,
                    "class_name": str(
                        source_row["class_name"]
                    ),
                    "confidence": float(
                        source_row["confidence"]
                    ),
                    "x1": float(
                        tracked_box[0]
                    ),
                    "y1": float(
                        tracked_box[1]
                    ),
                    "x2": float(
                        tracked_box[2]
                    ),
                    "y2": float(
                        tracked_box[3]
                    ),
                    "frame_w": int(
                        source_row["frame_w"]
                    ),
                    "frame_h": int(
                        source_row["frame_h"]
                    ),
                }
            )

    # --------------------------------------------------------
    # Convert tracking results to DataFrame
    # --------------------------------------------------------

    tracks_df = pd.DataFrame(
        records
    )

    if tracks_df.empty:

        # Maintain a predictable schema.
        tracks_df = pd.DataFrame(
            columns=[
                "video_id",
                "frame_idx",
                "timestamp",
                "track_id",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "frame_w",
                "frame_h",
            ]
        )

        tracks_df.to_parquet(
            output_path,
            index=False,
        )

        LOG.warning(
            "ByteTrack produced no tracks for video %s",
            vid,
        )

        return output_path

    # --------------------------------------------------------
    # Fill short tracking gaps independently for each ID
    # --------------------------------------------------------

    tracks_df = _interpolate_short_gaps(
        tracks_df
    )

    # --------------------------------------------------------
    # Remove extremely short tracks
    # --------------------------------------------------------

    if not tracks_df.empty:

        track_counts = (
            tracks_df
            .groupby("track_id")
            .size()
        )

        valid_track_ids = (
            track_counts[
                track_counts
                >= C.MIN_TRACK_LEN
            ]
            .index
        )

        tracks_df = tracks_df[
            tracks_df["track_id"].isin(
                valid_track_ids
            )
        ].copy()

    # --------------------------------------------------------
    # Final ordering
    # --------------------------------------------------------

    if not tracks_df.empty:

        tracks_df = (
            tracks_df
            .sort_values(
                ["frame_idx", "track_id"]
            )
            .reset_index(drop=True)
        )

    # --------------------------------------------------------
    # Save cache
    # --------------------------------------------------------

    tracks_df.to_parquet(
        output_path,
        index=False,
    )

    LOG.info(
        "Tracked video %s: %d rows, %d tracks",
        vid,
        len(tracks_df),
        (
            tracks_df["track_id"].nunique()
            if not tracks_df.empty
            else 0
        ),
    )

    return output_path