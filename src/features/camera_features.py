"""camera_obs -> 1-minute camera features."""

import pandas as pd

from .common import per_minute

EMOTIONS = ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def camera_features(conn, session):
    minutes = session.minutes
    df = pd.read_sql(
        f"SELECT elapsed_s AS e, face_present, face_w, face_h, frame_w, frame_h, emotion_model,"
        f" {', '.join(EMOTIONS)} FROM camera_obs WHERE session_id = ? AND face_present IS NOT NULL",
        conn, params=(session.id,))  # rows without a usable analysis are left out
    df["minute"] = session.minute_of(df["e"])
    face = df["face_present"] == 1
    df["area"] = (df["face_w"] * df["face_h"] / (df["frame_w"] * df["frame_h"])).where(face)
    hsemotion = df["emotion_model"].fillna("").str.startswith("hsemotion")
    for name in EMOTIONS:
        # No face -> 0; rows from the earlier DeepFace model -> unknown. Those old rows hold
        # numpy float32 bytes (BLOB) instead of numbers, so coerce rather than cast.
        values = pd.to_numeric(df[name], errors="coerce")
        df[f"emo_{name}"] = values.where(face, 0.0).where(hsemotion)

    groups = df.groupby("minute")
    out = pd.DataFrame(index=minutes)
    out["cam_obs"] = per_minute(groups.size(), minutes, 0).astype(int)
    out["cam_face_present"] = per_minute(groups["face_present"].mean(), minutes)
    out["cam_face_area"] = per_minute(groups["area"].mean(), minutes)
    for name in EMOTIONS:
        out[f"emo_{name}"] = per_minute(groups[f"emo_{name}"].mean(), minutes)
    return out
