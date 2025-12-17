import numpy as np
from skimage.transform import warp, SimilarityTransform
from insightface.app import FaceAnalysis

# Cached InsightFace detector (created once)
_face_app = None

def _get_app(det_size=(640, 640)):
    """
    Returns a global singleton of the InsightFace face detector.
    """
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(name="buffalo_l")
        _face_app.prepare(ctx_id=0, det_size=det_size)
    return _face_app


def get_face_landmarks(image: np.ndarray):
    """
    Returns a list of 5-point face landmarks (InsightFace landmark format).
    Output format matches the expected dlib-replacement structure:

        [
          [x_left_eye, y_left_eye],
          [x_right_eye, y_right_eye],
          [x_nose, y_nose],
          [x_left_mouth, y_left_mouth],
          [x_right_mouth, y_right_mouth]
        ]
    """
    app = _get_app()
    faces = app.get(image)

    results = []
    for face in faces:
        # InsightFace landmark_5 is (5,2) float32 array in correct order
        lm5 = face.landmark_5.astype(np.float32)
        results.append(lm5)

    return results


def _standard_face_pts():
    """
    Returns the canonical 5-point face template used by the original BOPBTL code.
    The original code normalizes by /256 and shifts by -1.0 into [-1,1] space.
    """
    pts = (
        np.array([
            196.0, 226.0,
            316.0, 226.0,
            256.0, 286.0,
            220.0, 360.4,
            292.0, 360.4
        ], np.float32) / 256.0 - 1.0
    )
    return pts.reshape(5, 2)


def get_transformation_matrix(image, landmark, side_length, target_face_scale=1.3):
    """
    Replaces compute_transformation_matrix() from the dlib version.
    Computes a similarity transform that maps 5-point landmarks to the
    standard canonical template scaled to face_size.
    """
    std_pts = _standard_face_pts()  # in [-1, 1]
    target_pts = (std_pts * target_face_scale + 1) / 2 * side_length

    affine = SimilarityTransform()
    # Estimate transform from landmark → canonical
    affine.estimate(target_pts, landmark)
    return affine


def get_aligned_faces(landmarks_list, image: np.ndarray, side_length: int):
    """
    Performs the same aligned face cropping used in the dlib pipeline.
    Returns a list of (side_length x side_length x 3) aligned faces.
    """
    aligned = []
    for landmark in landmarks_list:
        affine = get_transformation_matrix(
            image, landmark.copy(),
            side_length, target_face_scale=1.3
        )

        face = warp(
            image,
            affine,
            output_shape=(side_length, side_length, 3),
            preserve_range=True,
        )
        aligned.append(face)

    return aligned
