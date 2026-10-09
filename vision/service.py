"""Application-facing service for interchangeable visual recognition."""

from vision.recognition import ObjectRecognitionModule, VisionFrame


class VisionService:
    def __init__(self, recognizer: ObjectRecognitionModule) -> None:
        if not isinstance(recognizer, ObjectRecognitionModule):
            raise TypeError("recognizer must be an ObjectRecognitionModule")
        self.recognizer = recognizer

    def observe(
        self,
        frame: VisionFrame,
        *,
        candidate_labels=(),
        require_all=False,
        held_label=None,
    ):
        return self.recognizer.recognize(
            frame,
            candidate_labels=candidate_labels,
            require_all=require_all,
            held_label=held_label,
        )
