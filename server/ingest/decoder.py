import av

from lib.contracts import Frame, FrameMessage


def is_keyframe(payload: bytes) -> bool:
    """True if the H.264 access unit holds an IDR slice (NAL type 5) or SPS (type 7)."""
    i = payload.find(b"\x00\x00\x01")
    while i != -1 and i + 3 < len(payload):
        if payload[i + 3] & 0x1F in (5, 7):
            return True
        i = payload.find(b"\x00\x00\x01", i + 3)
    return False


class Decoder:
    """One camera's H.264 decoder. Waits for a keyframe at the start and after every gap:
    a P-frame that refers to a lost frame decodes into a corrupted image."""

    def __init__(self):
        self.codec = av.CodecContext.create("h264", "r")
        self.headers = {}  # frame_number -> header; the decoder hands pts back on its frame
        self.waiting = True
        self.skipped = 0

    def wait_for_keyframe(self):
        self.waiting = True

    def decode(self, message: FrameMessage) -> list[Frame]:
        if self.waiting and not is_keyframe(message.payload):
            self.skipped += 1
            return []
        self.waiting = False
        packet = av.Packet(message.payload)
        packet.pts = message.header.frame_number
        self.headers[message.header.frame_number] = message.header
        try:
            return self._frames(self.codec.decode(packet))
        except av.error.InvalidDataError:
            self.skipped += 1
            self.headers.pop(message.header.frame_number, None)
            self.wait_for_keyframe()
            return []

    def flush(self) -> list[Frame]:
        return self._frames(self.codec.decode(None))

    def _frames(self, decoded) -> list[Frame]:
        frames = []
        for f in decoded:
            header = self.headers.pop(f.pts, None)
            if header is not None:  # no header means we can't time the frame: drop it
                # The Pi encodes Rec.709 but the stream doesn't say so, and the decoder would assume
                # BT.601: colours (the ball's yellow too) would come out slightly green.
                image = f.reformat(format="bgr24", src_colorspace="ITU709", dst_colorspace="ITU709")
                frames.append(Frame(header=header, image=image.to_ndarray()))
        return frames
