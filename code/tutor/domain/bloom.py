"""The ordered Bloom levels used by a student's progress overlay."""

from enum import StrEnum


class BloomLevel(StrEnum):
    """Lowest first; colouring relies on this order to find the highest assessed level."""

    NHAN_BIET = "nhan_biet"
    THONG_HIEU = "thong_hieu"
    VAN_DUNG = "van_dung"
    VAN_DUNG_CAO = "van_dung_cao"

    @property
    def label(self) -> str:
        """The name students see."""

        return _LABELS[self]

    @classmethod
    def from_label(cls, label: str) -> "BloomLevel":
        return next(level for level, name in _LABELS.items() if name == label)


_LABELS = {
    BloomLevel.NHAN_BIET: "Nhận biết",
    BloomLevel.THONG_HIEU: "Thông hiểu",
    BloomLevel.VAN_DUNG: "Vận dụng",
    BloomLevel.VAN_DUNG_CAO: "Vận dụng cao",
}


__all__ = ["BloomLevel"]
