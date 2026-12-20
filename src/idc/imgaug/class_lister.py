from typing import List, Dict


def list_classes() -> Dict[str, List[str]]:
    return {
        "seppl.io.Reader": [
            "idc.imgaug.reader",
        ],
        "seppl.io.Filter": [
            "idc.imgaug.filter",
        ],
    }
