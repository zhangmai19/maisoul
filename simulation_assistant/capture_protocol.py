"""Frame prefix shared by the capture, overlay, and vision processes."""

from struct import Struct

# PNG byte length, capture time in nanoseconds, and source window handle.
HEADER = Struct("<IQQ")
