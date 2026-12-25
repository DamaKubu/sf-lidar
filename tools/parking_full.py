import sys
import legal_pass
import parking_room
legal_pass.PARK_CURB_GAP_M = 1.5
legal_pass.CAR_MIN_WIDTH_M = 0.9
for name, window in (("brake_lights", (0.0, 230.0)), ("embarcadero", (0.0, 186.0)), ("chinatown", (0.0, 308.0))):
    parking_room.STILL_WINDOWS[name] = window
    parking_room.measure(name, "_full", False, "legal_pass")
