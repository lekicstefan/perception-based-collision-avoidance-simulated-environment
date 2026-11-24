FOLDERS = ["20", "30", "40", "children", "stop"]     # the folder of the pictures of each sign, under the textures folder
NAMES = ["speed limit 20", "speed limit 30", "speed limit 40", "children on the road", "stop", "not a sign"]

BACKGROUND = len(FOLDERS)                 # the class of a crop that holds no sign
STOP = 4
TARGET_KMH = {0: 20, 1: 30, 2: 40, 3: 30}     # the speed to reach at the sign, by class; children on the road react like 30
assert len(NAMES) == BACKGROUND + 1