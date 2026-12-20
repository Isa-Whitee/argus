"""sorts open-vocab labels into places, surfaces and objects so the hud doesn't get buried in boxes.

lists are hand picked. anything not listed is an object.
"""

PLACES = {
    # outdoor
    "driveway", "parking lot", "parking garage", "garage", "road", "highway", "city street",
    "shopping street", "pedestrian street", "intersection", "crosswalk", "alley", "gas station",
    "bridge", "tunnel", "street corner", "residential area", "neighborhood", "suburb", "downtown",
    "city", "town", "village", "countryside", "farm", "field", "park", "playground", "garden",
    "backyard", "yard", "porch", "patio", "beach", "forest", "mountain", "lake", "river",
    "campus", "stadium", "airport", "train station", "bus stop", "construction site",
    "storefront", "shopping mall", "supermarket", "restaurant", "fast food", "cafe", "coffee shop",
    "drive thru", "car dealership", "car wash", "city nightview",
    # indoor
    "kitchen", "bedroom", "living room", "bathroom", "dining room", "office", "classroom",
    "library", "hallway", "corridor", "dorm room", "studio", "laboratory", "gym", "lobby",
    "staircase", "basement", "attic", "closet", "laundry room", "home office", "indoor",
}

SURFACES = {
    "wall", "floor", "ceiling", "room", "sky", "cloud", "ground", "grass", "lawn", "dirt",
    "pavement", "asphalt", "concrete", "sidewalk", "carpet", "rug", "tile", "wood floor",
    "night", "darkness", "light", "sunlight", "shadow", "fog", "rain", "snow", "water",
    "building", "house", "facade", "skyline", "tree line", "plant", "vegetation", "background",
}

# anything bigger than this much of the frame is scenery
SCENERY_AREA_FRAC = 0.45


def role_of(label: str, area_frac: float) -> str:
    if label in PLACES:
        return "place"
    if label in SURFACES or area_frac >= SCENERY_AREA_FRAC:
        return "surface"
    return "object"


# words about who someone is (gender, age, job). argus doesn't guess that, so they all become "person"
PERSON_DESCRIPTORS = {
    "man", "woman", "boy", "girl", "child", "kid", "baby", "toddler", "teenager", "adult",
    "elderly", "old man", "old woman", "young man", "young woman", "gentleman", "lady",
    "guy", "male", "female", "mother", "father", "family", "couple", "bride", "groom",
    "actor", "actress", "tv actor", "model", "student", "worker", "businessman",
    "businesswoman", "police", "policeman", "soldier", "athlete", "player", "singer",
    "dancer", "doctor", "nurse", "chef", "customer", "pedestrian", "tourist", "crowd",
}


def normalize_label(label: str) -> str:
    return "person" if label in PERSON_DESCRIPTORS else label
