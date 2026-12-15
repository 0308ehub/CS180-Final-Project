"""Translate compound camera-trap labels for display, retaining raw labels in the traces."""
NAMES = {
    "gazellegrants": "Grant’s gazelle",
    "gazellethomsons": "Thomson’s gazelle",
    "hyenaspotted": "Spotted hyena",
    "lionfemale": "Lioness",
    "lionmale": "Male lion",
    "guineafowl": "Guinea fowl",
    "secretarybird": "Secretary bird",
    "bunny3": "Rabbit",
}


def species_name(label):
    return " / ".join(NAMES.get(name, name.replace("_", " ").title()) for name in str(label).split("|"))
