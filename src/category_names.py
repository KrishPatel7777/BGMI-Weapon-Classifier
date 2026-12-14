CATEGORIES = [
    "AR",
    "DMR",
    "LMG",
    "Melee",
    "Others",
    "Pistols",
    "SG",
    "SMG",
    "SR",
    "Throwables"
]

NUM_CATEGORIES = len(CATEGORIES)


def class_to_category(class_id):
    if 0 <= class_id <= 12:
        return 0       # AR

    if 13 <= class_id <= 19:
        return 1       # DMR

    if 20 <= class_id <= 22:
        return 2       # LMG

    if 23 <= class_id <= 27:
        return 3       # Melee

    if 28 <= class_id <= 31:
        return 4       # Others

    if 32 <= class_id <= 38:
        return 5       # Pistols

    if 39 <= class_id <= 45:
        return 6       # SG

    if 46 <= class_id <= 53:
        return 7       # SMG

    if 54 <= class_id <= 60:
        return 8       # SR

    if 61 <= class_id <= 65:
        return 9       # Throwables

    raise ValueError(f"Invalid class ID: {class_id}")