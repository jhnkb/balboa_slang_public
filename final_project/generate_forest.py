import json
import random

random.seed(42)

NUM_TREES = 800
NUM_CLOUDS = 15
NUM_STONES = 400
NUM_GRASS = 500
CLEARING_X = 0
CLEARING_Z = 0
CLEARING_RADIUS = 13.0

colors = [
    [0.949, 0.655, 0.710],  # Cherry blossom
    [0.871, 0.510, 0.612],  # Strawberry pink
    [0.780, 0.490, 0.569],  # Dusty rose
    [0.957, 0.722, 0.643],  # Peach
    [0.710, 0.588, 0.788],  # Lavender
    [0.835, 0.722, 0.910],  # Lilac
    [0.910, 0.741, 0.408],  # Honey gold
    [0.914, 0.627, 0.392],  # Apricot
    [0.831, 0.482, 0.286],  # Burnt orange
    [0.706, 0.812, 0.522],  # Pistachio
    [0.549, 0.749, 0.439],  # Meadow green
    [0.639, 0.694, 0.541],  # Sage green
    [0.388, 0.608, 0.408],  # Fern green
    [0.282, 0.478, 0.349],  # Forest green
    [0.659, 0.863, 0.753],  # Mint green
    [0.569, 0.722, 0.851]   # Pastel blue
]

stone_colors = [
    [0.529,0.576,0.62], # slate gray
    [0.639,0.612,0.573], # warm gray
    [0.769,0.702,0.604], # sandstone
    [0.549,0.604,0.486], # moss gray
    [0.384,0.42,0.459], # dark gray

]

grass_colors = [
    [0.314, 0.486, 0.231],  # Dark green
    [0.396, 0.612, 0.271],  # Meadow green
    [0.635, 0.722, 0.365],  # Yellow green
    [0.243, 0.412, 0.220],  # Forest green
    [0.463, 0.580, 0.294],  # Olive green
    [0.710, 0.796, 0.463]   # Spring green
]

with open("final_project/scenes/strawberry_world.json", "r") as f:
    scene = json.load(f)

scene["camera"]["resolution"] = [1920, 1080]

for obj in scene["objects"]:

    if "Terrain_" in obj["filename"]:
        obj["transform"] = [
            {"scale": [5, 0.01, 8]}
        ]

    elif "Cloud_" in obj["filename"]:
        for transform in obj["transform"]:
            if "translate" in transform:
                transform["translate"][1] += 5.0

# Remove existing trees and clouds
scene["objects"] = [
    obj for obj in scene["objects"]
    if "Leaves_" not in obj["filename"]
    and "Trunk_" not in obj["filename"]
    and "Cloud_" not in obj["filename"]
    and "Stone_" not in obj["filename"]
    and "Grass_" not in obj["filename"] 
]

MIN_DISTANCE = 4.0
positions = []

for i in range(NUM_TREES):

    # Randomly select a tree model
    tree_type = random.randint(1, 3)

    for attempt in range(1000):
        x = random.uniform(-60, 60)
        y = 1.0
        z = random.uniform(-85, 30)

        distance_from_clearing = (
            (x - CLEARING_X)**2 +
            (z - CLEARING_Z)**2
        )**0.5

        if distance_from_clearing < CLEARING_RADIUS:
            continue

        valid_position = True

        for px, pz in positions:
            distance = ((x - px)**2 + (z - pz)**2)**0.5

            if distance < MIN_DISTANCE:
                valid_position = False
                break

        if valid_position:
            break
    else:
            continue

    positions.append((x, z))

    # Random size
    scale = random.uniform(0.7, 1.5)

    if tree_type == 2:
        y = 1.8
    else:
        y = 1.0

    # Random foliage color
    color = random.choice(colors)

    transform = [
        {"scale": [scale, scale, scale]},
        {"translate": [x, y, z]}
    ]

    # Create foliage
    leaves = {
        "filename": f"../assets/Leaves_{tree_type}.ply",
        "material": {
            "Kd": color,
            "Ks": [0, 0, 0],
            "outline_thickness": 0.03,
            "bounce_amplitude": random.uniform(0.05, 0.15),
            "bounce_frequency": random.choice([0.3, 0.4, 0.5, 0.6])
        },
        "lod_medium": f"../assets/Leaves_{tree_type}_medium.ply",
        "lod_low": f"../assets/Leaves_{tree_type}_low.ply",
        "transform": transform
    }

    # Create matching trunk
    trunk = {
        "filename": f"../assets/Trunk_{tree_type}.ply",
        "material": {
            "Kd": [0.588, 0.424, 0.314],
            "Ks": [0, 0, 0],
            "outline_thickness": 0.02
        },
        "transform": transform
    }

    scene["objects"].append(leaves)
    scene["objects"].append(trunk)

for i in range(NUM_CLOUDS):

    cloud_type = random.randint(1,2)

    x = random.uniform(-60, 60)
    y = random.uniform(12,20)
    z = random.uniform(-85,80)

    scale = random.uniform(0.5, 1.8)

    cloud = {
        "filename": f"../assets/Cloud_{cloud_type}.ply",
        "material": {
            "Kd": [0.961, 0.953, 0.933],
            "Ks": [0,0,0],
            "outline_thickness": 0.03,
            "bounce_amplitude": random.uniform(0.1,0.3),
            "bounce_frequency": random.choice([0.1, 0.2, 0.3])
        },
        "lod_medium": f"../assets/Cloud_{cloud_type}_medium.ply",
        "lod_low": f"../assets/Cloud_{cloud_type}_low.ply",
        "transform": [
            {"scale": [scale, scale, scale]},
            {"translate": [x,y,z]}
        ]
    }

    scene["objects"].append(cloud)

for i in range(NUM_STONES):

    x = random.uniform(-60, 60)
    y = 0.05
    z = random.uniform(-85,80)

    scale = random.uniform(0.2, 0.5)

    clr = random.choice(stone_colors)

    stone = {
        "filename": f"../assets/Stone_1.ply",
        "material": {
            "Kd": clr,
            "Ks": [0,0,0],
            "outline_thickness": 0.015,
        },
        "transform": [
            {"scale": [scale, scale, scale]},
            {"translate": [x,y,z]}
        ]
    }

    scene["objects"].append(stone)

for i in range(NUM_GRASS):

    x = random.uniform(-60, 60)
    y = 0.05
    z = random.uniform(-85,80)

    rotation = random.uniform(0,360)

    scale = random.uniform(0.5, 1.5)

    clr = random.choice(grass_colors)

    grass = {
        "filename": f"../assets/Grass_1.ply",
        "material": {
            "Kd": clr,
            "Ks": [0,0,0],
            "outline_thickness": 0.0,
        },
        "transform": [
            {"scale": [scale, scale, scale]},
            {"rotation": [rotation]},
            {"translate": [x,y,z]}
        ]
    }

    scene["objects"].append(grass)





# Export the new scene
with open("final_project/scenes/forest.json", "w") as f:
    json.dump(scene, f, indent=2)

print(f"Generated {NUM_TREES} trees!")
print(f"Total mesh objects: {len(scene['objects'])}")