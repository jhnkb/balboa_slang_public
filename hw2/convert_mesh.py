import trimesh
import numpy as np
import json

scene = trimesh.load_scene("assets/strawberry_cat._low_poly/scene.gltf")

meshes = list()

for name, mesh in scene.geometry.items():
     if (mesh.visual.material.name == "Material.002"):
          meshes.append(mesh)

combined = trimesh.util.concatenate(meshes)

combined.visual.uv[:, 1] = 1 - combined.visual.uv[:, 1]
     
mesh_data = {}

mesh_data["vertices"] = combined.vertices.tolist()
mesh_data["faces"] = combined.faces.tolist()
mesh_data["vertex_normals"] = combined.vertex_normals.tolist()
mesh_data["vertex_uvs"] = combined.visual.uv.tolist()
mesh_data["vertex_colors"] = np.ones_like(combined.vertices).tolist()


with open("scenes/hw2/strawberry_cat.json", "w") as f:
    json.dump(mesh_data, f)