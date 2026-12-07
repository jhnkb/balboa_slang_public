import numpy as np
import trimesh
import time

def calculate_plane(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    e1 = p1-p0
    e2 = p2-p0

    cross_product = np.cross(e1,e2)
    magnitude = np.linalg.norm(cross_product)

    if magnitude != 0:
        normalized = cross_product / magnitude
    else: 
        return np.zeros(4)

    d = np.dot(-normalized, p0)

    return np.append(normalized, d)

def calculate_face_quadric(p: np.ndarray):
    # K_p: this is the squared distance error rel to one's triangle plane
    return np.outer(p,p)

def calculate_vertex_quadrics(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertex_quadrics = np.zeros((len(vertices),4,4))

    for triangle in faces:
        index1 = triangle[0]
        index2 = triangle[1]
        index3 = triangle[2]

        v1 = vertices[index1]
        v2 = vertices[index2]
        v3 = vertices[index3]

        plane = calculate_plane(v1,v2,v3)
        quadric = calculate_face_quadric(plane)

        vertex_quadrics[index1] += quadric
        vertex_quadrics[index2] += quadric
        vertex_quadrics[index3] += quadric

    # vertex can belong to multiple triangles
    # represents the combined squared distance error rel to all triangles planes
    # the vertex is a part of
    return vertex_quadrics

def get_unique_edges (faces: np.ndarray) -> set[tuple[int, int]]:

    unique_edges = set()

    for triangle in faces:
        index1 = triangle[0]
        index2 = triangle[1]
        index3 = triangle[2]

        e1 = (min(index1, index2), max(index1, index2))
        e2 = (min(index1, index3), max(index1, index3))
        e3 = (min(index2, index3), max(index2, index3))

        unique_edges.add(e1)
        unique_edges.add(e2)
        unique_edges.add(e3)

    return unique_edges

def calculate_collapse_cost (v1: np.ndarray, v2: np.ndarray, Q1: np.ndarray, Q2: np.ndarray) -> tuple[float, np.ndarray]:
    smallest_error = float('inf')
    combined_quadrics = Q1 + Q2
    midpoint = (v1 + v2) / 2

    candidates = [v1, v2, midpoint]
    best_candidate = np.zeros(3)

    for candidate in candidates:
        v = np.append(candidate, 1)

        error = np.transpose(v) @ combined_quadrics @ v

        if error < smallest_error:
            smallest_error = error
            best_candidate = candidate

    return smallest_error, best_candidate

def find_cheapest_edge (vertices: np.ndarray, 
                        vertex_quadrics: np.ndarray, 
                        unique_edges: set[tuple[int,int]]) -> tuple[tuple[int, int], float, np.ndarray]:

    smallest_cost = float('inf')
    best_positions = 0,0
    best_replacement = np.zeros(3)

    for edge in unique_edges:
        vertex_index1 = edge[0]
        vertex_index2 = edge[1]

        v1 = vertices[vertex_index1]
        v2 = vertices[vertex_index2]

        q1 = vertex_quadrics[vertex_index1]
        q2 = vertex_quadrics[vertex_index2]

        cost, replacement = calculate_collapse_cost(v1,v2, q1, q2)

        if cost < smallest_cost:
            smallest_cost = cost
            best_positions = vertex_index1, vertex_index2
            best_replacement = replacement

    return best_positions, smallest_cost, best_replacement

def collapse_edge(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_quadrics: np.ndarray,
    edge: tuple[int, int],
    replacement: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_index1 = edge[0]
    edge_index2 = edge[1]

    Q1 = vertex_quadrics[edge_index1]
    Q2 = vertex_quadrics[edge_index2]

    vertices[edge_index1] = replacement

    combined_Q = Q1 + Q2
    vertex_quadrics[edge_index1] = combined_Q

    faces[faces == edge_index2] = edge_index1

    valid_faces = list()

    for face in faces:
        i1 = face[0]
        i2 = face[1]
        i3 = face[2]
        if i1 != i2 and i1 != i3 and i3 != i2:
            valid_faces.append(face)

    faces = np.array(valid_faces, dtype=faces.dtype).reshape(-1, 3)

    return vertices, faces, vertex_quadrics

def simplify_mesh(
        vertices: np.ndarray, 
        faces: np.ndarray, 
        target_faces: int
    ) -> tuple[np.ndarray, np.ndarray]:

    vertex_quadrics = calculate_vertex_quadrics(vertices, faces)
    num_faces = len(faces)

    while num_faces > target_faces:

        # get unique edges
        unique_edges = get_unique_edges(faces)

        # find cheapest edge
        # tuple[tuple[int, int], float, np.ndarray]
        edges, cost, replacement = find_cheapest_edge(vertices,vertex_quadrics,unique_edges)

        # collapse cheapest edge
        vertices, faces, vertex_quadrics = collapse_edge(vertices, faces, vertex_quadrics, edges, replacement)

        num_faces = len(faces)

    return vertices, faces

mesh = trimesh.load_mesh("final_project/assets/Leaves_1.ply", process=False)

vertices = mesh.vertices.copy()
faces = mesh.faces.copy()

print("Original vertices:", len(vertices))
print("Original faces:", len(faces))

target_faces = int(len(faces) * 0.25)

start = time.perf_counter()

new_vertices, new_faces = simplify_mesh(vertices, faces, target_faces)

end = time.perf_counter()

print(f"Simplification time: {end - start:.2f} seconds")

print("Simplified vertices:", len(new_vertices))
print("Simplified faces:", len(new_faces))

simplified_mesh = trimesh.Trimesh(
    vertices=new_vertices,
    faces=new_faces,
    process=False
)

simplified_mesh.remove_unreferenced_vertices()

print("Final vertices:", len(simplified_mesh.vertices))
print("Final faces:", len(simplified_mesh.faces))

simplified_mesh.export("final_project/assets/Leaves_1_low.ply")
