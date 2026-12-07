import json
import numpy as np
import math
import os
import trimesh

class TriangleMesh:
    """
        A TriangleMesh contains the following:
        vertices -> [N, 3] float numpy array
        faces -> [M, 3] int numpy array
        vertex_colors -> [N, 3] float numpy array
        vertex_normals -> [N, 3] float numpy array
        vertex_uvs -> [N, 2] float numpy array
        model_matrix -> [4, 4] numpy array
        material -> {'Kd': (float, float, float),
                      'texture': string,
                      'Ks': (float, float, float)
                      'exponent': float}
    """
    def __init__(self,
                 vertices,
                 faces,
                 vertex_colors,
                 vertex_normals,
                 vertex_uvs,
                 model_matrix,
                 transform_keyframes,
                 material):
        self.vertices = vertices
        self.faces = faces
        self.vertex_colors = vertex_colors
        self.vertex_normals = vertex_normals
        self.vertex_uvs = vertex_uvs
        self.model_matrix = model_matrix
        self.transform_keyframes = transform_keyframes
        self.material = material
        self.lod_medium: TriangleMesh | None = None
        self.lod_low: TriangleMesh | None = None

    def __repr__(self):
        return (
            f"TriangleMesh(\n"
            f"  vertices={self.vertices},\n"
            f"  faces={self.faces},\n"
            f"  vertex_colors={self.vertex_colors},\n"
            f"  vertex_normals={self.vertex_normals},\n"
            f"  vertex_uvs={self.vertex_uvs},\n"
            f"  model_matrix={self.model_matrix}\n"
            f"  transform_keyframes={self.transform_keyframes}\n"
            f"  material={self.material}\n"
            f")"
        )

class Camera:
    """
        A Camera contains the following:
        cam_to_world -> [4, 4] numpy array
        transform_keyframes -> [Transform]
        Transform ->  {'time': float,
                       'transform': [{'scale'|'translate'|'rotate_x'|'rotate_y'|'rotate_z'|'lookat': transformation values}]}
        resolution -> (int, int)
        s -> float
        z_near -> float
    """
    def __init__(self,
                 cam_to_world,
                 transform_keyframes,
                 resolution,
                 s,
                 z_near):
        self.cam_to_world = cam_to_world
        self.transform_keyframes = transform_keyframes
        self.resolution = resolution
        self.s = s
        self.z_near = z_near

    def __repr__(self):
        return (
            f"Camera(\n"
            f"  cam_to_world={self.cam_to_world},\n"
            f"  transform_keyframes={self.transform_keyframes},\n"
            f"  resolution={self.resolution},\n"
            f"  s={self.s},\n"
            f"  z_near={self.z_near}\n"
            f")"
        )

class Scene:
    """
        A Scene contains the following:
        camera -> Camera
        background -> (float, float, float)
        meshes -> [TriangleMesh]
        duration -> float (for HW 2.4)
        light_dir -> (float, float, float) (for HW2.7)
        light_color -> (float, float, float) (for HW2.7)
    """
    def __init__(self,
                 camera,
                 background,
                 meshes,
                 duration,
                 light_dir,
                 light_color):
        self.camera = camera
        self.background = background
        self.meshes = meshes
        self.duration = duration
        self.light_dir = light_dir
        self.light_color = light_color

    def __repr__(self):
        return (
            f"Scene(\n"
            f"  camera={self.camera},\n"
            f"  background={self.background},\n"
            f"  meshes={self.meshes},\n"
            f"  duration={self.duration}\n"
            f"  light_dir={self.light_dir}\n"
            f"  light_color={self.light_color}\n"
            f")"
        )

def parse_triangle_mesh(filename: str) -> TriangleMesh:
    if filename.lower().endswith('.ply'):
        mesh = trimesh.load_mesh(filename, process=False)

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)

        # The "mesh.vertex_normals" call 
        # computes normals if they aren't stored in the PLY
        vertex_normals = np.asarray(
            mesh.vertex_normals, dtype=np.float32)

        uv = getattr(mesh.visual, 'uv', None)
        if uv is not None:
            vertex_uvs = np.asarray(uv, dtype=np.float32)
        else:
            # if there's no UVs we set everything to 00
            vertex_uvs = np.zeros(
                (len(vertices), 2), dtype=np.float32)

        if mesh.visual.kind == 'vertex':
            vertex_colors = np.asarray(
                mesh.visual.vertex_colors[:, :3],
                dtype=np.float32) / 255.0
        else:
            vertex_colors = np.ones_like(vertices)

    else:
        with open(filename, 'r') as f:
            mesh = json.load(f)

        vertices = np.array(mesh['vertices'], dtype=np.float32)
        faces = np.array(mesh['faces'], dtype=np.int32)
        vertex_colors = np.array(
            mesh['vertex_colors'], dtype=np.float32)

        if 'vertex_normals' in mesh:
            vertex_normals = np.array(
                mesh['vertex_normals'], dtype=np.float32)
        else:
            # Generate smooth vertex normals.
            tri_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=False)
            vertex_normals = np.asarray(
                tri_mesh.vertex_normals, dtype=np.float32)

        vertex_uvs = np.array(
            mesh.get('vertex_uvs',
                     np.zeros((len(vertices), 2))),
            dtype=np.float32)

    return TriangleMesh(
        vertices, faces, vertex_colors,
        vertex_normals, vertex_uvs,
        model_matrix=np.eye(4, dtype=np.float32),
        transform_keyframes=[],
        material={})

def compose_transformations(transformations):
    """
        Given a list of transformations, compose them into a matrix.
    """
    F = np.eye(4, dtype=np.float32)

    for transform in transformations:
        # HW 2.3 TODO: your code here

        if "scale" in transform:
            scale_val = transform["scale"]

            scale_x = scale_val[0]
            scale_y = scale_val[1]
            scale_z = scale_val[2]

            S = np.array([[scale_x, 0, 0, 0],
                         [0, scale_y, 0, 0],
                         [0, 0, scale_z, 0],
                         [0, 0, 0, 1]], dtype=np.float32)

            F = S @ F
        elif "translate" in transform:
            t_vals = transform["translate"]

            t_x = t_vals[0]
            t_y = t_vals[1]
            t_z = t_vals[2]

            T = np.array([[1, 0, 0, t_x],
                         [0, 1, 0, t_y],
                         [0, 0, 1, t_z],
                         [0, 0, 0, 1]], dtype=np.float32)

            F = T @ F
        elif "rotate_x" in transform:
            rotation_vals = transform["rotate_x"]

            degree = rotation_vals[0]
            radian = math.radians(degree)

            sin = math.sin(radian)
            cos = math.cos(radian)

            R = np.array([[1, 0, 0, 0],
                         [0, cos, -sin, 0],
                         [0, sin, cos, 0],
                         [0, 0, 0, 1]], dtype=np.float32)
            F = R @ F
        elif "rotate_y" in transform:
            rotation_vals = transform["rotate_y"]

            degree = rotation_vals[0]
            radian = math.radians(degree)

            sin = math.sin(radian)
            cos = math.cos(radian)

            R = np.array([[cos, 0, sin, 0],
                         [0, 1, 0, 0],
                         [-sin, 0, cos, 0],
                         [0, 0, 0, 1]], dtype=np.float32)
            F = R @ F
        elif "rotate_z" in transform:
            rotation_vals = transform["rotate_z"]

            degree = rotation_vals[0]
            radian = math.radians(degree)

            sin = math.sin(radian)
            cos = math.cos(radian)

            R = np.array([[cos, -sin, 0, 0],
                         [sin, cos, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]], dtype=np.float32)
            F = R @ F   
        elif "lookat" in transform:
            position = transform["lookat"]["position"]
            target =transform["lookat"]["target"]
            up =transform["lookat"]["up"]

            p = np.array(position, dtype=float)
            t = np.array(target, dtype=float)
            u = np.array(up, dtype=float)

            d = t - p
            #normalize distance
            d = d / np.linalg.norm(d)

            r = np.cross(d, u)
            r = r / np.linalg.norm(r)

            u_p = np.cross(r,d)

            L = np.array([[r[0], u_p[0], -d[0], p[0]],
                          [r[1], u_p[1], -d[1], p[1]],
                          [r[2], u_p[2], -d[2], p[2]],
                          [0, 0, 0, 1]], dtype=np.float32)

            F = L @ F
    return F

def parse_scene(filename : str) -> Scene:
    scene_dir = os.path.dirname(filename)
    with open(filename, 'r') as f:
        scene = json.load(f)
        duration = 1.0
        if 'duration' in scene:
            duration = scene['duration']
        camera = scene['camera']
        cam_to_world = np.eye(4, dtype=np.float32)
        if 'transform' in camera:
            cam_to_world = compose_transformations(camera['transform'])
        transform_keyframes = []
        if 'transform_keyframes' in camera:
            transform_keyframes = camera['transform_keyframes']
        camera = Camera(cam_to_world,
                        transform_keyframes,
                        camera.get('resolution', (640, 480)),
                        camera.get('s', 1.0),
                        camera.get('z_near', 1e-3))
        background = scene['background']
        meshes = []
        for obj in scene['objects']:
            mesh_filename = os.path.join(scene_dir, obj['filename'])
            mesh = parse_triangle_mesh(mesh_filename)
            if 'lod_medium' in obj:
                mesh_filename = os.path.join(scene_dir, obj['lod_medium'])
                mesh.lod_medium = parse_triangle_mesh(mesh_filename)
            if 'lod_low' in obj:
                mesh_filename = os.path.join(scene_dir, obj['lod_low'])
                mesh.lod_low = parse_triangle_mesh(mesh_filename)
            if 'transform' in obj:
                mesh.model_matrix = compose_transformations(obj['transform'])
            if 'transform_keyframes' in obj:
                mesh.transform_keyframes = obj['transform_keyframes']
            # Use dictionary merging to set default material parameters
            mesh.material = {
                'Kd': [0.5, 0.5, 0.5],
                'Ks': [0.5, 0.5, 0.5],
                'exponent': 32.0,
                'outline_thickness': 0.0,
                'bounce_amplitude': 0.0,
                'bounce_frequency': 0.5,
                **obj.get('material', {})
            }
            meshes.append(mesh)

        light_dir = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        light_color = (1.0, 1.0, 1.0)
        if 'light' in scene:
            light = scene['light']
            if 'light_dir' in light:
                light_dir = light['light_dir']
                # normalize to unit direction
                light_dir = tuple((np.asarray(light_dir) / np.linalg.norm(light_dir)).tolist())
            if 'light_color' in light:
                light_color = light['light_color']

    return Scene(camera, background, meshes, duration, light_dir, light_color)
